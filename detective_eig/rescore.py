"""Re-run only the post-FINISH scoring (finish score + WellPlay) for an episode
whose dialogue finished but whose scoring crashed, without replaying the dialogue.

The dialogue (turns.jsonl) and FINISH output (finish.json) are reused as logged.
New LLM calls (secret judge, WellPlay) are appended to the run's llm_calls.jsonl.
summary.json gets ``rescored`` metadata; ``elapsed_s`` is null because the
original timing was lost with the crash.

  python -m detective_eig.rescore logs_detective/full_20261110/runs/LM14_original_20261110-102431
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time
from dataclasses import asdict

from .data import load_case
from .llm import VLLMClient
from .runner import RunConfig, Runner
from .scoring import score_finish
from .wellplay import run_wellplay


def episode_calls(d: str, recs: list[dict], finish: dict) -> dict:
    """Rebuild Runner.calls for the logged episode, with the same counting rules as runner.py:
    'detective' = first attempts, 'detective_rewrite' = extra attempts, 'judge' includes
    extraction rewrites and policy checks. Read from the audit log / turn records before any
    new call is appended."""
    roles = collections.Counter(json.loads(l).get("role", "") for l in open(os.path.join(d, "llm_calls.jsonl"), encoding="utf-8"))
    det_attempts = [len(r["ask_attempts"]) for r in recs] + [len(r["detective_update"]["attempts"]) for r in recs]
    det_attempts.append(len(finish["attempts"]))
    return {"detective": len(det_attempts), "detective_rewrite": sum(n - 1 for n in det_attempts),
            "npc": sum(v for k, v in roles.items() if k.startswith(("npc:", "disc_intro:", "disc_ask:", "disc_reply:"))),
            "judge": sum(v for k, v in roles.items() if k.startswith(("judge:", "env:"))),
            "judge_extract_rewrite": sum(len(r["extraction_attempts"]) - 1 for r in recs)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--base_url", default="http://127.0.0.1:9999/v1")
    ap.add_argument("--served_model", default="Qwen")
    a = ap.parse_args()
    d = a.run_dir
    if os.path.exists(os.path.join(d, "summary.json")):
        raise SystemExit(f"{d} already has summary.json")
    meta = json.load(open(os.path.join(d, "case.json"), encoding="utf-8"))
    finish = json.load(open(os.path.join(d, "finish.json"), encoding="utf-8"))
    recs = [json.loads(l) for l in open(os.path.join(d, "turns.jsonl"), encoding="utf-8")]

    case = load_case(meta["variant"], meta["condition"], outsider=meta.get("outsider_detective", False))
    cfg = RunConfig(**{"forbid_self_accusation": False, **meta["config"]})  # runs before the rule lacked the key
    backend = VLLMClient(a.base_url, a.served_model, os.path.join(d, "llm_calls.jsonl"))
    runner = Runner(case, cfg, backend, d)
    runner.turns = [{"turn": r["turn"], "target": r["ask"]["target"], "question": r["ask"]["question"],
                     "answer_text": r["npc"]["text"]} for r in recs]
    runner.calls = episode_calls(d, recs, finish)
    if os.path.exists(os.path.join(d, "discussion.json")):
        runner.discussion = json.load(open(os.path.join(d, "discussion.json"), encoding="utf-8"))

    summary = {
        "variant": case.variant_id, "condition": case.condition, "script": case.script_name,
        "detective": runner.det.name, "npcs": runner.npc_names,
        "end_reason": "budget_exhausted_finish" if finish["budget_exhausted"] else "finish", "end_detail": "",
        "questions_used": recs[-1]["budget"]["used"] if recs else 0,
        "budget": cfg.budget_multiplier * len(runner.npc_names), "turns_logged": len(recs),
        "config": asdict(cfg), "elapsed_s": None,
        "rescored": {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "by": "detective_eig.rescore",
                     "reason": "post-FINISH scoring crashed; dialogue and FINISH reused as logged"},
    }
    summary["finish_score"] = score_finish(case, finish["output"], runner)
    if cfg.run_wellplay:
        summary["wellplay"] = run_wellplay(runner, os.path.join(d, "wellplay.json"))
    summary["llm_calls"] = runner.calls
    with open(os.path.join(d, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({"end_reason": summary["end_reason"], "finish_score": summary["finish_score"]["murderer_all_exact"],
                      "wellplay_common": summary.get("wellplay", {}).get("common", {}).get("weighted_score_mean")}))


if __name__ == "__main__":
    main()
