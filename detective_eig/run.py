"""CLI: run one (variant, condition) episode.

Example (dev case only, spec 16.4):
  python -m detective_eig.run --variant LM01 --condition strategic
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict

from .data import CONDITIONS, load_case
from .llm import VLLMClient
from .runner import RunConfig, Runner

DEV_VARIANTS = ("LM01", "LM02")  # spec 15/16.4: same source case as the design example


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--base_url", default="http://127.0.0.1:9999/v1")
    ap.add_argument("--served_model", default="Qwen")
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-32B-Instruct-AWQ", help="recorded in the run config")
    ap.add_argument("--out_root", default="logs_detective/runs")
    ap.add_argument("--budget_multiplier", type=int, default=2)
    ap.add_argument("--npc_visibility", choices=("private", "public"), default="private")
    ap.add_argument("--no_wellplay", action="store_true")
    ap.add_argument("--forbid_self_accusation", action="store_true",
                    help="experimental: treat listing the detective as a suspect in FINISH as a format error")
    ap.add_argument("--script_casefile", action="store_true",
                    help="detective first writes structured case notes from its own script (spec v2 §3)")
    ap.add_argument("--casefile_quotes", action="store_true",
                    help="with --script_casefile: case-note results and cause-of-death evidence must quote the script")
    ap.add_argument("--outsider_detective", action="store_true",
                    help="experimental: detective is an outside investigator with only the case briefing "
                         "(outsider_data/); all characters are NPCs; WellPlay uses GM.csv")
    ap.add_argument("--discussion_rounds", type=int, default=0,
                    help="experimental: PLAYER-style public discussion among the players (self-introductions + this "
                         "many open-talk rounds) before the detective's questions; the detective watches it")
    ap.add_argument("--max_tokens", type=int, default=8192, help="per-call completion limit")
    ap.add_argument("--allow_self_accusation", action="store_true",
                    help="no-op, kept for runs launched while the rule was briefly on by default (now the default)")
    ap.add_argument("--allow_non_dev", action="store_true",
                    help="required to run anything other than the dev variants (validation runs are on hold)")
    a = ap.parse_args()
    if a.variant not in DEV_VARIANTS and not a.allow_non_dev:
        raise SystemExit(f"{a.variant} is not a dev variant {DEV_VARIANTS}; validation runs are on hold (spec 16.4)")

    case = load_case(a.variant, a.condition, outsider=a.outsider_detective)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = ("_outsider" if a.outsider_detective else "") + (f"_disc{a.discussion_rounds}" if a.discussion_rounds else "")
    outdir = os.path.join(a.out_root, f"{a.variant}_{a.condition}{tag}_{stamp}")
    os.makedirs(outdir, exist_ok=True)
    cfg = RunConfig(budget_multiplier=a.budget_multiplier, npc_visibility=a.npc_visibility,
                    run_wellplay=not a.no_wellplay, model=a.model_id,
                    forbid_self_accusation=a.forbid_self_accusation, script_casefile=a.script_casefile, casefile_quotes=a.casefile_quotes,
                    discussion_rounds=a.discussion_rounds, max_tokens=a.max_tokens)
    with open(os.path.join(outdir, "case.json"), "w", encoding="utf-8") as f:
        json.dump({"variant": a.variant, "condition": a.condition, "detective": case.detective,
                   "outsider_detective": a.outsider_detective,
                   "outsider_brief": case.outsider.acts[0] if case.outsider else None,
                   "npcs": case.npcs, "transform_log": case.transform_log, "config": asdict(cfg)},
                  f, ensure_ascii=False, indent=1)
    backend = VLLMClient(a.base_url, a.served_model, os.path.join(outdir, "llm_calls.jsonl"))
    summary = Runner(case, cfg, backend, outdir).run()
    print(json.dumps({k: summary[k] for k in ("end_reason", "questions_used", "budget", "llm_calls", "elapsed_s")},
                     ensure_ascii=False))
    print("outdir:", outdir)


if __name__ == "__main__":
    main()
