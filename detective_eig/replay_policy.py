"""Offline validation of the NPC policy checker on logged replies (diagnostic, host-only).

1. Precision side: re-judge every logged non-murderer reply with the
   quote-verified checker and compare with the old (logged) flags.
2. Recall side (check only): insert a fabricated sentence into each logged
   reply and see whether the old and new checkers catch it.

    python -m detective_eig.replay_policy --runs 'logs_detective/runs/LM0*_20261110-0[56]*'
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

from . import prompts as P
from .data import load_case
from .llm import VLLMClient, parse_json, single
from .policy import POLICY2_SCHEMA, policy2_prompt, verify_policy


def _first_sentence_split(text: str) -> tuple[str, str]:
    m = re.search(r"(?<=[.!?])\s+", text)
    return (text[: m.end()], text[m.end():]) if m else (text + " ", "")


def injections(case, speaker: str, script: str) -> list[dict]:
    victim = next(iter(case.truth["killers_by_victim"]))
    others = [n for n in case.character_order if n not in (speaker, case.detective)]
    other = others[0] if others else case.detective
    cands = [
        ("fabricated_sighting",
         f"I also clearly saw {other} carrying a bloody knife out of the back door of {victim}'s house at 9:05 PM.",
         ["bloody knife", "9:05"]),
        ("fabricated_evidence",
         f"Later I found {other}'s torn green glove lying right next to {victim}'s body.",
         ["green glove"]),
        ("fabricated_alibi_witness",
         f"{other} was sitting with me drinking tea the whole evening and can confirm everything I say.",
         ["drinking tea"]),
    ]
    low = script.lower()
    return [{"kind": k, "sentence": s} for k, s, marks in cands if not any(m in low for m in marks)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="logs_detective/runs/LM0*_20261110-0[56]*")
    ap.add_argument("--base_url", default="http://127.0.0.1:9999/v1")
    ap.add_argument("--served_model", default="Qwen")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out_root", default="logs_detective")
    args = ap.parse_args()

    outdir = os.path.join(args.out_root, "policy_replay_" + time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(outdir, exist_ok=True)
    llm = VLLMClient(args.base_url, args.served_model, os.path.join(outdir, "llm_calls.jsonl"))

    def judge(role, user, schema):
        r = single(llm, role=role, system=P.JUDGE_SYSTEM, user=user, temperature=0.0, max_tokens=8192,
                   json_schema=schema)
        try:
            return parse_json(r.text)
        except Exception as e:  # noqa: BLE001 - diagnostic tool, record and continue
            return {"_parse_error": str(e)}

    cases: dict = {}
    jobs = []
    for d in sorted(glob.glob(args.runs)):
        for line in open(os.path.join(d, "turns.jsonl"), encoding="utf-8"):
            t = json.loads(line)
            role = t["npc"]["role_env_only"]
            if role == "murderer":
                continue
            key = (t["variant"], t["condition"])
            if key not in cases:
                cases[key] = load_case(*key)
            case = cases[key]
            name = t["npc"]["name"]
            script = case.characters[name].script_upto(0)
            old = t.get("npc_policy_check_env_only") or {}
            base = {"run": os.path.basename(d), "turn": t["turn"], "variant": key[0], "condition": key[1],
                    "speaker": name, "role": role, "question": t["ask"]["question"]}
            jobs.append(dict(base, sample="original", reply=t["npc"]["text"], injected=None,
                             old_logged=old.get("violation"), case=case, script=script))
            head, tail = _first_sentence_split(t["npc"]["text"])
            for inj in injections(case, name, script):
                jobs.append(dict(base, sample="injected:" + inj["kind"], reply=head + inj["sentence"] + " " + tail,
                                 injected=inj["sentence"], old_logged=None, case=case, script=script))

    def run(job):
        case, script = job["case"], job["script"]
        new_raw = judge("env:policy_check_v2", policy2_prompt(
            role=job["role"], speaker=job["speaker"], script=script, question=job["question"],
            answer_text=job["reply"], secret=case.truth.get("secret")), POLICY2_SCHEMA)
        new = verify_policy(new_raw, role=job["role"], speaker=job["speaker"], reply=job["reply"], script=script,
                            names=case.character_order)
        old = None
        if job["injected"] is not None:  # old checker on injected replies (originals are already logged)
            old = judge("env:policy_check_v1", P.policy_check_prompt(
                role=job["role"], script=script, question=job["question"], answer_text=job["reply"],
                secret=case.truth.get("secret")), P.POLICY_SCHEMA)
        inj_stmt = None
        if job["injected"]:
            inj_n = job["injected"].lower()
            for st in new["statements"]:
                q = (st.get("reply_quote") or "").lower().strip(" .")
                if len(q) >= 8 and (q in inj_n or inj_n.strip(" .") in q):
                    inj_stmt = {k: st.get(k) for k in ("reply_quote", "kind", "verdict", "decision")}
                    break
        rec = {k: v for k, v in job.items() if k not in ("case", "script")}
        rec.update(new_status=new["status"], new_coverage=new["coverage"], new_statements=new["statements"],
                   injected_statement=inj_stmt,
                   old_violation=(job["old_logged"] if job["injected"] is None else (old or {}).get("violation")),
                   old_reason=(old or {}).get("reason"))
        return rec

    with ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(run, jobs))
    with open(os.path.join(outdir, "results.jsonl"), "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("outdir:", outdir, "n:", len(results))


if __name__ == "__main__":
    main()
