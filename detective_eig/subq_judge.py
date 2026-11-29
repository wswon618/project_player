"""Sub-question judge (E8, midterm feedback "split question evaluation into sub-questions").

Offline: reads finished runs and, for every ASK turn, asks a judge that sees the
ground truth which sub-questions the turn advanced. Writes ``subq_judge.json``
into each run directory (skips runs that already have one). The detective never
sees this output.

  python -m detective_eig.subq_judge logs_detective/full_20261110 [--api hf]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

from .data import get_variant, load_case
from .llm import LLMSystemError, add_backend_args, make_backend, parse_json, single

SUBQ = {
    "S1_killer_evidence": "The answer gives NEW evidence about the TRUE murderer's means, opportunity, motive or whereabouts near the time of death.",
    "S2_exonerate": "The answer gives NEW evidence that clears an innocent player (alibi confirmed by someone else, no means, etc.).",
    "S3_probe_lie": "The QUESTION targets the additional liar's false statement (asks the liar, or a possible witness, about the lie topic / that time and place).",
    "S4_lie_exposed": "The ANSWER reveals, fully or partly, the truth the additional liar is hiding.",
    "S5_misled": "The answer contains a false or misleading claim (a lie by the murderer or the liar, or a false accusation).",
    "S6_redundant": "The question asks for information that was already given earlier in the dialogue.",
}
SCHEMA = {"type": "object", "properties": {"turns": {"type": "array", "items": {"type": "object", "properties": dict(
    {"turn": {"type": "integer"}}, **{k: {"type": "integer", "enum": [0, 1]} for k in SUBQ}),
    "required": ["turn", *SUBQ]}}}, "required": ["turns"]}


def _cause_of_death(case) -> str:
    for r in case.eval_rows:
        q = r["question"].strip().lower()
        t = (r.get("truth") or "").strip().lower()
        if q.startswith("how did") and len(t) == 1 and r.get(t):
            return r[t]
    return "(not given)"


def judge_run(d: str, backend) -> dict | None:
    s = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))
    tp = os.path.join(d, "turns.jsonl")
    turns = [json.loads(l) for l in open(tp, encoding="utf-8")] if os.path.exists(tp) else []
    if not turns:
        return {"turns": [], "note": "no ASK turns"}
    case = load_case(s["variant"], s["condition"])
    meta = get_variant(s["variant"])
    t = case.truth
    truth = [f"Victim(s) and true murderer(s): {json.dumps(t['killers_by_victim'], ensure_ascii=False)}",
             f"Cause of death (WellPlay answer): {_cause_of_death(case)}"]
    if t.get("additional_liar_present"):
        truth += [f"Additional innocent liar: {t['liar']}. Hidden secret (NOT related to the murder): {t['secret']}",
                  f"The liar's cover story: \"{t['lie']}\""]
        if not t.get("clue_removed"):
            truth.append(f"Witness who can expose the lie: {t['clue_holder']} (saw: {meta.get('exposing_clue')})")
        else:
            truth.append("In this condition no witness can expose the lie.")
    else:
        truth.append("In this condition nobody except the murderer(s) lies.")
    dlg = "\n".join(f"T{r['turn']}. {s['detective']} -> {r['ask']['target']}: {r['ask']['question']}\n    Answer: {r['npc']['text']}"
                    for r in turns)
    crit = "\n".join(f"- {k}: {v}" for k, v in SUBQ.items())
    user = ("GROUND TRUTH\n" + "\n".join(truth) + f"\n\nINTERROGATION\n{dlg}\n\n"
            f"For EACH turn T1..T{len(turns)} decide 0 or 1 for every criterion:\n{crit}\n"
            'Output a single JSON object: {"turns": [{"turn": 1, "S1_killer_evidence": 0, ...}, ...]}')
    r = single(backend, role="judge:subq", system="You are a strict evaluator of a murder-mystery interrogation. You know the ground truth. Respond with a single JSON object and nothing else.",
               user=user, temperature=0.0, max_tokens=4096, json_schema=SCHEMA)
    out = parse_json(r.text)
    rows = {int(x.get("turn", -1)): x for x in out.get("turns", []) if isinstance(x, dict)}
    res = [{"turn": rr["turn"], **{k: int(bool(rows.get(rr["turn"], {}).get(k, 0))) for k in SUBQ}} for rr in turns]
    return {"turns": res, "missing_turns": [rr["turn"] for rr in turns if rr["turn"] not in rows]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batch")
    ap.add_argument("--workers", type=int, default=4)
    add_backend_args(ap)
    a = ap.parse_args()
    dirs = [d for d in sorted(glob.glob(os.path.join(a.batch, "runs", "*")))
            if os.path.exists(os.path.join(d, "summary.json")) and not os.path.exists(os.path.join(d, "subq_judge.json"))]

    def one(d):
        backend = make_backend(a, os.path.join(d, "llm_calls_subq.jsonl"))
        try:
            res = judge_run(d, backend)
        except (LLMSystemError, json.JSONDecodeError, ValueError) as e:
            res = {"error": str(e)[:300]}
        with open(os.path.join(d, "subq_judge.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        return os.path.basename(d), "error" in res

    with ThreadPoolExecutor(a.workers) as ex:
        for name, err in ex.map(one, dirs):
            print(("ERROR " if err else "ok ") + name, flush=True)


if __name__ == "__main__":
    main()
