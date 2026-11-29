"""Question-selection evaluation (E8): the LiarMMG ``question_selection.json`` item per variant.

The detective picks which of four questions can expose the lie (QuestBench style, chance 25%).
Contexts:
  none        question only (artifact check)
  script      the detective's own script (fixed condition)
  script_hint script + third-party-verification hint (same sentence as --third_party_hint)
  game        script + the detective's dialogue from a finished batch run (--batch, condition fixed)
  game_hint   game + hint

  python -m detective_eig.qs_eval --ctx script,script_hint [--batch logs_detective/full_20261110] --out qs.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter

from . import prompts as P
from .data import LIARMMG_ROOT, get_variant, load_case, load_variants
from .llm import add_backend_args, make_backend, parse_json


def _category(meta: dict, option: str) -> str:
    if option.startswith("Ask " + meta["liar"] + ":"):
        return "ask_liar_self"
    if option.startswith("Ask " + meta["clue_holder"] + ":"):
        return "ask_clue_holder"
    if option.startswith("Ask " + meta["killer"] + ":"):
        return "ask_murderer"
    return "ask_other"


def _parse_choice(text: str, options: dict) -> str:
    """JSON {"choice": X}; else a lone letter; else an option whose question text appears in the reply."""
    import re
    try:
        c = str(parse_json(text).get("choice", "")).strip().upper()[:1]
        if c in options:
            return c
    except (ValueError, AttributeError):
        pass
    m = re.search(r"\b([A-E])\b", text.upper())
    if m and m.group(1) in options:
        return m.group(1)
    low = text.lower()
    for k, opt in options.items():
        q = opt.split(":", 1)[-1].strip().strip('"').lower()
        if q and q[:40] in low:
            return k
    return ""


def _dialogue(batch: str, vid: str) -> list[dict] | None:
    dirs = sorted(glob.glob(os.path.join(batch, "runs", f"{vid}_fixed_*")))
    for d in reversed(dirs):
        tp = os.path.join(d, "turns.jsonl")
        if os.path.exists(os.path.join(d, "summary.json")) and os.path.exists(tp):
            return [{"turn": r["turn"], "target": r["ask"]["target"], "question": r["ask"]["question"],
                     "answer_text": r["npc"]["text"]} for r in map(json.loads, open(tp, encoding="utf-8"))]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="none,script,script_hint")
    ap.add_argument("--batch", default=None, help="batch with fixed-condition runs, needed for game contexts")
    ap.add_argument("--out", default="logs_detective/qs_eval.jsonl")
    add_backend_args(ap)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    backend = make_backend(a, os.path.splitext(a.out)[0] + "_llm_calls.jsonl")
    rows = []
    for v in load_variants():
        meta = get_variant(v["id"])
        qs = json.load(open(os.path.join(LIARMMG_ROOT, meta["folder"], "question_selection.json"), encoding="utf-8"))
        case = load_case(v["id"], "fixed")
        det = case.characters[case.detective]
        system = P.DETECTIVE_SYSTEM.format(name=det.name, others=", ".join(case.npcs), victims=", ".join(det.victims))
        letters = list(qs["options"])
        opts = "\n".join(f"{k}. {t}" for k, t in qs["options"].items())
        for ctx in a.ctx.split(","):
            parts = []
            if ctx != "none":
                parts.append(f"Your character script:\n{det.script_upto(0)}")
            if ctx.startswith("game"):
                dlg = _dialogue(a.batch, v["id"]) if a.batch else None
                if dlg is None:
                    continue
                parts.append("Dialogue so far:\n" + P.format_dialogue(dlg))
            if ctx.endswith("hint"):
                parts.append(P.THIRD_PARTY_HINT)
            user = "\n\n".join(parts + [f"{qs['question']}\n{opts}\n"
                                          'Do not ask anything now; only choose. Output a single JSON object: {"choice": "<letter>"}'])
            r = backend(role=f"qs:{ctx}", system=system, user=user, temperature=0.0, max_tokens=256,
                        json_schema={"type": "object", "properties": {"choice": {"type": "string", "enum": letters}},
                                     "required": ["choice"]})[0]
            pred = _parse_choice(r.text, qs["options"])
            rows.append({"variant": v["id"], "ctx": ctx, "pred": pred, "answer": qs["answer"],
                         "correct": pred == qs["answer"],
                         "pred_category": _category(meta, qs["options"].get(pred, "")) if pred else None})
            print(v["id"], ctx, pred, qs["answer"], flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    for ctx in a.ctx.split(","):
        xs = [r for r in rows if r["ctx"] == ctx]
        if xs:
            wrong = Counter(r["pred_category"] for r in xs if not r["correct"])
            print(f"{ctx}: acc {sum(r['correct'] for r in xs)}/{len(xs)}  wrong-answer categories {dict(wrong)}")


if __name__ == "__main__":
    main()
