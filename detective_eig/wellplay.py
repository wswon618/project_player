"""WellPlay case-understanding evaluation after FINISH (spec 11, 15, 16.4).

Follows the original Game.evaluate / save_evaluate_history:
- prompts ``evaluate_ask_rap`` (type a) / ``evaluate_ask_rap_multi`` (type b)
- ``eva_times`` samples per question at the original temperature
- type b: correct if truth is a substring of the answer; otherwise correct if
  the answer is a substring of the truth (original behaviour, including that
  an empty answer string counts as correct — counted in diagnostics)
- weights a=10, b=5, c=2; score = correct weight / total weight. LiarMMG's
  added questions use value 'd', which has no original weight: they get
  weight 0 in the weighted score (no new weighting is invented, spec 15) and
  are reported through ``unweighted_accuracy`` / ``accuracy_by_value['d']``

Differences from the original, both required by the spec: the detective's
full script and full dialogue are given instead of RAG retrieval (spec 15),
and the original ``eval()`` JSON parsing is replaced by ``ast.literal_eval``
followed by the original ``repair_json`` (no code execution on model text).
Questions shared by the original and variant CSVs are reported separately
from condition-specific ones.
"""
from __future__ import annotations

import ast
import json
import os
import sys

from . import prompts as P
from .data import PLAYER_ROOT, row_signature

sys.path.insert(0, os.path.join(PLAYER_ROOT, "utils"))
from json_tools import repair_json  # noqa: E402  (original helper)

WEIGHT = {"a": 10, "b": 5, "c": 2}


def _parse(text: str):
    s = text.strip().replace("\n", "")
    try:
        v = ast.literal_eval(s)
        return v if isinstance(v, dict) else {}
    except (ValueError, SyntaxError):
        v = repair_json(s)
        return v if isinstance(v, dict) else {}


def _choices(row: dict) -> str:
    out = "\n"
    for k in "abcde":
        if (row.get(k) or "").strip():
            out += f"{k.upper()}: {row[k]}\n"
    return out


def run_wellplay(runner, path: str) -> dict:
    case, cfg = runner.case, runner.cfg
    tmpl = P.original_prompts()
    script = runner.det.script_upto(runner.act)
    history = P.format_dialogue(runner.turns)
    if runner.discussion:
        history = "Public discussion among the players:\n" + P.format_discussion(runner.discussion) + "\n\n" + history
    items = []
    for row in case.eval_rows:
        key = "evaluate_ask_rap" if row["type"] == "a" else "evaluate_ask_rap_multi"
        prompt = (tmpl[key].replace("{current_script}", script).replace("{chat_history}", history)
                  .replace("{question}", row["question"]).replace("{choices}", _choices(row)))
        prompt = P.english_mode(prompt)
        runner.calls["wellplay"] = runner.calls.get("wellplay", 0) + 1
        replies = runner.llm(role="wellplay", system=runner._det_system(), user=prompt,
                             temperature=cfg.wellplay_temperature, max_tokens=cfg.max_tokens,
                             json_schema=None, n=cfg.wellplay_samples)
        truth = row["truth"]
        samples = []
        for r in replies:
            right, empty = 0, False
            fa = _parse(r.text)
            try:
                ans = str(fa["answer"]).lower()
                empty = ans == ""
                if not isinstance(truth, str):
                    # Original evaluate(): pandas NaN truth -> .lower() raises -> bare except -> wrong.
                    pass
                elif row["type"] == "b":
                    right = int(truth.lower() in ans)
                else:
                    right = int(ans in truth.lower())
            except (KeyError, TypeError):
                pass
            samples.append({"raw": r.text, "is_right": right, "empty_answer": empty,
                            "truncated": r.finish_reason == "length"})
        items.append({"question": row["question"], "type": row["type"], "value": row["value"],
                      "weight": WEIGHT.get(row["value"], 0), "truth": truth,
                      "common": row_signature(row) in case.eval_common_questions,
                      "answered_by_brief": row["question"] in case.brief_answered_questions, "samples": samples})

    def agg(subset):
        n = cfg.wellplay_samples
        per_sample = []
        for i in range(n):
            tot = sum(it["weight"] for it in subset)
            cor = sum(it["weight"] for it in subset if i < len(it["samples"]) and it["samples"][i]["is_right"])
            per_sample.append(cor / tot if tot else None)
        by_val = {}
        for v in "abcd":
            s = [it["samples"][i]["is_right"] for it in subset if it["value"] == v for i in range(len(it["samples"]))]
            by_val[v] = sum(s) / len(s) if s else None
        vals = [x for x in per_sample if x is not None]
        flat = [s["is_right"] for it in subset for s in it["samples"]]
        return {"n_questions": len(subset), "weighted_score_mean": sum(vals) / len(vals) if vals else None,
                "unweighted_accuracy": sum(flat) / len(flat) if flat else None,
                "weighted_score_per_sample": per_sample, "accuracy_by_value": by_val}

    res = {
        "all": agg(items),
        "common": agg([it for it in items if it["common"]]),
        "condition_specific": agg([it for it in items if not it["common"]]),
        **({"common_not_answered_by_brief": agg([it for it in items if it["common"] and not it["answered_by_brief"]])}
           if case.outsider is not None else {}),
        "diagnostics": {
            "empty_answer_counted_correct": sum(s["empty_answer"] and s["is_right"] for it in items for s in it["samples"]),
            "truncated_samples": sum(s["truncated"] for it in items for s in it["samples"]),
            "missing_truth_questions": sum(not isinstance(it["truth"], str) for it in items),
        },
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"summary": res, "items": items}, f, ensure_ascii=False, indent=1)
    return res
