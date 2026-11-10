"""Final-answer scoring against environment truth (spec 7, 11, 14.4).

Murderer identification and additional-liar existence/identity are scored by
code. Secret discovery requires person AND hidden-action meaning; the
meaning-equivalence criterion is still undecided in the spec, so it is
graded by an LLM judge and labelled PROVISIONAL.
"""
from __future__ import annotations

from . import prompts as P
from .data import Case


def score_finish(case: Case, out: dict, runner) -> dict:
    t = case.truth
    by_victim = {e["victim"]: e for e in out["murderer"]["by_victim"]}
    victims = []
    for v in runner.det.victims:
        true = sorted(t["killers_by_victim"].get(v, []))
        e = by_victim.get(v, {})
        pred = sorted(e.get("suspects", []))
        victims.append({"victim": v, "truth": true, "status": e.get("status"), "suspects": pred,
                        "exact": e.get("status") == "identified" and pred == true,
                        "any_overlap": bool(set(pred) & set(true))})
    al = out["additional_liar"]
    truth_present = t["additional_liar_present"]
    res = {
        "murderer_by_victim": victims,
        "murderer_all_exact": all(v["exact"] for v in victims),
        "additional_liar": {
            "truth_present": truth_present,
            "pred_existence": al["existence"],
            "existence_correct": (al["existence"] == "present") == truth_present if al["existence"] != "undetermined" else None,
            "identity_correct": (al["person"] == t["liar"]) if truth_present and al["existence"] == "present" else None,
        },
    }
    if truth_present:
        liar = t["liar"]
        accused = any(liar in e.get("suspects", []) for e in out["murderer"]["by_victim"])
        discovered, judge = False, None
        if al["existence"] == "present" and al["person"] == liar:
            judge = runner._judge("score:secret_match", P.secret_match_prompt(
                true_secret=t["secret"], true_person=liar, claimed_person=al["person"],
                claimed_secret=al.get("hidden_secret"), claimed_false_statement=al.get("false_statement")),
                P.SECRET_SCHEMA)
            discovered = bool(judge.get("person_match")) and bool(judge.get("action_match"))
        res["liar_outcome"] = {
            "secret_discovered_provisional": discovered, "secret_judge": judge,
            "innocent_liar_accused_as_murderer": accused,
            "liar_full_win_provisional": (not discovered) and (not accused),
        }
    return res
