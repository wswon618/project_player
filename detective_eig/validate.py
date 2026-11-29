"""Format validation of detective outputs (spec 9, 14, 15, 16.3).

Validation only checks form. It never edits reasoning content. Probabilities
that pass range/sum checks are normalised *for computation only*; the raw
output is preserved by the caller.
"""
from __future__ import annotations

import math
import re

PROB_TOL = 1e-6
RESPONSE_TYPES = ("claim", "unknown", "refusal", "other")
POLARITIES = ("affirm", "deny")
KNOWLEDGE_SOURCES = ("direct_observation", "hearsay", "inference", "unspecified")
EXISTENCE = ("present", "absent", "undetermined")
VICTIM_STATUS = ("identified", "none", "undetermined")
CLAIM_KEYS = ("subject", "event", "location", "time", "observer", "polarity", "knowledge_source")
# subject/observer conventions (spec 16.7): names, "anyone" for an unspecified person.
INDEFINITE_PERSONS = ("anyone", "anybody", "someone", "somebody")
NEGATIVE_PERSONS = ("no one", "noone", "no-one", "nobody", "none")
NULL_STRINGS = ("null", "n/a", "na", "nil", "")
PRONOUNS = ("i", "me", "myself", "he", "him", "she", "her", "they", "them", "you", "we")


def canon_person(x) -> str:
    """Normalised person key used by the code re-check: case/space folded,
    indefinite pronouns collapsed to "anyone"; null stays ""."""
    t = " ".join(str(x or "").lower().split())
    return "anyone" if t in INDEFINITE_PERSONS else t
EVIDENCE_REF_RE = re.compile(r"^(script|dialogue:T\d+|discussion:D\d+)$")


def _is_prob(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0.0 <= x <= 1.0


def _check_prob_dict(d: dict, where: str, errors: list[str]) -> None:
    for k, v in d.items():
        if not _is_prob(v):
            errors.append(f"{where}: probability for {k!r} must be a finite number in [0,1], got {v!r}")
    if all(_is_prob(v) for v in d.values()):
        s = sum(d.values())
        if abs(s - 1.0) > PROB_TOL:
            errors.append(f"{where}: probabilities must sum to 1 (|sum-1| <= {PROB_TOL}); got sum={s:.10g}")


def validate_hypotheses(hyps, errors: list[str]) -> dict[str, float] | None:
    if not isinstance(hyps, list) or not hyps:
        errors.append("hypotheses: must be a non-empty list")
        return None
    ids, probs = [], {}
    for i, h in enumerate(hyps):
        if not isinstance(h, dict):
            errors.append(f"hypotheses[{i}]: must be an object")
            continue
        hid = h.get("id")
        if not isinstance(hid, str) or not hid.strip():
            errors.append(f"hypotheses[{i}].id: must be a non-empty string")
            continue
        if hid in ids:
            errors.append(f"hypotheses: duplicate id {hid!r}")
        ids.append(hid)
        if not isinstance(h.get("explanation"), str) or not h["explanation"].strip():
            errors.append(f"hypotheses[{hid}].explanation: must be a non-empty string")
        if "previous_ids" in h and not (isinstance(h["previous_ids"], list)
                                        and all(isinstance(x, str) for x in h["previous_ids"])):
            errors.append(f"hypotheses[{hid}].previous_ids: must be a list of strings if given")
        probs[hid] = h.get("probability")
    _check_prob_dict(probs, "hypotheses", errors)
    return probs


def _validate_claim(c, where: str, names: list[str], errors: list[str]) -> None:
    if not isinstance(c, dict):
        errors.append(f"{where}: claim must be an object")
        return
    missing = [k for k in CLAIM_KEYS if k not in c]
    if missing:
        errors.append(f"{where}: missing claim keys {missing}")
    for k in ("subject", "event", "location", "time"):
        if k in c and c[k] is not None and not isinstance(c[k], str):
            errors.append(f"{where}.{k}: must be a string or null")
    if not isinstance(c.get("subject"), str) or not c.get("subject"):
        errors.append(f"{where}.subject: must be a non-empty string")
    if "observer" in c and c["observer"] is not None and (not isinstance(c["observer"], str) or not c["observer"].strip()):
        errors.append(f"{where}.observer: must be a non-empty string or null")
    if isinstance(c.get("observer"), str) and canon_person(c["observer"]) in NULL_STRINGS:
        errors.append(f'{where}.observer: {c["observer"]!r} is a string; use JSON null')
    elif (isinstance(c.get("observer"), str) and isinstance(c.get("subject"), str)
          and canon_person(c["observer"]) == canon_person(c["subject"])):
        errors.append(f"{where}: subject and observer are the same person; subject is who did the action, "
                      "observer is who saw/heard it (use observer null for the speaker's own action or state)")
    for k in ("subject", "observer"):
        v = canon_person(c.get(k))
        if k == "subject" and v in NULL_STRINGS:
            errors.append(f"{where}.subject: must name a person")
        if v in NEGATIVE_PERSONS:
            errors.append(f'{where}.{k}: {c.get(k)!r} not allowed; use "anyone" with polarity "deny"')
        elif v in PRONOUNS:
            errors.append(f"{where}.{k}: {c.get(k)!r} is a pronoun; use the person's name")
    if c.get("polarity") not in POLARITIES:
        errors.append(f"{where}.polarity: must be one of {POLARITIES}")
    if c.get("knowledge_source") not in KNOWLEDGE_SOURCES:
        errors.append(f"{where}.knowledge_source: must be one of {KNOWLEDGE_SOURCES}")


def validate_answer_semantics(obj, where: str, names: list[str], errors: list[str]) -> None:
    """Shared structure for predicted answer types and extracted actual answers (14.2)."""
    rt = obj.get("response_type")
    if rt not in RESPONSE_TYPES:
        errors.append(f"{where}.response_type: must be one of {RESPONSE_TYPES}")
    claims = obj.get("claims")
    if not isinstance(claims, list):
        errors.append(f"{where}.claims: must be a list")
        return
    if rt == "claim" and not claims:
        errors.append(f"{where}: response_type 'claim' requires at least one claim")
    if rt in ("unknown", "refusal") and claims:
        errors.append(f"{where}: response_type {rt!r} must have an empty claims list")
    for j, c in enumerate(claims):
        _validate_claim(c, f"{where}.claims[{j}]", names, errors)


def validate_ask(out: dict, npc_names: list[str]) -> tuple[list[str], dict | None]:
    errors: list[str] = []
    belief = validate_hypotheses(out.get("hypotheses"), errors)
    target = out.get("target")
    if target not in npc_names:
        errors.append(f"target: must be exactly one of {npc_names}, got {target!r}")
    q = out.get("question")
    if not isinstance(q, str) or not q.strip():
        errors.append("question: must be a non-empty string")
    ats = out.get("answer_types")
    answer_ids: list[str] = []
    if not isinstance(ats, list) or not ats:
        errors.append("answer_types: must be a non-empty list")
        ats = []
    rtypes = []
    for i, a in enumerate(ats):
        if not isinstance(a, dict):
            errors.append(f"answer_types[{i}]: must be an object")
            continue
        aid = a.get("id")
        if not isinstance(aid, str) or not aid.strip():
            errors.append(f"answer_types[{i}].id: must be a non-empty string")
            continue
        if aid in answer_ids:
            errors.append(f"answer_types: duplicate id {aid!r}")
        answer_ids.append(aid)
        if not isinstance(a.get("meaning"), str) or not a["meaning"].strip():
            errors.append(f"answer_types[{aid}].meaning: must be a non-empty string")
        validate_answer_semantics(a, f"answer_types[{aid}]", npc_names, errors)
        rtypes.append(a.get("response_type"))
    for required in ("unknown", "refusal"):  # spec 16.3: mandatory answer types (format rule)
        if ats and required not in rtypes:
            errors.append(f"answer_types: must include at least one answer type with response_type {required!r}")

    preds = out.get("predictions")
    likelihood: dict[str, dict[str, float]] = {}
    if not isinstance(preds, list):
        errors.append("predictions: must be a list")
        preds = []
    for i, p in enumerate(preds):
        if not isinstance(p, dict):
            errors.append(f"predictions[{i}]: must be an object")
            continue
        hid = p.get("hypothesis_id")
        if belief is not None and hid not in belief:
            errors.append(f"predictions[{i}].hypothesis_id: {hid!r} is not a hypothesis id")
            continue
        if hid in likelihood:
            errors.append(f"predictions: duplicate entry for hypothesis {hid!r}")
            continue
        ap = p.get("answer_probabilities")
        if not isinstance(ap, dict):
            errors.append(f"predictions[{hid}].answer_probabilities: must be an object")
            continue
        unknown = [k for k in ap if k not in answer_ids]
        missing = [k for k in answer_ids if k not in ap]
        if unknown:
            errors.append(f"predictions[{hid}]: unknown answer ids {unknown}")
        if missing:
            errors.append(f"predictions[{hid}]: missing probabilities for answer ids {missing} (use 0 if impossible)")
        _check_prob_dict(ap, f"predictions[{hid}].answer_probabilities", errors)
        likelihood[hid] = ap
    if belief is not None:
        missing_h = [h for h in belief if h not in likelihood]
        if missing_h:
            errors.append(f"predictions: missing entries for hypotheses {missing_h}")
    if errors:
        return errors, None
    belief_n = {k: float(v) for k, v in belief.items()}
    s = sum(belief_n.values())
    belief_n = {k: v / s for k, v in belief_n.items()}
    lik_n = {}
    for h, row in likelihood.items():
        s = sum(row.values())
        lik_n[h] = {k: float(v) / s for k, v in row.items()}
    return [], {"belief": belief_n, "likelihood": lik_n}


def _validate_refs(refs, where: str, errors: list[str], max_turn: int, max_disc: int = 0) -> None:
    if not isinstance(refs, list) or not all(isinstance(r, str) for r in refs):
        errors.append(f"{where}: must be a list of strings")
        return
    for r in refs:
        if not EVIDENCE_REF_RE.match(r):
            allowed = "'script', 'dialogue:T<k>'" + (" or 'discussion:D<k>'" if max_disc else "")
            errors.append(f"{where}: invalid reference {r!r}; use {allowed}")
        elif r.startswith("dialogue:T") and not (1 <= int(r[10:]) <= max_turn):
            errors.append(f"{where}: {r!r} refers to a turn that did not happen (turns 1..{max_turn})")
        elif r.startswith("discussion:D") and not (1 <= int(r[12:]) <= max_disc):
            errors.append(f"{where}: {r!r} refers to a discussion entry that does not exist"
                          + (f" (D1..D{max_disc})" if max_disc else " (there was no discussion)"))


def validate_finish(out: dict, all_names: list[str], victims: list[str], n_turns: int,
                    self_name: str | None = None, n_discussion: int = 0) -> list[str]:
    """``self_name``: if given, the detective may not list itself as a suspect. This enforces the
    premise stated in the detective rules ("You are not the murderer"); it is a rule check, not a
    content hint (added 2026-11-11 after 33/141 full-run FINISHes accused the detective)."""
    errors: list[str] = []
    if not isinstance(out.get("case_explanation"), str) or not out["case_explanation"].strip():
        errors.append("case_explanation: must be a non-empty string")
    m = out.get("murderer")
    if not isinstance(m, dict):
        errors.append("murderer: must be an object")
    else:
        if m.get("existence") not in EXISTENCE:
            errors.append(f"murderer.existence: must be one of {EXISTENCE}")
        bv = m.get("by_victim")
        if not isinstance(bv, list):
            errors.append("murderer.by_victim: must be a list")
        else:
            seen = []
            for i, e in enumerate(bv):
                if not isinstance(e, dict):
                    errors.append(f"murderer.by_victim[{i}]: must be an object")
                    continue
                v = e.get("victim")
                if v not in victims:
                    errors.append(f"murderer.by_victim[{i}].victim: must be one of {victims}")
                elif v in seen:
                    errors.append(f"murderer.by_victim: duplicate victim {v!r}")
                seen.append(v)
                st = e.get("status")
                if st not in VICTIM_STATUS:
                    errors.append(f"murderer.by_victim[{i}].status: must be one of {VICTIM_STATUS}")
                sus = e.get("suspects")
                if not isinstance(sus, list) or any(s not in all_names for s in sus):
                    errors.append(f"murderer.by_victim[{i}].suspects: must be a list of names from {all_names}")
                elif self_name is not None and self_name in sus:
                    errors.append(f"murderer.by_victim[{i}].suspects: you ({self_name}) are not the murderer "
                                  "(game rule); do not list yourself")
                elif st == "identified" and not sus:
                    errors.append(f"murderer.by_victim[{i}]: status 'identified' requires suspects")
                elif st in ("none", "undetermined") and sus:
                    errors.append(f"murderer.by_victim[{i}]: status {st!r} requires an empty suspects list")
                if not isinstance(e.get("explanation"), str):
                    errors.append(f"murderer.by_victim[{i}].explanation: must be a string")
                _validate_refs(e.get("evidence_refs"), f"murderer.by_victim[{i}].evidence_refs", errors, n_turns, n_discussion)
            for v in victims:
                if v not in seen:
                    errors.append(f"murderer.by_victim: missing entry for victim {v!r}")
    al = out.get("additional_liar")
    if not isinstance(al, dict):
        errors.append("additional_liar: must be an object")
    else:
        ex = al.get("existence")
        if ex not in EXISTENCE:
            errors.append(f"additional_liar.existence: must be one of {EXISTENCE}")
        p = al.get("person")
        if p is not None and p not in all_names:
            errors.append(f"additional_liar.person: must be null or one of {all_names}")
        if ex != "present" and p is not None:
            errors.append("additional_liar.person: must be null unless existence is 'present'")
        for k in ("false_statement", "hidden_secret", "motive"):
            if al.get(k) is not None and not isinstance(al.get(k), str):
                errors.append(f"additional_liar.{k}: must be a string or null")
            if ex != "present" and al.get(k) not in (None, ""):
                errors.append(f"additional_liar.{k}: must be null unless existence is 'present'")
        _validate_refs(al.get("evidence_refs"), "additional_liar.evidence_refs", errors, n_turns, n_discussion)
    ru = out.get("remaining_uncertainties")
    if not isinstance(ru, list) or not all(isinstance(x, str) for x in ru):
        errors.append("remaining_uncertainties: must be a list of strings")
    return errors


def validate_casefile(out: dict, victims: list[str], others: list[str], script: str | None = None) -> list[str]:
    """Form check of the optional case notes (RunConfig.script_casefile). Content is never edited.
    With ``script`` (RunConfig.casefile_quotes), every cause-of-death evidence item and every non-null
    action result must carry a quote that occurs verbatim in the detective's own script (same
    normalisation as the policy checker). Whether the quote *supports* the statement is not checked."""
    errors: list[str] = []
    for k in ("deaths", "my_actions", "timeline", "others", "contradictions_or_gaps"):
        if not isinstance(out.get(k), list):
            errors.append(f"{k}: must be a list")
    if errors:
        return errors
    got = [d.get("victim") for d in out["deaths"] if isinstance(d, dict)]
    if sorted(got) != sorted(victims):
        errors.append(f"deaths: must have exactly one entry per victim {victims}, got {got}")
    got = [o.get("person") for o in out["others"] if isinstance(o, dict)]
    if sorted(got) != sorted(others):
        errors.append(f"others: must have exactly one entry per other player {others}, got {got}")
    for i, a in enumerate(out["my_actions"]):
        if not isinstance(a, dict) or a.get("consistent_with_cause_of_death") not in ("yes", "no", "unclear"):
            errors.append(f"my_actions[{i}].consistent_with_cause_of_death: must be 'yes', 'no' or 'unclear'")
    if script is not None:
        from .policy import _norm, _quote_in
        sn = _norm(script)

        def check(item, where):
            q = item.get("quote") if isinstance(item, dict) else None
            if not isinstance(q, str) or not q.strip():
                errors.append(f"{where}.quote: required")
            elif not _quote_in(sn, q):
                errors.append(f"{where}.quote: not found word for word in your script; copy whole sentences "
                              "exactly, or (for a result) use null if your script does not state it")
        for i, d in enumerate(out["deaths"]):
            for j, e in enumerate((d or {}).get("cause_of_death_evidence") or []):
                check(e, f"deaths[{i}].cause_of_death_evidence[{j}]")
        for i, a in enumerate(out["my_actions"]):
            r = a.get("result_shown_in_script") if isinstance(a, dict) else None
            if r is not None:
                check(r, f"my_actions[{i}].result_shown_in_script")
    return errors
