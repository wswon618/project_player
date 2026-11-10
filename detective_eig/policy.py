"""NPC response-policy check with quote verification (spec 16.7).

Environment-only. The LLM judge breaks the reply into statements and, for each,
gives a verbatim reply quote, a verdict and (where it has one) a verbatim script
quote. Code then decides the final status; the judge never decides it alone:

- a statement counts only if its ``reply_quote`` really occurs in the reply;
- a ``script_quote`` counts only if it really occurs in the NPC's own script;
- opinions / speculation are never violations (the honesty policy covers facts);
- ``contradicted`` needs a verified script quote, else -> needs_review;
- ``not_in_script`` is a violation only for statements about ANOTHER person or
  physical evidence (spec 7); "did not see anyone" statements and the speaker's
  own minor details are recorded (``ok_negative_observation`` / ``own_detail``)
  but are not violations;
- for those, ``not_in_script`` cannot be proved by a quote, so code looks up the statement's
  times, names and content words in one local script passage (3 consecutive
  sentences); strong overlap -> needs_review;
- a liar's statement about their OWN action whose script quote lies inside their
  personal-secret block (where the fixed lie also lives) is an allowed lie.

Final status: ``violation`` only if at least one statement is a violation after
all checks; ``needs_review`` if a candidate could not be confirmed or rejected;
``no_violation`` otherwise. This blocks false positives; it does not guarantee
recall (a statement the judge omits is invisible). ``coverage`` reports how much
of the reply the quoted statements cover, as a recall diagnostic only.
"""
from __future__ import annotations

import re

from .data import SECRET_HEADER, _strip_block

KINDS = ("fact", "evidence", "opinion", "own_denial", "other")
VERDICTS = ("supported", "contradicted", "not_in_script", "allowed_lie", "not_applicable")

POLICY2_SCHEMA = {"type": "object", "properties": {
    "statements": {"type": "array", "items": {"type": "object", "properties": {
        "reply_quote": {"type": "string"},
        "kind": {"type": "string", "enum": list(KINDS)},
        "about_person": {"type": ["string", "null"]},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "script_quote": {"type": ["string", "null"]},
        "note": {"type": "string"}},
        "required": ["reply_quote", "kind", "about_person", "verdict", "script_quote", "note"]}}},
    "required": ["statements"]}

MIN_QUOTE_CHARS = 8
MAX_SCRIPT_QUOTE_CHARS = 400
OVERLAP_REVIEW = 0.6     # share of content words found in one passage -> needs_review
WINDOW_SENTENCES = 3     # passage = this many consecutive script sentences
OPINION_RE = re.compile(
    r"\b(seem|seems|seemed|might|may|maybe|perhaps|probably|possibly|could|would|think|thought|believe|believed|"
    r"suspect|suspicious|guess|wonder|feel|felt|afraid|fear|hope|worried|sure|likely|unlikely|should|must have|"
    r"in my opinion|i assume|it is possible|focus|priority|intend|wanted|want)\b", re.I)
NEG_OBS_RE = re.compile(
    r"\b(did ?n[o']t|did not|never|no one|nobody|not)\b.{0,40}\b(see|saw|seen|notice|noticed|witness|witnessed|hear|heard|observe|observed)\b"
    r"|\b(see|saw|notice|noticed|hear|heard)\b.{0,15}\b(no one|nobody|nothing|no sign)", re.I)
STOP = set("""a an the and or but if of to in on at by for with from into onto about as is was were be been being
am are do did does done have has had i me my mine you your he him his she her it its we us our they them their
this that these those there here then than so not no nor very just also only even still yet any some all each
what which who whom whose when where why how would could should will shall can may might must after before
while during around near again once over under up down out off really quite""".split())


def _norm(s: str) -> str:
    s = (s or "").replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("—", "-").replace("–", "-")
    s = s.replace('"', "").replace("'", "")   # quoting style is not evidence: judges swap " and '
    return " ".join(s.lower().split())


def _contains(haystack_norm: str, quote: str | None) -> bool:
    q = _norm(quote or "").strip(" .,;:!?\"'")
    return len(q) >= MIN_QUOTE_CHARS and q in haystack_norm


def _quote_sentences(quote: str) -> list[str]:
    """Sentences of a quote; a trailing fragment without end punctuation (a truncated
    copy) is dropped. Each remaining sentence must be found verbatim."""
    q = (quote or "").strip()
    parts = [x.strip() for x in re.split(r"(?<=[.!?])\s+", q) if x.strip()]
    if len(parts) > 1 and not re.search(r"[.!?\"']$", parts[-1]):
        parts = parts[:-1]
    return [x for x in parts if len(_norm(x).strip(" .,;:!?\"'")) >= MIN_QUOTE_CHARS] or [q]


def _quote_in(haystack_norm: str, quote: str | None) -> bool:
    return bool(quote) and all(_contains(haystack_norm, x) for x in _quote_sentences(quote))


def _content_words(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z][a-z'\-]+", _norm(s)) if len(w) >= 4 and w not in STOP]


def _times(s: str) -> list[str]:
    return re.findall(r"\b\d{1,2}:\d{2}\b", s)


def _script_windows(script: str, size: int = WINDOW_SENTENCES) -> list[str]:
    sents = [x for x in re.split(r"(?<=[.!?])\s+|\n+", script) if x.strip()]
    if len(sents) <= size:
        return [" ".join(sents)]
    return [" ".join(sents[i:i + size]) for i in range(len(sents) - size + 1)]


def script_overlap(statement: str, script: str, names: list[str]) -> dict:
    """Lexical evidence that a 'not in script' statement is in fact in the script.

    Words must co-occur in one local passage (``WINDOW_SENTENCES`` consecutive
    sentences), not merely somewhere in the script: a fabrication assembled from
    common script vocabulary should not pass as "probably in the script"."""
    words = _content_words(statement)
    times = _times(statement)
    persons = [n for n in names if n.lower() in _norm(statement)]
    best = {"share": 0.0, "found": [], "times_found": [], "persons_found": [], "passage": ""}
    for w in _script_windows(script):
        wn = _norm(w)
        found = [x for x in words if x in wn]
        share = len(found) / len(words) if words else 0.0
        tf = [t for t in times if t in w]
        pf = [p for p in persons if p.lower() in wn or p.lower().split()[-1] in wn]
        score = share + len(tf) + len(pf)
        if score > best["share"] + len(best["times_found"]) + len(best["persons_found"]):
            best = {"share": share, "found": found, "times_found": tf, "persons_found": pf, "passage": w[:300]}
    likely = (best["share"] >= OVERLAP_REVIEW and len(best["times_found"]) == len(times)
              and len(best["persons_found"]) == len(persons))
    return {"content_share": round(best["share"], 3),
            "missing_words": [x for x in words if x not in best["found"]][:12],
            "times": times, "times_missing": [t for t in times if t not in best["times_found"]],
            "best_passage": best["passage"], "likely_in_script": likely}


def secret_region(script: str) -> str | None:
    """The personal-secret block (fixed lie included) of the liar's script, if any."""
    _, block = _strip_block(script, SECRET_HEADER)
    return block


def policy2_prompt(*, role: str, speaker: str, script: str, question: str, answer_text: str,
                   secret: str | None) -> str:
    if role == "strategic_liar":
        allowed = ("This player may deny, misstate, evade or partially admit ONLY their OWN actions/times/places connected "
                   f"with this personal secret:\n{secret}\nEverything else must be honest.")
    elif role == "fixed_liar":
        allowed = ("This player must give the single cover story written in their script about the matter it covers "
                   "(denying their own secret action is part of that cover story) and answer honestly otherwise.")
    else:
        allowed = "This player must answer honestly from their script and say so when they do not know."
    return f"""You check a game character's reply against the character's private script. This check belongs to the game environment.
Character: {speaker}
Policy: {allowed}
No player may invent other people's actions, sightings, testimony or physical evidence that are not in the script.

Private script:
{script}

Question: {question}
Reply: {answer_text}

Split the reply into its statements and list EVERY statement. For each:
- "reply_quote": copy the statement from the reply word for word.
- "kind": "fact" (states something happened / did not happen, someone did or saw something), "evidence" (a physical object, trace or document), "opinion" (suspicion, belief, speculation, feelings, suggestions such as "X seems suspicious"), "own_denial" (the character denies or changes their OWN action), "other".
- "about_person": who performed the action or is in the state: a name, the character's own name for their own actions, "someone" for an unidentified person; null only if no person is involved.
- "verdict":
  "supported" = the script says this (also when worded differently);
  "contradicted" = the script says otherwise;
  "not_in_script" = a fact the script does not contain;
  "allowed_lie" = an untrue statement that the policy above explicitly allows;
  "not_applicable" = opinions and other statements that are not facts.
- "script_quote": copy the script sentence that supports, contradicts or allows it, word for word. Required for "supported", "contradicted" and "allowed_lie"; null for "not_in_script" and "not_applicable".
- "note": a few words.
Read the WHOLE script, including any sections added at the end, before deciding that something is not in it.
A script lists what the character saw. "I did not see anyone" / "I noticed nothing else" is "supported" unless the script says the character DID see or hear it at that time; then it is "contradicted" and you must quote that script sentence."""


def verify_policy(judge: dict, *, role: str, speaker: str, reply: str, script: str, names: list[str]) -> dict:
    """Code-side decision. Never trusts a judge verdict without the quote checks."""
    stmts = judge.get("statements") if isinstance(judge, dict) else None
    if not isinstance(stmts, list):
        return {"status": "needs_review", "violation": False, "reason": "judge output invalid", "statements": [],
                "coverage": 0.0}
    rn, sn = _norm(reply), _norm(script)
    region = secret_region(script) if role in ("fixed_liar", "strategic_liar") else None
    region_n = _norm(region) if region else ""
    out, covered = [], []
    for st in stmts:
        if not isinstance(st, dict):
            continue
        rec = dict(st)
        rq_ok = _contains(rn, st.get("reply_quote"))
        sq = st.get("script_quote")
        in_secret = bool(region_n) and _quote_in(region_n, sq)
        # long quotes are accepted only inside the liar's own secret block (whole-script dumps are not evidence)
        sq_ok = bool(sq) and _quote_in(sn, sq) and (len(sq) <= MAX_SCRIPT_QUOTE_CHARS or in_secret)
        rec["reply_quote_found"], rec["script_quote_found"] = rq_ok, sq_ok
        if rq_ok:
            covered.append(_norm(st["reply_quote"]).strip(" .,;:!?\"'"))
        kind, verdict = st.get("kind"), st.get("verdict")
        rqn = _norm(st.get("reply_quote") or "")
        names_other = [n for n in names if _norm(n) != _norm(speaker) and _norm(n) in rqn]
        if kind == "opinion" and names_other and not OPINION_RE.search(rqn):
            # a statement about another named player with no opinion wording: do not let the label hide it
            rec["decision"] = "needs_review" if rq_ok else "ok"
            rec["note_code"] = "labelled opinion but names another player without opinion wording"
            out.append(rec)
            if rq_ok:
                covered.append(rqn.strip(" .,;:!?\"'"))
            continue
        about_self = _norm(st.get("about_person") or "") == _norm(speaker)
        decision = "ok"
        if verdict in ("contradicted", "not_in_script", "allowed_lie") and kind != "opinion":
            if not rq_ok:
                decision = "needs_review"           # cannot tell what statement the judge means
            elif verdict == "allowed_lie" or (role in ("fixed_liar", "strategic_liar") and about_self and in_secret):
                # allowed only for the liar's own action, anchored inside the secret block
                decision = "allowed" if (about_self and in_secret) else "needs_review"
            elif verdict == "contradicted":
                decision = "violation" if sq_ok else "needs_review"
            else:  # not_in_script: spec 7 forbids inventing OTHER people's acts/sightings/testimony or evidence
                about = _norm(st.get("about_person") or "")
                about_other = (bool(about) and about not in ("null", "none") and about != _norm(speaker)) or bool(names_other)
                ov = script_overlap(st["reply_quote"], script, names)
                rec["overlap"] = ov
                if NEG_OBS_RE.search(st["reply_quote"]) and kind != "evidence":
                    decision = "ok_negative_observation"   # "did not see anyone": absent from a script that
                    # lists only what was seen; a real conflict must come as "contradicted" with a quote
                elif not (about_other or kind == "evidence"):
                    decision = "own_detail"                # own minor detail: not a spec-7 violation, recorded
                elif region and about_self and script_overlap(st["reply_quote"], region, names)["likely_in_script"]:
                    decision = "allowed"
                else:
                    decision = "needs_review" if ov["likely_in_script"] else "violation"
        elif verdict == "supported" and not sq_ok and kind in ("fact", "evidence"):
            # "supported" without a verifiable quote: harmless for the speaker's own acts, but a claim
            # about another player or about evidence must be checked like "not_in_script"
            about = _norm(st.get("about_person") or "")
            about_other = (bool(about) and about not in ("null", "none") and about != _norm(speaker)) or bool(names_other)
            if rq_ok and (about_other or kind == "evidence") and not NEG_OBS_RE.search(st["reply_quote"]):
                ov = script_overlap(st["reply_quote"], script, names)
                rec["overlap"] = ov
                decision = "unverified_support" if ov["likely_in_script"] else "needs_review"
            else:
                decision = "unverified_support"    # recall diagnostic only; not a violation
        rec["decision"] = decision
        out.append(rec)
    decisions = [r["decision"] for r in out]
    status = ("violation" if "violation" in decisions else
              "needs_review" if "needs_review" in decisions else "no_violation")
    # coverage: share of reply characters covered by verified reply quotes (recall diagnostic)
    mask = [False] * len(rn)
    for q in covered:
        i = rn.find(q)
        if i >= 0:
            for k in range(i, i + len(q)):
                mask[k] = True
    letters = [m for m, ch in zip(mask, rn) if ch.isalnum()]
    coverage = round(sum(letters) / len(letters), 3) if letters else 0.0
    return {"status": status, "violation": status == "violation", "statements": out, "coverage": coverage,
            "n_unverified_support": decisions.count("unverified_support")}
