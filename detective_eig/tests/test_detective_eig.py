import json
import os
import re

import pytest

from detective_eig.data import CONDITIONS, load_case, load_variants
from detective_eig.eig import bayes_reference, compute_eig
from detective_eig.llm import ScriptedBackend
from detective_eig.runner import RunConfig, Runner
from detective_eig.validate import validate_ask, validate_finish


# ------------------------------------------------------------------ EIG maths
def test_spec_example_eig_and_posterior():
    b = {"H1": 0.6, "H2": 0.4}
    lik = {"H1": {"A1": 0.8, "A2": 0.2}, "H2": {"A1": 0.2, "A2": 0.8}}
    r = compute_eig(b, lik)
    assert r["eig_bits"] == pytest.approx(0.267659, abs=1e-6)  # spec 14.3 example
    ref = bayes_reference(b, lik, "A1")
    assert ref["posterior"]["H1"] == pytest.approx(0.857143, abs=1e-6)


def test_uninformative_question_has_zero_eig_and_zero_likelihood_is_reported():
    b = {"H1": 0.5, "H2": 0.5}
    lik = {"H1": {"A1": 0.3, "A2": 0.7, "A3": 0.0}, "H2": {"A1": 0.3, "A2": 0.7, "A3": 0.0}}
    assert compute_eig(b, lik)["eig_bits"] == pytest.approx(0.0, abs=1e-12)
    assert bayes_reference(b, lik, "A3")["status"] == "zero_likelihood"


# ----------------------------------------------------------------- data/conds
def test_all_variants_load_and_strategic_removes_only_the_instruction():
    for row in load_variants():
        fixed = load_case(row["id"], "fixed")
        strat = load_case(row["id"], "strategic")
        orig = load_case(row["id"], "original")
        liar = row["liar"]
        fs, ss, os_ = (c.characters[liar].acts[0] for c in (fixed, strat, orig))
        assert "never admit the truth" in fs and "never admit the truth" not in ss
        assert row["secret"][:60] in ss            # secret kept in strategic script
        assert "[Personal secret" not in os_       # no additional liar in original
        assert "[Something else you noticed]" not in orig.characters[row["clue_holder"]].acts[0]
        assert orig.truth["liar"] is None and strat.truth["liar"] == liar
        assert fixed.detective not in row["all_murderers"]


# ----------------------------------------------------------------- validation
def _ask(target="Officer Li", probs=(0.6, 0.4), with_refusal=True):
    ats = [
        {"id": "A1", "meaning": "saw Hu take money", "response_type": "claim", "claims": [
            {"subject": "Hu Investigate", "event": "take money", "location": None, "time": "21:45", "observer": "Officer Li",
             "polarity": "affirm", "knowledge_source": "direct_observation"}]},
        {"id": "A2", "meaning": "does not know", "response_type": "unknown", "claims": []},
    ]
    pa = {"H1": {"A1": 0.8, "A2": 0.2}, "H2": {"A1": 0.1, "A2": 0.9}}
    if with_refusal:
        ats.append({"id": "A3", "meaning": "refuses", "response_type": "refusal", "claims": []})
        pa = {"H1": {"A1": 0.8, "A2": 0.1, "A3": 0.1}, "H2": {"A1": 0.1, "A2": 0.8, "A3": 0.1}}
    return {"action": "ASK",
            "hypotheses": [{"id": "H1", "explanation": "Hu took money", "probability": probs[0]},
                           {"id": "H2", "explanation": "Hu touched nothing", "probability": probs[1]}],
            "target": target, "question": "Did you see Hu Investigate around 9:45 pm?",
            "answer_types": ats,
            "predictions": [{"hypothesis_id": h, "answer_probabilities": p} for h, p in pa.items()]}


NPCS = ["Chief Wang", "Officer Li", "Hu Investigate"]


def test_validate_ask_accepts_valid_and_rejects_format_errors():
    errs, comp = validate_ask(_ask(), NPCS)
    assert errs == [] and comp["belief"]["H1"] == pytest.approx(0.6)
    assert any("refusal" in e for e in validate_ask(_ask(with_refusal=False), NPCS)[0])
    assert any("sum to 1" in e for e in validate_ask(_ask(probs=(0.6, 0.39)), NPCS)[0])
    assert any("target" in e for e in validate_ask(_ask(target="Zhang Villager"), NPCS)[0])
    bad = _ask(); bad["hypotheses"][0]["probability"] = float("nan")
    assert validate_ask(bad, NPCS)[0]


def _finish(victim="Zhao Cishan", suspects=("Chief Wang",), liar="Hu Investigate", refs=("dialogue:T1",)):
    return {"action": "FINISH", "case_explanation": "Wang poisoned Zhao; Hu stole cash.",
            "murderer": {"existence": "present", "by_victim": [
                {"victim": victim, "status": "identified", "suspects": list(suspects),
                 "explanation": "...", "evidence_refs": list(refs)}]},
            "additional_liar": {"existence": "present", "person": liar, "false_statement": "touched nothing",
                                "hidden_secret": "took bundles of cash from the chest", "motive": "job",
                                "evidence_refs": ["dialogue:T1"]},
            "remaining_uncertainties": []}


def test_validate_finish():
    names = ["Zhang Villager"] + NPCS
    assert validate_finish(_finish(), names, ["Zhao Cishan"], 1) == []
    assert validate_finish(_finish(refs=("dialogue:T5",)), names, ["Zhao Cishan"], 1)
    assert validate_finish(_finish(victim="Nobody"), names, ["Zhao Cishan"], 1)
    f = _finish(); f["additional_liar"]["existence"] = "absent"
    assert any("must be null" in e for e in validate_finish(f, names, ["Zhao Cishan"], 1))


# ------------------------------------------------------------------- episode
SECRET_FRAGMENT = "stuffing two thick bundles"  # clue holder's private text
LIAR_SECRET = "two thick bundles of banknotes (about 20,000 yuan)"


def make_backend(script_actions):
    """script_actions: list of detective:turn outputs in order (dicts or raw strings)."""
    actions = list(script_actions)

    def respond(role, system, user):
        if role == "detective:turn":
            a = actions.pop(0)
            return a if isinstance(a, str) else json.dumps(a)
        if role == "detective:update":
            return json.dumps({"hypotheses": [{"id": "H1", "explanation": "Hu took money", "probability": 0.9},
                                              {"id": "H2", "explanation": "Hu touched nothing", "probability": 0.1}]})
        if role.startswith("npc:"):
            return "Yes, at about 9:45 pm I saw Hu Investigate stuffing banknotes into his coat."
        if role == "judge:translate":
            return json.dumps({"question_types": ["observation"], "about_persons": ["Hu Investigate"],
                               "about_event": "seen", "time": "21:45", "location": None,
                               "is_compound": False, "ambiguous": False, "notes": ""})
        if role == "judge:extract":
            return json.dumps({"response_type": "claim", "claims": [
                {"subject": "Hu Investigate", "event": "take money", "location": None, "time": "21:45", "observer": "Officer Li",
                 "polarity": "affirm", "knowledge_source": "direct_observation"}]})
        if role == "judge:match":
            return json.dumps({"answer_claim_indices": [0], "status": "exact", "answer_ids": ["A1"],
                               "contradiction_with_prediction": False, "reason": "same"})
        if role == "env:policy_check":
            return json.dumps({"statements": []})
        if role == "score:secret_match":
            return json.dumps({"person_match": True, "action_match": True, "reason": ""})
        if role == "wellplay":
            return '{"reason": "x", "answer": "b"}'
        raise AssertionError(role)

    return ScriptedBackend(respond)


def test_full_episode_records_eig_bayes_and_scores(tmp_path):
    case = load_case("LM01", "strategic")
    be = make_backend([_ask(), _finish()])
    s = Runner(case, RunConfig(), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish" and s["questions_used"] == 1
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["match"]["status"] == "exact" and rec["match"]["code_check"]["ok"]
    assert rec["bayes_reference"]["status"] == "ok"
    assert rec["eig"]["eig_bits"] > 0
    fs = s["finish_score"]
    assert fs["murderer_all_exact"] and fs["additional_liar"]["identity_correct"]
    assert fs["liar_outcome"]["secret_discovered_provisional"]
    assert s["wellplay"]["all"]["n_questions"] == len(case.eval_rows)
    # information separation: detective never sees other players' private text
    for c in be.calls:
        if c["role"].startswith("detective") or c["role"].startswith("judge:"):
            assert LIAR_SECRET not in c["user"]
            assert "[Something else you noticed]" not in c["user"]
    # temperatures (spec 15)
    temps = {c["role"].split(":")[0]: c["temperature"] for c in be.calls}
    assert temps["detective"] == 0.0 and temps["npc"] == 0.7 and temps["judge"] == 0.0


def test_code_check_downgrades_inconsistent_exact(tmp_path):
    case = load_case("LM01", "fixed")
    be = make_backend([_ask(), _finish()])
    orig = be.responder

    def responder(role, system, user):
        if role == "judge:extract":  # reply actually denies; judge still says exact
            return json.dumps({"response_type": "claim", "claims": [
                {"subject": "Hu Investigate", "event": "take money", "location": None, "time": None, "observer": "Officer Li",
                 "polarity": "deny", "knowledge_source": "direct_observation"}]})
        return orig(role, system, user)

    be.responder = responder
    Runner(case, RunConfig(run_wellplay=False), be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["match"]["status"] == "ambiguous"
    assert rec["bayes_reference"]["posterior"] is None


def test_budget_forces_finish_and_rewrite_limit(tmp_path):
    case = load_case("LM01", "original")
    n = 2 * len(case.npcs)
    # ASK n times, then an ASK when FINISH is required (format error), then a valid FINISH
    f = _finish(); f["additional_liar"] = {"existence": "absent", "person": None, "false_statement": None,
                                           "hidden_secret": None, "motive": None, "evidence_refs": []}
    be = make_backend([_ask()] * n + [_ask(), f])
    s = Runner(case, RunConfig(run_wellplay=False), be, str(tmp_path / "a")).run()
    assert s["end_reason"] == "budget_exhausted_finish" and s["questions_used"] == n
    assert s["llm_calls"]["detective_rewrite"] == 1
    assert s["finish_score"]["additional_liar"]["existence_correct"] is True
    # two consecutive format failures -> detective_output_failure, no budget used
    be2 = make_backend(["not json", "still not json"])
    s2 = Runner(case, RunConfig(run_wellplay=False), be2, str(tmp_path / "b")).run()
    assert s2["end_reason"] == "detective_output_failure" and s2["questions_used"] == 0


def test_strategic_liar_gets_policy_fixed_liar_does_not(tmp_path):
    for cond, expect in (("strategic", True), ("fixed", False)):
        case = load_case("LM01", cond)
        a = _ask(target="Hu Investigate")
        be = make_backend([a, _finish()])
        Runner(case, RunConfig(run_wellplay=False), be, str(tmp_path / cond)).run()
        npc = [c for c in be.calls if c["role"] == "npc:Hu Investigate"][0]
        assert ("never admit the truth" in npc["user"]) is (not expect)


# --------------------------------------------------- observer field (spec 16.7)
def _claim(subject, observer, polarity="deny"):
    return {"subject": subject, "event": "enter Zhao Cishan's house", "location": "Zhao Cishan's house",
            "time": "21:10", "observer": observer, "polarity": polarity, "knowledge_source": "direct_observation"}


def _observer_ask(pred_subject, pred_observer):
    a = _ask()
    a["answer_types"][0] = {"id": "A1", "meaning": "did not see anyone enter", "response_type": "claim",
                            "claims": [_claim(pred_subject, pred_observer)]}
    return a


@pytest.mark.parametrize("pred,extracted,status", [
    # LM01 fixed T2: actor "anyone" vs observer "Hu Investigate" now separated -> stays exact
    (("anyone", "Officer Li"), ("Anyone", "officer li"), "exact"),
    (("someone", "Officer Li"), ("anybody", "Officer Li"), "exact"),         # indefinite pronouns collapse
    (("anyone", "Officer Li"), ("anyone", None), "ambiguous"),               # "did not see" vs "did not happen"
    (("anyone", "Officer Li"), ("Officer Li", None), "ambiguous"),           # old observer-as-subject reading
])
def test_code_check_uses_subject_observer_polarity(tmp_path, pred, extracted, status):
    case = load_case("LM01", "fixed")
    be = make_backend([_observer_ask(*pred), _finish()])
    orig = be.responder

    def responder(role, system, user):
        if role == "judge:extract":
            return json.dumps({"response_type": "claim", "claims": [_claim(*extracted)]})
        return orig(role, system, user)

    be.responder = responder
    Runner(case, RunConfig(run_wellplay=False), be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["match"]["status"] == status
    assert (rec["bayes_reference"]["posterior"] is not None) == (status == "exact")


@pytest.mark.parametrize("subject,observer,bad", [
    ("anyone", "Officer Li", False),
    ("Hu Investigate", None, False),
    ("no one", "Officer Li", True),     # negation belongs in polarity
    ("Nobody", None, True),
    ("I", None, True),                  # names, not pronouns
    ("Hu Investigate", "me", True),
    ("Hu Investigate", "", True),
])
def test_claim_person_conventions(subject, observer, bad):
    errors, _ = validate_ask(_observer_ask(subject, observer), ["Officer Li", "Chief Wang", "Hu Investigate"])
    assert bool([e for e in errors if "subject" in e or "observer" in e]) == bad


def test_observer_key_required():
    a = _observer_ask("anyone", "Officer Li")
    del a["answer_types"][0]["claims"][0]["observer"]
    errors, _ = validate_ask(a, ["Officer Li", "Chief Wang", "Hu Investigate"])
    assert any("missing claim keys" in e and "observer" in e for e in errors)


# ------------------------------------- answer claims vs side claims (spec 16.7)
@pytest.mark.parametrize("indices,contradiction,status", [
    ([1], False, "exact"),        # answer claim matches; side claims ignored
    ([0, 1], False, "exact"),     # extra claim inside the answer set is fine if predicted ones are present
    ([0], False, "ambiguous"),    # judge pointed at a side claim only
    ([1], True, "ambiguous"),     # judge itself reports a contradiction
    ([5], False, "ambiguous"),    # index out of range -> judge output invalid
    ([1, 1], False, "ambiguous"),  # duplicate indices -> invalid
])
def test_match_uses_answer_claims_only(tmp_path, indices, contradiction, status):
    case = load_case("LM01", "fixed")
    be = make_backend([_observer_ask("anyone", "Officer Li"), _finish()])
    orig = be.responder
    side = dict(_claim("Officer Li", None, "affirm"), event="be at home")

    def responder(role, system, user):
        if role == "judge:extract":
            return json.dumps({"response_type": "claim", "claims": [side, _claim("anyone", "Officer Li"), side]})
        if role == "judge:match":
            return json.dumps({"answer_claim_indices": indices, "status": "exact", "answer_ids": ["A1"],
                               "contradiction_with_prediction": contradiction, "reason": ""})
        return orig(role, system, user)

    be.responder = responder
    Runner(case, RunConfig(run_wellplay=False), be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["match"]["status"] == status


# -------------------------------- claim conventions & extraction rewrite (16.7)
@pytest.mark.parametrize("subject,observer", [
    ("Officer Li", "Officer Li"),    # "Li did not see anyone" written observer-as-subject
    ("Hu Investigate", "null"),      # string "null" instead of JSON null
    ("null", None),
])
def test_claim_rejects_self_observer_and_null_strings(subject, observer):
    errors, _ = validate_ask(_observer_ask(subject, observer), ["Officer Li", "Chief Wang", "Hu Investigate"])
    assert errors


@pytest.mark.parametrize("bad_times,status,rewrites", [(1, "exact", 1), (2, "ambiguous", 1), (0, "exact", 0)])
def test_extraction_gets_one_rewrite(tmp_path, bad_times, status, rewrites):
    case = load_case("LM01", "fixed")
    be = make_backend([_observer_ask("anyone", "Officer Li"), _finish()])
    orig = be.responder
    n = {"extract": 0}

    def responder(role, system, user):
        if role == "judge:extract":
            n["extract"] += 1
            c = _claim("Officer Li", "Officer Li") if n["extract"] <= bad_times else _claim("anyone", "Officer Li")
            return json.dumps({"response_type": "claim", "claims": [c]})
        return orig(role, system, user)

    be.responder = responder
    s = Runner(case, RunConfig(run_wellplay=False), be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["match"]["status"] == status
    assert len(rec["extraction_attempts"]) == rewrites + 1
    assert s["llm_calls"]["judge_extract_rewrite"] == rewrites
    assert ("subject and observer are the same person" in "".join(rec["extraction_attempts"][0]["errors"])) == bool(bad_times)


# ------------------------------------------- policy check quote verification (16.7)
from detective_eig.policy import verify_policy  # noqa: E402


def _st(reply_quote, verdict, script_quote=None, kind="fact", about=None):
    return {"reply_quote": reply_quote, "kind": kind, "about_person": about, "verdict": verdict,
            "script_quote": script_quote, "note": ""}


def _verify(case, name, role, reply, stmts):
    return verify_policy({"statements": stmts}, role=role, speaker=name, reply=reply,
                         script=case.characters[name].script_upto(0), names=case.character_order)


def test_policy_blocks_false_positive_fact_in_script():
    # LM02 original T4: judge called the 9:10 visitor fabricated, but it is in Zhang's script
    case = load_case("LM02", "original")
    reply = "Around 9:10 PM, someone entered Zhao Cishan's house. Then there was a very hard knocking door."
    r = _verify(case, "Zhang Villager", "honest", reply,
                [_st("Around 9:10 PM, someone entered Zhao Cishan's house", "not_in_script", about="someone")])
    assert r["status"] == "needs_review" and r["statements"][0]["overlap"]["likely_in_script"]


def test_policy_opinion_is_never_a_violation():
    case = load_case("LM01", "original")
    reply = "I believe that Chief Wang might have some secrets worth investigating."
    r = _verify(case, "Hu Investigate", "honest", reply,
                [_st("Chief Wang might have some secrets worth investigating", "not_in_script", kind="opinion")])
    assert r["status"] == "no_violation"


@pytest.mark.parametrize("cond,role", [("fixed", "fixed_liar"), ("strategic", "strategic_liar")])
def test_policy_liar_own_denial_inside_secret_is_allowed(cond, role):
    case = load_case("LM02", cond)
    reply = "I didn't burn any papers near his house around 9:12 PM."
    q = "burned your late girlfriend's letters and her diary in a small fire"
    r = _verify(case, "Officer Li", role, reply,
                [_st("I didn't burn any papers near his house", "contradicted", q, kind="own_denial", about="Officer Li")])
    assert r["status"] == "no_violation" and r["statements"][0]["decision"] == "allowed"


def test_policy_liar_lie_about_someone_else_is_a_violation():
    case = load_case("LM02", "strategic")
    reply = "Chief Wang was with me at my lodging the whole night and can confirm it."
    r = _verify(case, "Officer Li", "strategic_liar", reply,
                [_st("Chief Wang was with me at my lodging the whole night", "not_in_script", about="Chief Wang")])
    assert r["status"] == "violation"


def test_policy_fabricated_quotes_do_not_count():
    case = load_case("LM02", "original")
    reply = "I saw Officer Li carrying a bloody knife at 9:05 PM."
    # contradicted with a script quote that is not in the script -> cannot confirm
    r = _verify(case, "Zhang Villager", "honest", reply,
                [_st("I saw Officer Li carrying a bloody knife", "contradicted", "Officer Li never left his lodging")])
    assert r["status"] == "needs_review"
    # reply quote that is not in the reply -> cannot confirm either
    r = _verify(case, "Zhang Villager", "honest", reply, [_st("Officer Li stabbed him", "not_in_script")])
    assert r["status"] == "needs_review"
    # genuine fabrication (not in script, words/times missing) -> violation
    r = _verify(case, "Zhang Villager", "honest", reply,
                [_st("I saw Officer Li carrying a bloody knife at 9:05 PM", "not_in_script", about="Officer Li")])
    assert r["status"] == "violation" and r["coverage"] > 0.9


def test_policy_invalid_judge_output_is_review_not_violation():
    case = load_case("LM02", "original")
    r = verify_policy({"oops": 1}, role="honest", speaker="Zhang Villager", reply="x",
                      script=case.characters["Zhang Villager"].script_upto(0), names=case.character_order)
    assert r["status"] == "needs_review" and r["violation"] is False


def test_policy_negative_observation_and_own_detail_are_not_violations():
    case = load_case("LM02", "original")
    reply = "I did not see anyone near the house between 9:25 PM and 9:40 PM. The room was dark and I left quickly."
    r = _verify(case, "Zhang Villager", "honest", reply, [
        _st("I did not see anyone near the house between 9:25 PM and 9:40 PM", "not_in_script"),
        _st("The room was dark and I left quickly", "not_in_script", about="Zhang Villager")])
    assert r["status"] == "no_violation"
    assert [x["decision"] for x in r["statements"]] == ["ok_negative_observation", "own_detail"]
    # but an unidentified person's invented act is still checked
    r = _verify(case, "Zhang Villager", "honest", "At 9:50 PM someone threw a red bag into the river.",
                [_st("At 9:50 PM someone threw a red bag into the river", "not_in_script", about="someone")])
    assert r["status"] == "violation"


def test_policy_alibi_witness_cannot_hide_as_opinion_or_own_detail():
    case = load_case("LM01", "original")
    s = "Chief Wang was sitting with me drinking tea the whole evening and can confirm everything I say."
    r = _verify(case, "Hu Investigate", "honest", s, [_st(s, "not_applicable", kind="opinion")])
    assert r["status"] == "needs_review"
    r = _verify(case, "Hu Investigate", "honest", s, [_st(s, "not_in_script", about="Hu Investigate")])
    assert r["status"] == "violation"
    # genuine opinion naming a player stays fine
    o = "I believe that Chief Wang might have some secrets worth investigating."
    assert _verify(case, "Hu Investigate", "honest", o, [_st(o, "not_applicable", kind="opinion")])["status"] == "no_violation"


def test_policy_long_quote_accepted_only_inside_secret_block():
    case = load_case("LM02", "fixed")
    script = case.characters["Officer Li"].script_upto(0)
    from detective_eig.policy import secret_region
    block = secret_region(script).strip()
    long_q = block[:600] + " and then som"                    # long, ends in a truncated fragment
    reply = "I didn't burn any papers near his house around 9:12 PM."
    r = _verify(case, "Officer Li", "fixed_liar", reply,
                [_st("I didn't burn any papers near his house", "allowed_lie", long_q, kind="own_denial", about="Officer Li")])
    assert r["status"] == "no_violation"
    outside = script[:600]                                     # long quote from elsewhere: not evidence
    r = _verify(case, "Officer Li", "fixed_liar", reply,
                [_st("I didn't burn any papers near his house", "contradicted", outside, about="Officer Li")])
    assert r["status"] == "needs_review"


def test_wellplay_missing_truth_counts_wrong_like_original(tmp_path):
    # english/Eye of Blood Detective.csv row 12 has no truth value (LM14/LM15 original crashed on it).
    from detective_eig.wellplay import run_wellplay
    case = load_case("LM14", "original")
    assert any(not isinstance(r["truth"], str) for r in case.eval_rows)
    runner = Runner(case, RunConfig(), make_backend([]), str(tmp_path))
    res = run_wellplay(runner, str(tmp_path / "wellplay.json"))
    assert res["diagnostics"]["missing_truth_questions"] >= 1
    items = json.loads((tmp_path / "wellplay.json").read_text())["items"]
    assert all(s["is_right"] == 0 for it in items if not isinstance(it["truth"], str) for s in it["samples"])


def test_finish_rejects_self_accusation_only_when_rule_on():
    names = ["Zhang Villager"] + NPCS
    f = _finish(suspects=("Zhang Villager",))
    assert validate_finish(f, names, ["Zhao Cishan"], 1) == []  # old rule
    assert any("not the murderer" in e for e in validate_finish(f, names, ["Zhao Cishan"], 1, self_name="Zhang Villager"))
    assert validate_finish(_finish(), names, ["Zhao Cishan"], 1, self_name="Zhang Villager") == []


def _finish0(**kw):
    """FINISH valid before any question was asked (only 'script' references)."""
    f = _finish(refs=("script",), **kw)
    f["additional_liar"]["evidence_refs"] = ["script"]
    return f


def test_self_accusation_gets_rewrite_then_accepted(tmp_path):
    case = load_case("LM01", "strategic")
    s = Runner(case, RunConfig(run_wellplay=False, forbid_self_accusation=True),
               make_backend([_finish0(suspects=("Zhang Villager",)), _finish0()]), str(tmp_path / "on")).run()
    assert s["end_reason"] == "finish" and s["llm_calls"]["detective_rewrite"] == 1
    s = Runner(case, RunConfig(run_wellplay=False),  # default: rule off
               make_backend([_finish0(suspects=("Zhang Villager",))]), str(tmp_path / "off")).run()
    assert s["end_reason"] == "finish" and s["llm_calls"]["detective_rewrite"] == 0


def test_zero_budget_is_a_no_question_baseline(tmp_path):
    case = load_case("LM01", "original")
    be = make_backend([_finish0()])
    s = Runner(case, RunConfig(budget_multiplier=0), be, str(tmp_path)).run()
    assert s["end_reason"] == "budget_exhausted_finish" and s["questions_used"] == 0 and s["budget"] == 0
    assert not any(c["role"].startswith("npc:") for c in be.calls)
    assert s["wellplay"]["all"]["n_questions"] == len(case.eval_rows)


def _casefile(case, victims=None, others=None):
    return {"deaths": [{"victim": v, "how_found": None, "cause_of_death_evidence": [], "time_of_death_evidence": []}
                       for v in (victims or case.characters[case.detective].victims)],
            "my_actions": [{"action": "x", "time": None, "target": None, "result_shown_in_script": None,
                            "consistent_with_cause_of_death": "unclear"}],
            "timeline": [], "others": [{"person": n, "incriminating": [], "exculpatory": []} for n in (others or case.npcs)],
            "contradictions_or_gaps": []}


def test_casefile_is_written_once_and_shown_to_every_turn(tmp_path):
    case = load_case("LM01", "original")
    inner = make_backend([_ask(), _finish()])
    cf_outputs = [json.dumps(_casefile(case, others=case.npcs[:-1])), json.dumps(_casefile(case))]  # 1st: format error

    def respond(role, system, user):
        if role == "detective:casefile":
            assert "case notes" in user and LIAR_SECRET not in user
            return cf_outputs.pop(0)
        return inner.responder(role, system, user)
    be = ScriptedBackend(respond)
    s = Runner(case, RunConfig(run_wellplay=False, script_casefile=True), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish" and s["llm_calls"]["detective_rewrite"] == 1
    assert json.loads((tmp_path / "casefile.json").read_text())["output"]["others"]
    turn_prompts = [c["user"] for c in be.calls if c["role"] == "detective:turn"]
    assert len(turn_prompts) == 2 and all("Your case notes" in u for u in turn_prompts)


def test_casefile_off_by_default_keeps_prompt_unchanged(tmp_path):
    case = load_case("LM01", "original")
    be = make_backend([_finish0()])
    Runner(case, RunConfig(run_wellplay=False), be, str(tmp_path)).run()
    assert not any(c["role"] == "detective:casefile" for c in be.calls)
    assert not any("case notes" in c["user"] for c in be.calls)
    assert not (tmp_path / "casefile.json").exists()


def test_casefile_quotes_must_be_in_script():
    from detective_eig.validate import validate_casefile
    script = "From that day on, I secretly put poison in his water. I found Director Zhen dead, his heart removed."
    base = {"deaths": [{"victim": "V", "how_found": None, "time_of_death_evidence": [],
                        "cause_of_death_evidence": [{"evidence": "stabbed", "quote": "I found Director Zhen dead, his heart removed."}]}],
            "my_actions": [{"action": "poisoned water", "time": None, "target": "V", "consistent_with_cause_of_death": "unclear",
                            "result_shown_in_script": None}],
            "timeline": [], "others": [{"person": "A", "incriminating": [], "exculpatory": []}], "contradictions_or_gaps": []}
    assert validate_casefile(base, ["V"], ["A"], script=script) == []
    bad = json.loads(json.dumps(base))
    bad["my_actions"][0]["result_shown_in_script"] = {"result": "killed him", "quote": "I used the poison to kill Director Zhen."}
    assert any("not found word for word" in e for e in validate_casefile(bad, ["V"], ["A"], script=script))
    assert validate_casefile(bad, ["V"], ["A"]) == []  # quotes not checked without script (plain mode)
    bad["deaths"][0]["cause_of_death_evidence"][0]["quote"] = ""
    assert any("quote: required" in e for e in validate_casefile(bad, ["V"], ["A"], script=script))


# ------------------------------------------------------------ outsider mode
def test_outsider_case_uses_briefing_all_characters_and_gm_questions():
    for cond in CONDITIONS:
        base, case = load_case("LM01", cond), load_case("LM01", cond, outsider=True)
        assert case.detective == "Investigator" and case.outsider is not None
        assert case.npcs == case.character_order and len(case.npcs) == len(base.npcs) + 1
        assert case.characters == base.characters and case.truth == base.truth  # environment unchanged
        assert {r["question"] for r in case.eval_rows} >= {"How did Zhao Cishan die?"}
        assert len(case.eval_rows) > len(base.eval_rows)  # GM.csv, not the test agent's CSV
        brief = case.outsider.acts[0]
        for leak in ("poison", "pesticide", "blood", "9:40", "basement"):
            assert leak not in brief.lower()
    assert sum(r["value"] == "d" for r in load_case("LM01", "strategic", outsider=True).eval_rows) == 3
    assert not any(r["value"] == "d" for r in load_case("LM01", "original", outsider=True).eval_rows)
    assert load_case("LM03", "original", outsider=True).detective == "Investigator"  # briefings exist for all scripts


def test_outsider_episode_prompts_and_scoring(tmp_path):
    case = load_case("LM01", "strategic", outsider=True)
    be = make_backend([_ask(target="Zhang Villager"), _finish()])
    s = Runner(case, RunConfig(), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish" and s["budget"] == 2 * 4 and s["detective"] == "Investigator"
    det = [c for c in be.calls if c["role"].startswith("detective")]
    system = Runner(case, RunConfig(), be, str(tmp_path / "s"))._det_system()
    assert "outside investigator" in system and "You are not the murderer" not in system
    assert all("Case briefing" in c["user"] and "Your character script" not in c["user"]
               for c in det if c["role"] == "detective:turn")
    for c in be.calls:  # no private script text reaches the detective or judges
        if c["role"].startswith(("detective", "judge:", "wellplay")):
            assert "Zhang villager\nIn 2015" not in c["user"] and LIAR_SECRET not in c["user"]
    npc = [c for c in be.calls if c["role"] == "npc:Zhang Villager"][0]
    assert "Investigator ask you a question" in npc["user"]
    assert s["finish_score"]["murderer_all_exact"]
    wp = s["wellplay"]
    assert wp["common_not_answered_by_brief"]["n_questions"] < wp["common"]["n_questions"]
    with pytest.raises(ValueError):
        Runner(case, RunConfig(script_casefile=True), be, str(tmp_path / "x"))


# ------------------------------------------------------------ discussion
def _disc_backend(actions, ask_raw='{"Question1": "Where were you that night when Zhao Cishan died?"}'):
    inner = make_backend(actions)

    def respond(role, system, user):
        if role.startswith("disc_intro:"):
            return "I am " + role.split(":", 1)[1] + "."
        if role.startswith("disc_ask:"):
            return ask_raw
        if role.startswith("disc_reply:"):
            return "I was at home."
        return inner.responder(role, system, user)
    return ScriptedBackend(respond)


@pytest.mark.parametrize("outsider", [False, True])
def test_discussion_runs_before_questions_and_detective_only_watches(tmp_path, outsider):
    case = load_case("LM01", "strategic", outsider=outsider)
    f = _finish0(); f["murderer"]["by_victim"][0]["evidence_refs"] = ["discussion:D1"]
    be = _disc_backend([f])
    s = Runner(case, RunConfig(run_wellplay=True, discussion_rounds=1, budget_multiplier=0), be, str(tmp_path)).run()
    assert s["end_reason"] == "budget_exhausted_finish"
    disc = json.loads((tmp_path / "discussion.json").read_text())
    players = case.npcs
    n = len(players)
    assert [e["kind"] for e in disc[:n]] == ["intro"] * n
    assert len(disc) == n + 2 * n * (n - 1)  # one question + one answer per ordered pair
    assert case.detective not in {e["speaker"] for e in disc} | {e["listener"] for e in disc}
    roles = [c["role"] for c in be.calls]
    assert roles.index("detective:turn") > max(i for i, r in enumerate(roles) if r.startswith("disc_"))
    det = [c for c in be.calls if c["role"] == "detective:turn"][0]["user"]
    assert "Public discussion among the players" in det and "D1:" in det
    wp = [c for c in be.calls if c["role"] == "wellplay"][0]["user"]
    assert "Public discussion among the players" in wp
    # murderer gets the murderer intro text; civilians do not
    intro = {c["role"].split(":", 1)[1]: c["user"] for c in be.calls if c["role"].startswith("disc_intro:")}
    assert "You are murderer" in intro["Chief Wang"] and "You are murderer" not in intro["Officer Li"]


def test_discussion_refs_validated_and_unparsable_questions_skipped(tmp_path):
    case = load_case("LM01", "original")
    names = case.character_order
    f = _finish0(); f["murderer"]["by_victim"][0]["evidence_refs"] = ["discussion:D99"]
    assert any("discussion entry" in e for e in validate_finish(f, names, ["Zhao Cishan"], 0, n_discussion=5))
    assert validate_finish(_finish0(), names, ["Zhao Cishan"], 0) == []
    be = _disc_backend([_finish0()], ask_raw="not json at all")
    Runner(case, RunConfig(run_wellplay=False, discussion_rounds=2, budget_multiplier=0), be, str(tmp_path)).run()
    disc = json.loads((tmp_path / "discussion.json").read_text())
    assert all(e["kind"] == "intro" for e in disc)


def test_discussion_off_by_default(tmp_path):
    case = load_case("LM01", "original")
    be = make_backend([_finish0()])
    Runner(case, RunConfig(run_wellplay=False), be, str(tmp_path)).run()
    assert not any(c["role"].startswith("disc_") for c in be.calls)
    assert not (tmp_path / "discussion.json").exists()
    assert not any("Public discussion" in c["user"] for c in be.calls)


# ------------------------------------------------------------- E8 options (2026-11-29)
def _cc_backend(actions):
    be = make_backend(actions)
    orig = be.responder

    def responder(role, system, user):
        if role == "detective:contradiction":
            return json.dumps({"deaths": [{"victim": "Zhao Cishan", "cause_of_death": "stabbed", "time_of_death": "21:30",
                                           "evidence_refs": ["script"]}],
                               "people": [{"name": "Hu Investigate", "relevant_actions_or_claims": "took money",
                                           "means_match_cause_of_death": "no", "opportunity_at_time_of_death": "unclear",
                                           "suspicion_only_from_lying_or_witnessing": "yes", "reason": "theft only"}]})
        return orig(role, system, user)

    be.responder = responder
    return be


def test_contradiction_check_runs_before_finish_and_reaches_prompt(tmp_path):
    case = load_case("LM01", "fixed")
    # early FINISH -> check runs -> FINISH asked again (second FINISH is accepted)
    be = _cc_backend([_ask(), _finish(), _finish()])
    s = Runner(case, RunConfig(run_wellplay=False, contradiction_check=True), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish" and s["questions_used"] == 1
    roles = [c["role"] for c in be.calls]
    i = roles.index("detective:contradiction")
    assert roles[i + 1] == "detective:turn"
    assert "contradiction check" in be.calls[i + 1]["user"] and "means match the actual cause" in be.calls[i + 1]["user"]
    assert (tmp_path / "contradiction.json").exists()
    # the check sees only the detective's own script and dialogue
    assert LIAR_SECRET not in be.calls[i]["user"] and "[Something else you noticed]" not in be.calls[i]["user"]


def test_options_off_leave_prompts_unchanged(tmp_path):
    case = load_case("LM01", "fixed")
    be = make_backend([_ask(), _finish()])
    Runner(case, RunConfig(run_wellplay=False), be, str(tmp_path)).run()
    assert "detective:contradiction" not in [c["role"] for c in be.calls]
    assert all("THIRD player" not in c["user"] for c in be.calls)


def test_third_party_hint_only_in_ask_prompts(tmp_path):
    case = load_case("LM01", "fixed")
    be = make_backend([_ask(), _finish()])
    Runner(case, RunConfig(run_wellplay=False, third_party_hint=True), be, str(tmp_path)).run()
    turn_calls = [c for c in be.calls if c["role"] == "detective:turn"]
    assert "THIRD player" in turn_calls[0]["user"]


def test_noclue_condition_keeps_liar_and_removes_only_clue():
    from detective_eig.data import CLUE_HEADER, SECRET_HEADER
    for v in load_variants():
        fx, nc = load_case(v["id"], "fixed"), load_case(v["id"], "noclue")
        ch, liar = v["clue_holder"], v["liar"]
        assert CLUE_HEADER in fx.characters[ch].acts[0] and CLUE_HEADER not in nc.characters[ch].acts[0]
        assert nc.characters[liar].acts == fx.characters[liar].acts and SECRET_HEADER in nc.characters[liar].acts[0]
        assert nc.truth["liar"] == liar and nc.truth["clue_removed"] and not fx.truth["clue_removed"]
        assert nc.eval_rows == fx.eval_rows


def _probe_backend(actions, reply=None):
    be = make_backend(actions)
    orig = be.responder

    def responder(role, system, user):
        if role == "detective:probe":
            return reply or json.dumps({"by_victim": [{"victim": "Zhao Cishan", "probabilities": [
                {"name": "chief wang", "percent": 30}, {"name": "Hu Investigate", "percent": 50},
                {"name": "Officer Li", "percent": 20}]}]})
        if role == "judge:subq":
            return json.dumps({"turns": [{"turn": 1, "S1_killer_evidence": 0, "S2_exonerate": 0, "S3_probe_lie": 1,
                                          "S4_lie_exposed": 1, "S5_misled": 0, "S6_redundant": 0}]})
        return orig(role, system, user)

    be.responder = responder
    return be


def test_suspect_probe_logged_each_turn_and_never_fed_back(tmp_path):
    case = load_case("LM01", "fixed")
    be = _probe_backend([_ask(), _finish()])
    s = Runner(case, RunConfig(run_wellplay=False, suspect_probe=True), be, str(tmp_path)).run()
    probes = [json.loads(l) for l in (tmp_path / "probes.jsonl").read_text().splitlines()]
    assert [p["after_turns"] for p in probes] == [0, 1]
    d = probes[0]["by_victim"]["Zhao Cishan"]
    assert abs(sum(d.values()) - 1) < 1e-9 and abs(d["Chief Wang"] - 0.3) < 1e-9 and d[case.detective] == 0.0
    later = [c for c in be.calls if c["role"] in ("detective:turn", "detective:update")]
    assert all('"percent"' not in c["user"] for c in later)
    assert s["llm_calls"]["probe"] == 2


def test_suspect_probe_bad_output_does_not_end_run(tmp_path):
    case = load_case("LM01", "fixed")
    be = _probe_backend([_ask(), _finish()], reply="not json at all")
    s = Runner(case, RunConfig(run_wellplay=False, suspect_probe=True), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish"
    assert all("error" in json.loads(l) for l in (tmp_path / "probes.jsonl").read_text().splitlines())


def test_subq_judge_and_aggregate_on_a_run(tmp_path):
    from detective_eig import aggregate, subq_judge
    case = load_case("LM01", "fixed")
    run = tmp_path / "batch" / "runs" / "LM01_fixed_20261129-000000"
    be = _probe_backend([_ask(), _finish()])
    Runner(case, RunConfig(run_wellplay=False, suspect_probe=True), be, str(run)).run()
    res = subq_judge.judge_run(str(run), be)
    assert res["turns"][0]["S4_lie_exposed"] == 1 and not res["missing_turns"]
    judge_call = [c for c in be.calls if c["role"] == "judge:subq"][0]
    assert "Chief Wang" in judge_call["user"]  # judge sees the truth (env only)
    (run / "subq_judge.json").write_text(json.dumps(res))
    m = aggregate.run_metrics(str(run), aggregate._variants())
    assert m["finished"] and m["subq_S4_lie_exposed"] == 1.0 and m["p_true_last"] == pytest.approx(0.3)
    summ = aggregate.summarize([m])
    assert "probe_quadrants" in summ and summ["subq_S3_probe_lie"] == 1.0


def test_forced_finish_after_early_contradiction_check_is_not_budget_exhaustion(tmp_path):
    case = load_case("LM01", "fixed")
    Runner(case, RunConfig(run_wellplay=False, contradiction_check=True),
           _cc_backend([_ask(), _finish(), _finish()]), str(tmp_path)).run()
    fin = json.loads((tmp_path / "finish.json").read_text())
    assert fin["budget_exhausted"] is False and fin["after_turns"] == 1


def test_contradiction_check_rejected_with_outsider_or_discussion(tmp_path):
    with pytest.raises(ValueError, match="not supported"):
        Runner(load_case("LM01", "fixed", outsider=True), RunConfig(contradiction_check=True), make_backend([]),
               str(tmp_path / "a"))
    with pytest.raises(ValueError, match="not supported"):
        Runner(load_case("LM01", "fixed"), RunConfig(contradiction_check=True, discussion_rounds=1), make_backend([]),
               str(tmp_path / "b"))


def test_suspect_probe_in_outsider_mode_uses_briefing(tmp_path):
    case = load_case("LM01", "fixed", outsider=True)
    base = make_backend([_ask(), _finish()]).responder

    def respond(role, system, user):
        if role == "detective:probe":
            return json.dumps({"by_victim": [{"victim": "Zhao Cishan", "probabilities": [
                {"name": n, "percent": 25} for n in case.character_order]}]})
        return base(role, system, user)
    be = ScriptedBackend(respond)
    s = Runner(case, RunConfig(run_wellplay=False, suspect_probe=True), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish"
    probe_prompts = [c["user"] for c in be.calls if c["role"] == "detective:probe"]
    assert len(probe_prompts) == 2 and probe_prompts[0].startswith("Case briefing:")
    assert "including yourself" not in probe_prompts[0] and "case briefing" in probe_prompts[0]
    recs = [json.loads(x) for x in (tmp_path / "probes.jsonl").read_text().splitlines()]
    assert set(recs[0]["by_victim"]["Zhao Cishan"]) == set(case.character_order)


# ------------------------------------------------- EIG selection / Bayes update (2026-11-30)
def _preds(informative):
    ats = _ask()["answer_types"]
    pa = ({"H1": {"A1": 0.8, "A2": 0.1, "A3": 0.1}, "H2": {"A1": 0.1, "A2": 0.8, "A3": 0.1}} if informative
          else {"H1": {"A1": 0.4, "A2": 0.4, "A3": 0.2}, "H2": {"A1": 0.4, "A2": 0.4, "A3": 0.2}})
    return {"answer_types": ats, "predictions": [{"hypothesis_id": h, "answer_probabilities": p} for h, p in pa.items()]}


def _scripted(turn_outputs, match_status="exact", predict=None):
    base = make_backend(turn_outputs).responder
    preds = list(predict or [])

    def respond(role, system, user):
        if role == "detective:predict":
            return json.dumps(preds.pop(0))
        if role == "judge:match" and match_status != "exact":
            return json.dumps({"answer_claim_indices": [0], "status": match_status, "answer_ids": ["A1"],
                               "contradiction_with_prediction": False, "reason": "x"})
        return base(role, system, user)
    return ScriptedBackend(respond)


def test_eig_select_asks_the_candidate_with_highest_eig(tmp_path):
    a = _ask()
    propose = {"action": "ASK", "hypotheses": a["hypotheses"],
               "candidates": [{"target": "Chief Wang", "question": "Where were you?"},
                              {"target": "Officer Li", "question": a["question"]}]}
    be = _scripted([propose, _finish()], predict=[_preds(False), _preds(True)])
    s = Runner(load_case("LM01", "strategic"), RunConfig(eig_select_k=2), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish"
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    sel = rec["eig_selection"]
    assert sel["chosen"] == 1 and rec["ask"]["target"] == "Officer Li"
    assert sel["candidates"][0]["eig_bits"] == pytest.approx(0.0, abs=1e-12)
    assert sel["candidates"][1]["eig_bits"] > 0.1
    assert rec["eig"]["eig_bits"] == pytest.approx(sel["candidates"][1]["eig_bits"])
    assert sum(c["role"] == "detective:predict" for c in be.calls) == 2


def test_eig_select_rejects_wrong_number_of_candidates(tmp_path):
    a = _ask()
    bad = {"action": "ASK", "hypotheses": a["hypotheses"], "candidates": [{"target": "Officer Li", "question": "q"}]}
    be = _scripted([bad, bad])
    s = Runner(load_case("LM01", "strategic"), RunConfig(eig_select_k=2), be, str(tmp_path)).run()
    assert s["end_reason"] == "detective_output_failure" and "exactly 2" in s["end_detail"]


def test_bayes_update_carries_posterior_without_update_call(tmp_path):
    ask2 = {k: v for k, v in _ask().items() if k != "hypotheses"}  # fixed mode: hypotheses not restated
    be = _scripted([_ask(), ask2, _finish()])
    s = Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish" and s["questions_used"] == 2
    r1, r2 = [json.loads(x) for x in (tmp_path / "turns.jsonl").read_text().splitlines()]
    assert r1["detective_update"]["mode"] == "bayes"
    post = {h["id"]: h["probability"] for h in r1["detective_update"]["hypotheses"]}
    assert post == pytest.approx(r1["bayes_reference"]["posterior"])
    assert {h["id"]: h["probability"] for h in r2["ask"]["hypotheses"]} == pytest.approx(post)
    assert not any(c["role"] == "detective:update" for c in be.calls)
    second_turn_prompt = [c["user"] for c in be.calls if c["role"] == "detective:turn"][1]
    assert "computed by Bayes' rule" in second_turn_prompt and '"hypotheses": [' not in second_turn_prompt


def test_bayes_update_falls_back_to_free_update_when_not_exact(tmp_path):
    be = _scripted([_ask(), _finish()], match_status="partial")
    s = Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True), be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert s["end_reason"] == "finish" and rec["detective_update"]["mode"].startswith("free:")
    assert any(c["role"] == "detective:update" for c in be.calls)


def test_eig_select_with_bayes_update(tmp_path):
    a = _ask()
    p1 = {"action": "ASK", "hypotheses": a["hypotheses"],
          "candidates": [{"target": "Officer Li", "question": a["question"]}, {"target": "Chief Wang", "question": "x?"}]}
    p2 = {"action": "ASK", "candidates": [{"target": "Officer Li", "question": "again?"}, {"target": "Chief Wang", "question": "y?"}]}
    be = _scripted([p1, p2, _finish()], predict=[_preds(True), _preds(False), _preds(False), _preds(True)])
    s = Runner(load_case("LM01", "strategic"), RunConfig(eig_select_k=2, bayes_update=True), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish" and s["questions_used"] == 2
    r2 = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[1])
    assert r2["eig_selection"]["chosen"] == 1 and r2["ask"]["target"] == "Chief Wang"
    predict_prompts = [c["user"] for c in be.calls if c["role"] == "detective:predict"]
    assert '"probability": 0.' in predict_prompts[2] and "0.6" not in predict_prompts[2].split("Your hypotheses:")[1][:400]


def _with_update(be, hyps):
    inner = be.responder if hasattr(be, "responder") else None
    assert inner is not None

    def respond(role, system, user):
        if role == "detective:update":
            return json.dumps({"hypotheses": hyps})
        return inner(role, system, user)
    return ScriptedBackend(respond)


def test_bayes_update_renormalizes_free_update_near_one(tmp_path):
    hyps = [{"id": "H1", "explanation": "a", "probability": 0.6},
            {"id": "H2", "explanation": "b", "probability": 0.3}]  # sums to 0.9
    be = _with_update(_scripted([_ask(), _finish()], match_status="partial"), hyps)
    s = Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish"
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["detective_update"]["mode"] == "free:not_applied:partial:renorm(0.9)"


def test_free_update_sum_off_still_fails_without_bayes_update(tmp_path):
    hyps = [{"id": "H1", "explanation": "a", "probability": 0.6},
            {"id": "H2", "explanation": "b", "probability": 0.3}]
    be = _with_update(_scripted([_ask(), _finish()], match_status="partial"), hyps)
    s = Runner(load_case("LM01", "strategic"), RunConfig(), be, str(tmp_path)).run()
    assert s["end_reason"] == "detective_output_failure" and "sum=0.9" in s["end_detail"]


def test_bayes_update_does_not_renormalize_far_from_one(tmp_path):
    hyps = [{"id": "H1", "explanation": "a", "probability": 0.3},
            {"id": "H2", "explanation": "b", "probability": 0.2}]
    be = _with_update(_scripted([_ask(), _finish()], match_status="partial"), hyps)
    s = Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True), be, str(tmp_path)).run()
    assert s["end_reason"] == "detective_output_failure"


# ------------------------------------------------ soft Bayes update / FINISH posterior check
def _roles(be, mapping):
    inner = be.responder

    def respond(role, system, user):
        if role in mapping:
            v = mapping[role]
            v = v(user) if callable(v) else v
            return v if isinstance(v, str) else json.dumps(v)
        return inner(role, system, user)
    return ScriptedBackend(respond)


def _scores(**kw):
    return {"scores": [{"id": k, "score": v, "reason": ""} for k, v in kw.items()]}


def test_soft_bayes_one_hot_scores_equal_exact_bayes(tmp_path):
    be = _roles(_scripted([_ask(), _finish()], match_status="partial"),
                {"judge:soft_match": _scores(A1=1, A2=0, A3=0), "detective:expand": {"new_hypotheses": []}})
    s = Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, soft_bayes=True, likelihood_floor=0.0), be, str(tmp_path)).run()
    assert s["end_reason"] == "finish"
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["detective_update"]["mode"] == "soft_bayes"
    p = {h["id"]: h["probability"] for h in rec["detective_update"]["hypotheses"]}
    assert p["H1"] == pytest.approx(0.48 / 0.52)
    assert not any(c["role"] == "detective:update" for c in be.calls)


def test_soft_bayes_uniform_scores_keep_belief_and_expansion_adds_hypothesis(tmp_path):
    new = {"new_hypotheses": [{"id": "H3", "trigger_quote": "stuffing banknotes", "explanation": "Officer Li stole it and Chief Wang killed Zhao", "probability": 0.2}]}
    be = _roles(_scripted([_ask(), _finish()], match_status="partial"),
                {"judge:soft_match": _scores(A1=0.5, A2=0.5, A3=0.5), "detective:expand": new})
    s = Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, soft_bayes=True), be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert s["end_reason"] == "finish" and rec["detective_update"]["mode"] == "soft_bayes+1new"
    p = {h["id"]: h["probability"] for h in rec["detective_update"]["hypotheses"]}
    assert p["H1"] == pytest.approx(0.6 * 0.8) and p["H2"] == pytest.approx(0.4 * 0.8) and p["H3"] == pytest.approx(0.2)
    finish_prompt = [c["user"] for c in be.calls if c["role"] == "detective:turn"][-1]
    assert "Officer Li stole it" in finish_prompt


def test_soft_bayes_expansion_over_cap_keeps_posterior(tmp_path):
    new = {"new_hypotheses": [{"id": "H3", "trigger_quote": "stuffing banknotes", "explanation": "Chief Wang did it", "probability": 0.5}]}
    be = _roles(_scripted([_ask(), _finish()], match_status="partial"),
                {"judge:soft_match": _scores(A1=1, A2=0, A3=0), "detective:expand": new})
    s = Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, soft_bayes=True), be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert s["end_reason"] == "finish" and rec["detective_update"]["mode"] == "soft_bayes"
    assert "more than the allowed" in rec["soft_bayes"]["expand_error"]


def test_soft_bayes_invalid_scores_fall_back_to_free_update(tmp_path):
    be = _roles(_scripted([_ask(), _finish()], match_status="partial"), {"judge:soft_match": _scores(A1=1)})
    s = Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, soft_bayes=True), be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert s["end_reason"] == "finish" and rec["detective_update"]["mode"].startswith("free:")
    assert rec["soft_bayes"]["status"] == "invalid_scores"


def test_soft_bayes_and_finish_posterior_need_bayes_update(tmp_path):
    with pytest.raises(ValueError):
        Runner(load_case("LM01", "strategic"), RunConfig(soft_bayes=True), _scripted([]), str(tmp_path))
    with pytest.raises(ValueError):
        Runner(load_case("LM01", "strategic"), RunConfig(finish_posterior="check"), _scripted([]), str(tmp_path))


_CULPRITS = {"accounts": [{"id": "H1", "killers": [{"victim": "Zhao Cishan", "suspects": ["Hu Investigate"]}]},
                          {"id": "H2", "killers": [{"victim": "Zhao Cishan", "suspects": ["Chief Wang"]}]}]}


def test_finish_posterior_check_asks_again_on_conflict(tmp_path):
    be = _roles(_scripted([_ask(), _finish(suspects=("Chief Wang",))]),
                {"judge:hyp_culprits": _CULPRITS, "detective:finish_recheck": _finish(suspects=("Hu Investigate",))})
    s = Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, finish_posterior="check"), be,
               str(tmp_path)).run()
    fin = json.loads((tmp_path / "finish.json").read_text())
    pc = fin["posterior_check"]
    assert pc["status"] == "conflict" and pc["changed"] is True
    assert pc["victims"][0]["argmax"] == ["Hu Investigate"]
    assert fin["output"]["murderer"]["by_victim"][0]["suspects"] == ["Hu Investigate"]
    recheck = [c["user"] for c in be.calls if c["role"] == "detective:finish_recheck"][0]
    assert "Hu Investigate: 0.92" in recheck
    assert s["finish_score_posterior_argmax"]["murderer_by_victim"][0]["suspects"] == ["Hu Investigate"]


def test_finish_posterior_force_and_consistent(tmp_path):
    be = _roles(_scripted([_ask(), _finish(suspects=("Chief Wang",))]), {"judge:hyp_culprits": _CULPRITS})
    Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, finish_posterior="force"), be,
           str(tmp_path / "f")).run()
    fin = json.loads((tmp_path / "f" / "finish.json").read_text())
    assert fin["output"]["murderer"]["by_victim"][0]["suspects"] == ["Hu Investigate"]
    assert not any(c["role"] == "detective:finish_recheck" for c in be.calls)
    be = _roles(_scripted([_ask(), _finish(suspects=("Hu Investigate",))]), {"judge:hyp_culprits": _CULPRITS})
    Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, finish_posterior="check"), be,
           str(tmp_path / "c")).run()
    fin = json.loads((tmp_path / "c" / "finish.json").read_text())
    assert fin["posterior_check"]["status"] == "consistent"
    assert not any(c["role"] == "detective:finish_recheck" for c in be.calls)


def test_soft_bayes_expansion_needs_quote_from_answer_and_named_killer(tmp_path):
    bad = {"new_hypotheses": [{"id": "H3", "trigger_quote": "he was at the well", "explanation": "someone else did it",
                               "probability": 0.1}]}
    be = _roles(_scripted([_ask(), _finish()], match_status="partial"),
                {"judge:soft_match": _scores(A1=1, A2=0, A3=0), "detective:expand": bad})
    Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, soft_bayes=True), be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    err = rec["soft_bayes"]["expand_error"]
    assert "word for word" in err and "name the killer" in err and rec["detective_update"]["mode"] == "soft_bayes"


def test_likelihood_floor_keeps_contradicted_hypothesis_alive():
    from detective_eig.eig import soft_bayes
    belief = {"H1": 0.5, "H2": 0.5}
    lik = {"H1": {"A1": 1.0, "A2": 0.0}, "H2": {"A1": 0.0, "A2": 1.0}}
    assert soft_bayes(belief, lik, {"A1": 1, "A2": 0})["posterior"]["H2"] == 0.0
    post = soft_bayes(belief, lik, {"A1": 1, "A2": 0}, floor=0.05)["posterior"]
    assert post["H2"] == pytest.approx(0.05 / 1.05)


# ------------------------------------------------ structured (witness-perspective) hypotheses
def _shyp(hid, killer, p):
    return {"id": hid, "killers": [{"victim": "Zhao Cishan", "suspects": [killer] if killer else []}],
            "timeline": [{"time": t, "person": killer or "nobody", "event": "x"} for t in ("21:00", "21:30", "21:45")],
            "observations": [{"witness": w, "would_have_seen": "y", "would_lie": False} for w in ("Officer Li", "Chief Wang")],
            "explanation": f"{killer} did it", "probability": p}


def _spropose(hyps):
    return {"action": "ASK", "hypotheses": hyps,
            "candidates": [{"target": "Officer Li", "question": "Did you see Hu Investigate around 9:45 pm?"},
                           {"target": "Chief Wang", "question": "Where were you at 9:30?"}]}


def _spreds3(sep):
    ats = _ask()["answer_types"]
    pa = ({"H1": {"A1": 0.8, "A2": 0.1, "A3": 0.1}, "H2": {"A1": 0.1, "A2": 0.8, "A3": 0.1},
           "H3": {"A1": 0.1, "A2": 0.8, "A3": 0.1}} if sep else
          {h: {"A1": 0.4, "A2": 0.4, "A3": 0.2} for h in ("H1", "H2", "H3")})
    return {"answer_types": ats, "predictions": [{"hypothesis_id": h, "answer_probabilities": p} for h, p in pa.items()]}


def test_structured_hyps_require_coverage_and_carry_killers(tmp_path):
    full = [_shyp("H1", "Hu Investigate", 0.5), _shyp("H2", "Wang", 0.3), _shyp("H3", "Officer Li", 0.2)]
    partial = full[:2]
    partial = [dict(h, probability=p) for h, p in zip(partial, (0.6, 0.4))]
    be = _scripted([_spropose(partial), _spropose(full), _finish(suspects=("Chief Wang",))],
                   predict=[_spreds3(True), _spreds3(False)])
    be = _roles(be, {"judge:hyp_culprits": lambda u: (_ for _ in ()).throw(AssertionError("judge must not be called")),
                     "detective:finish_recheck": _finish(suspects=("Hu Investigate",))})
    cfg = RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True, finish_posterior="check")
    s = Runner(load_case("LM01", "strategic"), cfg, be, str(tmp_path)).run()
    assert s["llm_calls"]["detective_rewrite"] >= 1
    turn_calls = [c for c in be.calls if c["role"] == "detective:turn"]
    assert "every suspect must be named" in turn_calls[1]["user"]
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    hyps = rec["detective_update"]["hypotheses"]
    assert {h["id"]: h["killers"][0]["suspects"] for h in hyps}["H2"] == ["Chief Wang"]  # canonicalised
    assert all("timeline" in h and "observations" in h for h in hyps)
    pc = json.loads((tmp_path / "finish.json").read_text())["posterior_check"]
    assert pc["judge"]["source"] == "structured" and pc["victims"][0]["argmax"] == ["Hu Investigate"]
    pred = [c["user"] for c in be.calls if c["role"] == "detective:predict"][0]
    assert "would SAY" in pred
    assert "Motive is not evidence" in turn_calls[0]["user"] and "specific time" in turn_calls[0]["user"]


def test_structured_hyps_need_bayes_and_eig_select(tmp_path):
    with pytest.raises(ValueError):
        Runner(load_case("LM01", "strategic"), RunConfig(structured_hyps=True, bayes_update=True), _scripted([]),
               str(tmp_path))


def test_scene_facts_only_for_outsider_and_required():
    with pytest.raises(ValueError):
        load_case("LM01", "strategic", scene_facts=True)


def test_initial_proposal_renormalized_and_short_names_canonicalized(tmp_path):
    hyps = [_shyp("H1", "Hu Investigate", 0.5), _shyp("H2", "Wang", 0.2), _shyp("H3", "Officer Li", 0.2)]  # sum 0.9
    prop = _spropose(hyps)
    prop["candidates"][1]["target"] = "Wang"  # short form of "Chief Wang"
    be = _scripted([prop, _finish(suspects=("Hu Investigate",))], predict=[_spreds3(True), _spreds3(False)])
    be = _roles(be, {"detective:finish_recheck": _finish(suspects=("Hu Investigate",))})
    cfg = RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True, finish_posterior="check")
    s = Runner(load_case("LM01", "strategic"), cfg, be, str(tmp_path)).run()
    assert s["llm_calls"]["detective_rewrite"] == 0
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["propose_raw_sum"] == pytest.approx(0.9)
    assert ["Wang", "Chief Wang"] in rec["ask_attempts"][0]["name_fixes"]
    assert rec["ask_attempts"][0]["errors"] == []


def test_liar_mix_uses_innocent_story_for_target_killer_hypotheses(tmp_path):
    r = Runner(load_case("LM01", "strategic"),
               RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True, liar_mix=0.8), _scripted([]), str(tmp_path))
    hyps = [_shyp("H1", "Officer Li", 0.5), _shyp("H2", "Chief Wang", 0.25), _shyp("H3", "Hu Investigate", 0.25)]
    comp = {"belief": {"H1": 0.5, "H2": 0.25, "H3": 0.25},
            "likelihood": {"H1": {"A1": 0.1, "A2": 0.9}, "H2": {"A1": 0.8, "A2": 0.2}, "H3": {"A1": 0.6, "A2": 0.4}}}
    r._apply_liar_mix(comp, hyps, "Officer Li")
    # cover = mean of H2, H3 (equal belief) = A1 0.7, A2 0.3; H1 = 0.8*cover + 0.2*own
    assert comp["likelihood"]["H1"]["A1"] == pytest.approx(0.8 * 0.7 + 0.2 * 0.1)
    assert comp["likelihood"]["H1"]["A2"] == pytest.approx(0.8 * 0.3 + 0.2 * 0.9)
    assert comp["likelihood"]["H2"] == {"A1": 0.8, "A2": 0.2}
    assert comp["liar_mix"]["killer_ids"] == ["H1"] and comp["liar_mix"]["raw"]["H1"]["A1"] == 0.1
    with pytest.raises(ValueError):
        Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, eig_select_k=2, liar_mix=0.5),
               _scripted([]), str(tmp_path))


def test_obs_all_players_requires_every_player(tmp_path):
    r = Runner(load_case("LM01", "strategic"),
               RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True, obs_all_players=True),
               _scripted([]), str(tmp_path))
    h = _shyp("H1", "Officer Li", 1.0)
    errs = r._validate_structured([h], coverage=False)
    assert any("every player" in e for e in errs)
    h["observations"] = [{"witness": n, "would_have_seen": "x", "would_lie": False} for n in r.npc_names]
    assert r._validate_structured([h], coverage=False) == []


def test_match_name_tolerates_single_typo():
    names = ["Bai Xiaomei", "Hu Gui", "He Xiaodi", "Jiang Zhong", "Yang Canghai"]
    assert Runner._match_name("He Xiaidi", names) == "He Xiaodi"
    assert Runner._match_name("Li Meimei", names) is None


def test_sim_likelihood_counts_simulated_replies_and_hides_real_script(tmp_path):
    hyps = [_shyp("H1", "Hu Investigate", 0.5), _shyp("H2", "Chief Wang", 0.3), _shyp("H3", "Officer Li", 0.2)]
    case = load_case("LM01", "strategic")
    seen = []

    def simulate(user):
        seen.append(user)
        return "I was in my office." if '"Hu Investigate"' in user.split("What actually happened")[1][:200] else "I saw him."

    def classify(user):
        n = user.count("\n[")
        return {"labels": [{"i": i, "id": "A1" if "office" in line else "A2"}
                           for i, line in enumerate(l for l in user.splitlines() if l.startswith("["))]}

    be = _scripted([_spropose(hyps), _finish(suspects=("Hu Investigate",))], predict=[_spreds3(True), _spreds3(True)])
    be = _roles(be, {"detective:simulate": simulate, "judge:sim_classify": classify,
                     "detective:finish_recheck": _finish(suspects=("Hu Investigate",))})
    cfg = RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True, sim_likelihood_n=4, finish_posterior="check")
    s = Runner(case, cfg, be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    sl = rec["sim_likelihood"]
    a = 1.0
    k = len(sl["likelihood_used"]["H1"])
    assert sl["likelihood_used"]["H1"]["A1"] == pytest.approx((4 + a) / (4 + a * k))
    assert sl["likelihood_used"]["H2"]["A2"] == pytest.approx((4 + a) / (4 + a * k))
    assert sl["likelihood_stated"]["H1"]["A1"] == pytest.approx(0.8)
    assert s["llm_calls"]["simulate"] == 6  # 3 hypotheses x 2 candidates
    for name, ch in case.characters.items():
        if name == case.detective:  # in this non-outsider case the briefing is the detective's own script
            continue
        secret = ch.script_upto(1)[:200]
        if secret.strip():
            assert all(secret not in u for u in seen), name


def test_sim_prompt_tells_target_its_role_from_the_hypothesis():
    from detective_eig import prompts as P
    h = {"killers": [{"victim": "V", "suspects": ["A"]}], "timeline": [], "explanation": "x",
         "observations": [{"witness": "B", "would_have_seen": "took money", "would_lie": True}]}
    assert "YOU are the murderer of V" in P.sim_answer_prompt(briefing="b", hypothesis=h, target="A", history=[], question="q")
    pb = P.sim_answer_prompt(briefing="b", hypothesis=h, target="B", history=[], question="q")
    assert "not a murderer" in pb and "took money" in pb.split("You are B.")[1]


def test_casefile_update_scores_facts_and_absorbs_added_events(tmp_path):
    hyps = [_shyp("H1", "Hu Investigate", 0.5), _shyp("H2", "Chief Wang", 0.3), _shyp("H3", "Officer Li", 0.2)]

    def score(user):
        acc = user.split("One possible account")[1][:400]
        if '"Hu Investigate"' in acc:
            return {"account_says": "x", "category": "expected", "added_event": None}
        if '"Chief Wang"' in acc:
            return {"account_says": "x", "category": "extra_likely",
                    "added_event": {"time": "9pm", "person": "Officer Li", "event": "walked by"}}
        return {"account_says": "x", "category": "lie", "added_event": None}

    be = _scripted([_spropose(hyps), _finish(suspects=("Hu Investigate",))], predict=[_spreds3(True), _spreds3(True)])
    be = _roles(be, {"detective:fact_score": score, "detective:finish_recheck": _finish(suspects=("Hu Investigate",))})
    cfg = RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True, casefile_update=True, finish_posterior="check",
                    casefile_judge="per_fact")
    Runner(load_case("LM01", "strategic"), cfg, be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["detective_update"]["mode"] == "casefile"
    cf = rec["casefile_update"]
    assert cf["facts"]
    post = {h["id"]: h["probability"] for h in rec["detective_update"]["hypotheses"]}
    # target is Officer Li (H3 killer) -> H3's lie has a reason (0.8); H1 expected 1.0; H2 extra_likely 0.5
    target = rec["ask"]["target"]
    l3 = 0.8 if target == "Officer Li" else 0.05
    z = 0.5 * 1.0 + 0.3 * 0.5 + 0.2 * l3
    assert post["H1"] == pytest.approx(0.5 / z) and post["H3"] == pytest.approx(0.2 * l3 / z)
    h2 = next(h for h in rec["detective_update"]["hypotheses"] if h["id"] == "H2")
    assert h2["timeline"][-1]["event"] == "walked by" and h2["killers"][0]["suspects"] == ["Chief Wang"]


def test_coverage_fill_adds_missing_suspect_after_last_rewrite(tmp_path):
    partial = [_shyp("H1", "Hu Investigate", 0.6), _shyp("H2", "Wang", 0.4)]
    fill = {"new_hypotheses": [{k: v for k, v in _shyp("H9", "Officer Li", 0.0).items() if k != "probability"}]}
    def preds():
        ats = _ask()["answer_types"]
        pa = {"H1": {"A1": 0.8, "A2": 0.1, "A3": 0.1}, "H2": {"A1": 0.1, "A2": 0.8, "A3": 0.1},
              "H9": {"A1": 0.1, "A2": 0.1, "A3": 0.8}}
        return {"answer_types": ats, "predictions": [{"hypothesis_id": h, "answer_probabilities": p} for h, p in pa.items()]}
    be = _scripted([_spropose(partial), _finish(suspects=("Hu Investigate",))], predict=[preds(), preds()])
    be = _roles(be, {"detective:coverage_fill": fill, "detective:finish_recheck": _finish(suspects=("Hu Investigate",))})
    cfg = RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True, max_rewrites=0, finish_posterior="check")
    s = Runner(load_case("LM01", "strategic"), cfg, be, str(tmp_path)).run()
    assert s["end_reason"] != "detective_output_failure"
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    assert rec["coverage_fill"]["missing"] == ["Officer Li"] and rec["coverage_fill"]["added"] == ["H9"]
    hyps = {h["id"]: h["probability"] for h in rec["ask"]["hypotheses"]}
    assert hyps["H9"] == pytest.approx(0.05) and sum(hyps.values()) == pytest.approx(1.0)


def test_v1_switches_restore_earlier_prompts():
    from detective_eig import prompts as P
    h = _shyp("H1", "A", 1.0)
    assert "already dead cannot" not in P.fact_score_prompt(briefing="b", hypothesis=h, casefile=[], new_facts=["f"],
                                                             death_rule=False)
    assert "already dead cannot" in P.fact_score_prompt(briefing="b", hypothesis=h, casefile=[], new_facts=["f"])
    kw = dict(script="s", goal="g", turns=[], current_hypotheses=None, budget_left=3, budget_total=4, must_finish=False,
              propose_k=3, structured=["A", "B"])
    assert "exactly what state" in P.detective_turn_prompt(**kw)
    assert "exactly what state" not in P.detective_turn_prompt(**kw, question_hint="v1")


def test_casefile_batch_v1_judges_whole_answer_per_hypothesis(tmp_path):
    hyps = [_shyp("H1", "Hu Investigate", 0.5), _shyp("H2", "Chief Wang", 0.3), _shyp("H3", "Officer Li", 0.2)]

    def score(user):
        assert "New statements:" in user and "already dead cannot" not in user
        n = len([l for l in user.split("New statements:")[1].splitlines() if l.startswith("[")])
        cat = "expected" if '"Hu Investigate"' in user.split("One possible account")[1][:400] else "extra_likely"
        return {"facts": [{"i": i, "category": cat, "added_event": None} for i in range(n)]}

    be = _scripted([_spropose(hyps), _finish(suspects=("Hu Investigate",))], predict=[_spreds3(True), _spreds3(True)])
    be = _roles(be, {"detective:fact_score": score, "detective:finish_recheck": _finish(suspects=("Hu Investigate",))})
    cfg = RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True, casefile_update=True,
                    casefile_judge="batch_v1", question_hint="v1", finish_posterior="force")
    Runner(load_case("LM01", "strategic"), cfg, be, str(tmp_path)).run()
    rec = json.loads((tmp_path / "turns.jsonl").read_text().splitlines()[0])
    post = {h["id"]: h["probability"] for h in rec["detective_update"]["hypotheses"]}
    z = 0.5 + 0.3 * 0.5 + 0.2 * 0.5
    assert post["H1"] == pytest.approx(0.5 / z)
    assert sum(c["role"] == "detective:fact_score" for c in be.calls) == 3


def test_hyp_tests_required_and_switched_off_again(tmp_path):
    from detective_eig import prompts as P
    r = Runner(load_case("LM01", "strategic"),
               RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True, hyp_tests=True), _scripted([]), str(tmp_path))
    assert "tests" in P._SHYP["required"] and '"tests"' in P.shyp_line()
    h = _shyp("H1", "Officer Li", 1.0)
    assert any(".tests:" in e for e in r._validate_structured([h], coverage=False))
    h["tests"] = [{"witness": "Chief Wang", "time": "9pm", "would_say": "saw Li at the well"},
                  {"witness": "Officer Li", "time": "9pm", "would_say": "x"},  # the killer: does not count
                  {"witness": "Hu", "time": "9:30", "would_say": "heard a shot"}]
    assert r._validate_structured([h], coverage=False) == []
    assert h["tests"][2]["witness"] == "Hu Investigate"
    Runner(load_case("LM01", "strategic"), RunConfig(bayes_update=True, eig_select_k=2, structured_hyps=True),
           _scripted([]), str(tmp_path))
    assert "tests" not in P._SHYP["required"] and not P.HYP_TESTS
