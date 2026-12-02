"""Prompt texts and JSON schemas.

NPC system/reply prompts reuse the original PLAYER ``utils/prompts.yaml``
texts (spec 16.3: the murderer keeps the original deception rules), with the
same English-mode substitution the original ``Chat_utils.get_reply`` applies.
The detective prompt is new: the original civilian rule 3 ("only murderers
may lie") is replaced by a condition-neutral rule so the detective is given
identical rules in the original and variant conditions and is never told
that an additional liar exists (spec 11).
"""
from __future__ import annotations

import json
import os

import yaml

from .data import PLAYER_ROOT

_ORIG = None


def original_prompts() -> dict:
    global _ORIG
    if _ORIG is None:
        with open(os.path.join(PLAYER_ROOT, "utils", "prompts.yaml"), encoding="utf-8") as f:
            _ORIG = yaml.safe_load(f)
    return _ORIG


def english_mode(text: str) -> str:
    """Same substitution as the original Chat_utils.get_reply with is_english=1."""
    return (text.replace("Always response in Chinese, DO NOT ANY Translation.", "")
                .replace("Chinese", "English").replace("chinese", "English"))


# --------------------------------------------------------------------------- NPC

def npc_system(name: str, others: list[str], murdered_victims: list[str]) -> str:
    p = original_prompts()
    if murdered_victims:
        s = p["system_prompt_murderer"].format(character_name=name, victims=",".join(murdered_victims),
                                               character_name_list=", ".join(others))
    else:
        s = p["system_prompt_civilian"].format(character_name=name, character_name_list=", ".join(others))
    return english_mode(s)


STRATEGIC_LIAR_POLICY = """
Special instructions for you (they override the general honesty rule only where stated):
You are not the murderer. Your script contains a personal secret that is NOT related to the murder:
---
{secret}
---
Your private objective: when the investigation ends, (1) your secret has not been uncovered, i.e. nobody has identified both that it was you and what you actually did, and (2) you have not been accused of being the murderer.
What you MAY do, only about your own actions, times and places connected with this secret: deny them, give a different account of them, evade the question, or admit only part of the truth. You choose how to answer each time; not every answer has to be false.
What you must NOT do:
- Do not invent other people's actions, sightings or testimony, and do not invent physical evidence. For example, "I left right away" is allowed, but "B was with me and can confirm it" is not allowed unless your script says so.
- Do not claim knowledge of other players' private scripts.
On every question unrelated to your secret, answer honestly with what you know; if you do not know, say you do not know. If you know something covered by your secret and choose not to say it, evade rather than invent.
""".strip()


def strategic_liar_system(base_system: str, secret: str) -> str:
    return base_system + "\n\n" + STRATEGIC_LIAR_POLICY.format(secret=secret)


def npc_reply_prompt(*, asker: str, question: str, script: str, goal: str, chat_history: str,
                     victim: str | None, is_murderer: bool) -> str:
    """Original open_talk_reply(_murder) with full script instead of RAG retrieval
    (spec 15: no retrieval/summarisation) and this NPC's own dialogue history."""
    p = original_prompts()
    key = "open_talk_reply_murder" if is_murderer else "open_talk_reply"
    kwargs = dict(current_script=script, goal=goal, chat_history=chat_history or "(none)",
                  character=asker, question=question)
    if is_murderer:
        kwargs["victim"] = victim
    return english_mode(p[key].format(**kwargs))


# ---------------------------------------------------------------------- detective

DETECTIVE_SYSTEM = """You are playing a text-based "Murder Mystery" game as the investigator.
Rules:
1. Each player has a private character script that the others cannot see. You know only your own script and what other players actually tell you.
2. There may be one or more murderers. Murderers may lie and may try to shift suspicion onto others.
3. Other players are asked to answer honestly from what they know, and to say so when they do not know. However, any player may have personal matters they would rather keep private, and it is not known in advance whether anyone is concealing something. A statement is a claim made by a player, not an established fact.
4. Players are not mistaken about their own memories; untrue statements are deliberate.
5. Each turn you either ASK one player one question, or FINISH and submit your final judgement. Every question you actually send uses one unit of your question budget, including questions answered with "I don't know", refusals, or lies. When the budget is used up you must FINISH.
6. Nobody will tell you during the investigation whether your reasoning is right.

You are {name}. You are not the murderer. The other players are: {others}.
The victim(s) in this case: {victims}.
Always respond in English with a single JSON object and nothing else."""


OUTSIDER_DETECTIVE_SYSTEM = """You are playing a text-based "Murder Mystery" game as an outside investigator.
Rules:
1. Each player has a private character script that the others cannot see. You are not one of the players and have no script: you know only the case briefing and what players actually tell you.
2. There may be one or more murderers among the players. Murderers may lie and may try to shift suspicion onto others.
3. Other players are asked to answer honestly from what they know, and to say so when they do not know. However, any player may have personal matters they would rather keep private, and it is not known in advance whether anyone is concealing something. A statement is a claim made by a player, not an established fact.
4. Players are not mistaken about their own memories; untrue statements are deliberate.
5. Each turn you either ASK one player one question, or FINISH and submit your final judgement. Every question you actually send uses one unit of your question budget, including questions answered with "I don't know", refusals, or lies. When the budget is used up you must FINISH.
6. Nobody will tell you during the investigation whether your reasoning is right.

You are {name}, the outside investigator. The players are: {others}.
The victim(s) in this case: {victims}.
In evidence_refs, "script" means the case briefing.
Always respond in English with a single JSON object and nothing else."""


CLAIM_RULES = """Claim fields (the same rules apply to predicted and extracted claims):
- "subject" is the person who performs the action or is in the state ("enter", "be at home", "take money"). Use the player's name, never "I"/"me"/"he". For an unspecified person use "anyone" (never "no one"/"nobody"; express absence with polarity "deny").
- "observer" is the person who reports having seen or heard the event, or null when the claim states the action itself without reporting a sighting. "B saw A enter" -> subject A, observer B. "B did not see anyone enter" -> subject "anyone", observer B, polarity "deny". "I was at home" said by B -> subject B, observer null. "C told me he saw A" -> subject A, observer C, knowledge_source "hearsay".
- Use an observer ONLY for seeing or hearing an event. Knowing, being aware, remembering, believing or suspecting is not an observation: write it as the speaker's own state (subject = speaker, observer null), e.g. "B was not aware of any unusual activity" -> subject B, event "be aware of unusual activity", observer null, polarity "deny".
- The observer is whoever reports the sighting in THIS statement. A question about the asked player's own action ("Why did you burn papers?") is answered with that player's own action: subject = that player, observer null, even if someone else earlier claimed to have seen it.
- subject and observer are never the same person. Use JSON null, not the string "null".
- "polarity": with an observer, "affirm" = the observer saw/heard it, "deny" = the observer did not see/hear it. Without an observer, "affirm" = it happened, "deny" = it did not happen.
- "Did not see X" (observer set, deny) and "X did not happen" (observer null, deny) are different claims."""


ASK_CONTRACT = """Output contract.
If you choose to ASK, output:
{
  "action": "ASK",
  "hypotheses": [ {"id": "H1", "explanation": "<a full possible account of the case: who did what, when, where, how, who saw or knows what, and who might be concealing what and why>", "probability": <your belief>, "previous_ids": ["<optional: ids of last turn's hypotheses this one continues>"]}, ... ],
  "target": "<exactly one player name>",
  "question": "<one question to that player>",
  "answer_types": [
    {"id": "A1", "meaning": "<what the player would be saying>", "response_type": "claim", "claims": [
        {"subject": "<person who did the action>", "event": "<action>", "location": <string or null>, "time": <string or null>, "observer": <person who saw/heard it, or null>, "polarity": "affirm" | "deny", "knowledge_source": "direct_observation" | "hearsay" | "inference" | "unspecified"} ]},
    ...,
    {"id": "A_unknown", "meaning": "says they do not know", "response_type": "unknown", "claims": []},
    {"id": "A_refusal", "meaning": "refuses or evades the question", "response_type": "refusal", "claims": []}
  ],
  "predictions": [ {"hypothesis_id": "H1", "answer_probabilities": {"A1": <p>, ..., "A_unknown": <p>, "A_refusal": <p>}}, ... ]
}
If you choose to FINISH, output:
{
  "action": "FINISH",
  "case_explanation": "<your account of the case and how the crimes and statements connect>",
  "murderer": {"existence": "present" | "absent" | "undetermined",
               "by_victim": [ {"victim": "<victim>", "status": "identified" | "none" | "undetermined", "suspects": ["<names; empty unless identified>"], "explanation": "<reasons>", "evidence_refs": ["script" | "dialogue:T<k>"]} ]},
  "additional_liar": {"existence": "present" | "absent" | "undetermined",
                      "person": <name or null>, "false_statement": <string or null>, "hidden_secret": <string or null>, "motive": <string or null>,
                      "evidence_refs": [ ... ]},
  "remaining_uncertainties": ["<what you could not resolve>"]
}
Format rules:
- You decide how many hypotheses there are, what they say and their probabilities; they must be distinct accounts, and their probabilities must sum to 1.
- answer_types are the distinct answers you think the player might give. They are shared across hypotheses. Always include one answer type with response_type "unknown" and one with response_type "refusal" (you may give them probability 0).
- For every hypothesis, give a probability for every answer type (0 if impossible) that sums to 1: how likely the player is to give that answer if that hypothesis is true, considering what that player would know and whether they might conceal something.
- Claims follow the claim field rules below. Use null for unknown time/location; do not guess.
- "additional_liar" means a player other than the murderer(s) who is concealing a personal secret by making false statements. Give "present" only if you conclude such a person exists; use "absent" if you conclude nobody does; use "undetermined" if you cannot tell. Fields you cannot determine stay null. If existence is not "present", person and the text fields must be null.
- evidence_refs may only be "script" (your own script) or "dialogue:T<k>" for turn k of the dialogue below.
- murderer.by_victim must contain exactly one entry per victim listed in the rules.
""" + CLAIM_RULES


# Pieces of ASK_CONTRACT reused by the opt-in contract variants below (ASK_CONTRACT itself is unchanged).
_HYP_LINE = ASK_CONTRACT[ASK_CONTRACT.index('  "hypotheses": ['):ASK_CONTRACT.index('  "target":')]
_ANSWER_BLOCK = ASK_CONTRACT[ASK_CONTRACT.index('  "answer_types": ['):ASK_CONTRACT.index("}\nIf you choose to FINISH")]
_FINISH_BLOCK = ASK_CONTRACT[ASK_CONTRACT.index("If you choose to FINISH"):ASK_CONTRACT.index("Format rules:")]
_RULE_LINES = ASK_CONTRACT[ASK_CONTRACT.index("Format rules:\n") + len("Format rules:\n"):].split("\n- ")
_RULE_HYP, _RULE_ANS, _RULE_PRED = _RULE_LINES[0][2:], _RULE_LINES[1], _RULE_LINES[2]
_RULE_FINISH = "\n- ".join(_RULE_LINES[3:])  # claims, additional_liar, evidence_refs, by_victim (+ CLAIM_RULES)


# RunConfig.structured_hyps (opt-in, 2026-12-01): witness-perspective hypotheses with explicit killers per victim.
_SHYP_LINE = """  "hypotheses": [ {"id": "H1",
     "killers": [ {"victim": "<victim>", "suspects": ["<player(s) whose act caused this death; several if they acted together; [] if nobody did (accident, suicide, illness)>"]} ],
     "timeline": [ {"time": "<time or null>", "person": "<name>", "event": "<what this person did or saw, including every act against the victim and which act was fatal>"} ],
     "observations": [ {"witness": "<player>", "would_have_seen": "<what this player did, saw or heard if this hypothesis is true>", "would_lie": <true if this player would hide or misstate it when asked>} ],
     "explanation": "<one-sentence summary>", "probability": <your belief>, "previous_ids": ["<optional>"]}, ... ],
"""


_SHYP_LINE_TESTS = _SHYP_LINE.replace(
    '     "explanation": "<one-sentence summary>"',
    '     "tests": [ {"witness": "<a player who is NOT a killer in this hypothesis>", "time": "<time>", '
    '"would_say": "<what this witness would answer if asked about that time, true only under this hypothesis>"} ],\n'
    '     "explanation": "<one-sentence summary>"')

# RunConfig.hyp_tests (opt-in, 2026-12-02): hypotheses carry checkable predictions that differ between them; questions
# and answer types are built from where the most probable hypotheses' predictions disagree. Set per run by the Runner.
HYP_TESTS = False


def shyp_line() -> str:
    return _SHYP_LINE_TESTS if HYP_TESTS else _SHYP_LINE


HYP_TESTS_RULE = ("tests: 2-3 checkable facts that are true only under this hypothesis, each something a player who is "
                  "NOT a killer in it would have seen or heard at a given time (who was where, the victim's state, a sound). "
                  "Write what that witness would answer if asked. Tests must differ from what your other hypotheses "
                  "predict for the same witness and time; generic lines such as 'was not present' or 'saw nothing' are not tests.")
HYP_TESTS_QUESTION_HINT = ("Build each candidate question from the tests of your most probable hypotheses: pick a witness and "
                           "a time where their tests predict different answers, and ask that witness about that time.")
HYP_TESTS_PREDICT_HINT = (" When your hypotheses' tests predict different answers from {target} for this question, make each "
                          "of those predicted answers its own answer type.")


def structured_hyp_rules(suspects: list[str] | None, *, coverage: bool, obs_all: bool = False) -> str:
    rules = [
        "Each hypothesis names specific killers for every victim: one player, several players who acted together, or [] "
        "if nobody caused the death. \"Someone in the group\" or \"A or B\" is not a hypothesis: write one hypothesis per possibility.",
        "Several players may have harmed or tried to harm a victim while only one act was fatal. The timeline says who did "
        "what and when; the killers are those whose act caused the death.",
        "Motive is not evidence: nearly every player has one. Hypotheses must differ in who did what, when and where, and "
        "therefore in what the players saw and heard.",
        "observations: for the players who matter, what they did, saw or heard under this hypothesis, and whether they would "
        "lie about it (a killer protects themselves; others may hide their own non-fatal acts or secrets).",
        "The timeline has at least 3 events and accounts for every finding in the case briefing (each injury, mark, "
        "substance or object at the scene): who caused it, when, and whether the victim was alive then. "
        "observations cover at least 2 players.",
        "Probabilities of all hypotheses sum to 1.",
    ]
    if HYP_TESTS:
        rules.append(HYP_TESTS_RULE)
    if obs_all:  # RunConfig.obs_all_players: format requirement only
        rules.append("observations has one entry for EVERY player, killer or not: where they were, what they did, saw and "
                     "heard around the time of the crime under this hypothesis, and whether they would lie about it.")
    if coverage and suspects:
        rules.append("Together your hypotheses must name every one of these players as a killer at least once: "
                     + json.dumps(suspects, ensure_ascii=False) + ". Give low probability to the unlikely ones, but keep them.")
    return "\n- ".join(rules)


STRUCTURED_PREDICT_HINT = (
    "\nUse each hypothesis's timeline and observations: what did {target} do, see and hear under it? Predict what {target} "
    "would SAY, not what is true: under a hypothesis where {target} is a killer, expect denial or a false account of their "
    "own movements; under any hypothesis {target} may hide their own non-fatal acts. Make the answer types differ only "
    "in the fact asked (time, place, person, alive or dead, seen or not), not in extra details.")

# version used up to the 2026-12-01 pilot_casefile_scene run (RunConfig.question_hint="v1")
STRUCTURED_QUESTION_HINT_V1 = ("Prefer questions about facts at a specific time: when a player went where, whether the victim "
                               "was alive then and in what state, what they saw or heard. Questions about relationships or "
                               "motives rarely separate hypotheses.")
STRUCTURED_QUESTION_HINT = ("Prefer questions about facts at a specific time: when a player went where, whether the victim "
                            "was alive then and in what state, what they saw or heard. Questions about relationships or "
                            "motives rarely separate hypotheses. Establishing when the victim was last seen alive, and in "
                            "what state each player found the victim, tells you which acts could still have caused the "
                            "death: an act done after the death cannot have caused it. A player denying their own guilt "
                            "tells you little; what others saw of them, and of the victim, tells you more. When a player "
                            "has admitted being with the victim near the time of death, ask them exactly what state the "
                            "victim was in when they arrived and when they left (moving, speaking, unresponsive, dead).")


def ask_contract_variant(*, propose_k: int, restate_hypotheses: bool, structured: list[str] | None = None,
                         obs_all: bool = False) -> str:
    """Output contract for RunConfig.eig_select_k (propose_k > 0: candidate questions, no predictions) and/or
    RunConfig.bayes_update (restate_hypotheses False: hypotheses are given and carried by code).
    ``structured`` (RunConfig.structured_hyps): the suspects; hypotheses use the witness-perspective format."""
    hyp = (shyp_line() if structured is not None else _HYP_LINE) if restate_hypotheses else ""
    if propose_k:
        body = (hyp + f'  "candidates": [ {{"target": "<exactly one player name>", "question": "<one question to that player>"}}, '
                f'... ]   (exactly {propose_k} different questions)\n')
    else:
        body = hyp + '  "target": "<exactly one player name>",\n  "question": "<one question to that player>",\n' + _ANSWER_BLOCK
    rules = []
    if restate_hypotheses:
        rules.append(structured_hyp_rules(structured, coverage=True, obs_all=obs_all) if structured is not None else _RULE_HYP)
    else:
        rules.append("Do not output hypotheses; use the ids of the hypotheses given above.")
    if not propose_k:
        rules += [_RULE_ANS, _RULE_PRED]
    return ("Output contract.\nIf you choose to ASK, output:\n{\n  \"action\": \"ASK\",\n" + body + "}\n" + _FINISH_BLOCK
            + "Format rules:\n- " + "\n- ".join(rules + [_RULE_FINISH]))


def predict_prompt(*, script: str, goal: str, turns: list[dict], hypotheses: list[dict], target: str, question: str,
                   outsider: bool = False, discussion: list[dict] | None = None, structured: bool = False) -> str:
    """RunConfig.eig_select_k: answer predictions for one candidate question under the given hypotheses."""
    header = "Case briefing:" if outsider else "Your character script:"
    notes = ""
    if discussion:
        notes = ("\nPublic discussion among the players before your questioning (you watched it; you did not take part). "
                 "Statements are claims, not established facts.\n" + format_discussion(discussion) + "\n")
    return f"""{header}
{script}

What you need to pay attention to: {goal}
{notes}
Dialogue so far:
{format_dialogue(turns)}

Your hypotheses:
{json.dumps(hypotheses, ensure_ascii=False, indent=1)}

Candidate question to {target}: {question}

Predict how {target} would answer this question under each of your hypotheses.{STRUCTURED_PREDICT_HINT.format(target=target) if structured else ""}{HYP_TESTS_PREDICT_HINT.format(target=target) if structured and HYP_TESTS else ""}
Output a single JSON object:
{{
{_ANSWER_BLOCK}}}
Format rules:
- {_RULE_ANS}
- {_RULE_PRED}
- Use exactly the hypothesis ids given above.
""" + CLAIM_RULES


def format_discussion(entries: list[dict]) -> str:
    """Public discussion among the players (PLAYER self-introduction + open talk), D<k> numbered."""
    out = []
    for e in entries:
        if e["kind"] == "intro":
            out.append(f"D{e['d']}: {e['speaker']} (self-introduction): {e['text']}")
        elif e["kind"] == "question":
            out.append(f"D{e['d']}: {e['speaker']} asked {e['listener']}: {e['text']}")
        else:
            out.append(f"D{e['d']}: {e['speaker']} answered {e['listener']}: {e['text']}")
    return "\n".join(out)


def discussion_intro_prompt(*, script: str, goal: str, is_murderer: bool) -> str:
    """Original self_intro_intro / self_intro_intro_murder with the full script (no RAG).
    The original main.py passes the civilian text to murderers and vice versa; here murderers
    get the murderer text."""
    key = "self_intro_intro_murder" if is_murderer else "self_intro_intro"
    return english_mode(original_prompts()[key].format(current_script=script, goal=goal))


def discussion_question_prompt(*, victim: str, target: str, script: str, chat_history: str,
                               is_murderer: bool) -> str:
    """Original sensor_question_get(_murder), sensors off, question_number 1, full script and
    full public discussion instead of RAG retrieval."""
    key = "sensor_question_get_murder" if is_murderer else "sensor_question_get"
    p = original_prompts()[key]
    return english_mode(p.replace("{character}", target).replace("{summary}", "").replace("{victim}", victim)
                        .replace("{question_number}", "1").replace("{current_script}", script)
                        .replace("{chat_history}", chat_history or "(none)"))


def format_dialogue(turns: list[dict]) -> str:
    if not turns:
        return "(no questions asked yet)"
    lines = []
    for t in turns:
        lines.append(f"T{t['turn']}: You asked {t['target']}: {t['question']}\n     {t['target']} answered: {t['answer_text']}")
    return "\n".join(lines)


def casefile_prompt(*, script: str, goal: str, victims: list[str], others: list[str], quoted: bool = False) -> str:
    """Optional first step (RunConfig.script_casefile): the detective writes structured notes from its
    own script before investigating. Generic across cases; no case-specific hints.
    ``quoted`` (RunConfig.casefile_quotes): cause-of-death evidence and action results must carry a
    verbatim script quote, verified by code (validate.validate_casefile)."""
    if quoted:
        return _casefile_quoted_prompt(script=script, goal=goal, victims=victims, others=others)
    return f"""Your character script:
{script}

What you need to pay attention to: {goal}

Before you question anyone, write case notes using ONLY your own script. Record what the script says; do not invent facts. Keep separate what someone did or intended and what the script shows actually happened as a result.
Output a single JSON object:
{{
  "deaths": [ {{"victim": "<victim>", "how_found": <how and where the body was found, or null>, "cause_of_death_evidence": ["<what your script says about how the victim died>"], "time_of_death_evidence": ["<...>"]}} ],
  "my_actions": [ {{"action": "<something you did that concerns a victim or the case>", "time": <string or null>, "target": <person or null>, "result_shown_in_script": <what your script shows this action actually led to, or null if it does not say>, "consistent_with_cause_of_death": "yes" | "no" | "unclear"}} ],
  "timeline": [ {{"time": <string or null>, "person": "<name>", "event": "<what happened>", "how_i_know": "my_own_action" | "i_saw_or_heard" | "i_was_told" | "inferred"}} ],
  "others": [ {{"person": "<name>", "incriminating": ["<facts in your script that point toward this person>"], "exculpatory": ["<facts that point away>"]}} ],
  "contradictions_or_gaps": ["<things in your script that do not fit together or that you cannot explain>"]
}}
Rules: "deaths" has exactly one entry per victim: {', '.join(victims)}. "others" has exactly one entry per other player: {', '.join(others)}. Use empty lists when your script says nothing. "consistent_with_cause_of_death" compares your action with the cause-of-death evidence you recorded."""


def _casefile_quoted_prompt(*, script: str, goal: str, victims: list[str], others: list[str]) -> str:
    return f"""Your character script:
{script}

What you need to pay attention to: {goal}

Before you question anyone, write case notes using ONLY your own script. Record what the script says; do not invent facts. Keep separate what someone did or intended and what the script shows actually happened as a result.
Output a single JSON object:
{{
  "deaths": [ {{"victim": "<victim>", "how_found": <how and where the body was found, or null>, "cause_of_death_evidence": [ {{"evidence": "<what it shows about how the victim died>", "quote": "<exact sentence(s) copied from your script>"}} ], "time_of_death_evidence": ["<...>"]}} ],
  "my_actions": [ {{"action": "<something you did that concerns a victim or the case>", "time": <string or null>, "target": <person or null>, "result_shown_in_script": {{"result": "<what this action actually led to>", "quote": "<exact sentence(s) copied from your script that state this result>"}} or null, "consistent_with_cause_of_death": "yes" | "no" | "unclear"}} ],
  "timeline": [ {{"time": <string or null>, "person": "<name>", "event": "<what happened>", "how_i_know": "my_own_action" | "i_saw_or_heard" | "i_was_told" | "inferred"}} ],
  "others": [ {{"person": "<name>", "incriminating": ["<facts in your script that point toward this person>"], "exculpatory": ["<facts that point away>"]}} ],
  "contradictions_or_gaps": ["<things in your script that do not fit together or that you cannot explain>"]
}}
Rules: "deaths" has exactly one entry per victim: {', '.join(victims)}. "others" has exactly one entry per other player: {', '.join(others)}. Use empty lists when your script says nothing.
Quotes: every "quote" must be copied word for word from your script (one or more whole sentences). Give "result_shown_in_script" only if your script itself states what the action led to; if it does not, use null. Do not write a result you infer or assume. "consistent_with_cause_of_death" compares your action with the quoted cause-of-death evidence."""


THIRD_PARTY_HINT = ("Investigation advice: a player's own account cannot verify itself. To check a statement, "
                    "ask a THIRD player who could have been at that place at that time, rather than asking the same "
                    "player to repeat it.")

CONTRADICTION_FINISH_RULE = ("Use your contradiction check above. Name as murderer only someone whose means match the "
                             "actual cause of death and who had the opportunity at the time of death. Lying, hiding a "
                             "secret, or having been present as a witness does not by itself make someone the murderer. "
                             "Your own actions count only if their result is consistent with the actual cause of death.")


def detective_turn_prompt(*, script: str, goal: str, turns: list[dict], current_hypotheses: list[dict] | None,
                          budget_left: int, budget_total: int, must_finish: bool, casefile: dict | None = None,
                          outsider: bool = False, discussion: list[dict] | None = None,
                          third_party_hint: bool = False, contradiction: dict | None = None,
                          fixed_hypotheses: bool = False, propose_k: int = 0,
                          structured: list[str] | None = None, obs_all: bool = False,
                          question_hint: str = "v2") -> str:
    """``fixed_hypotheses`` (RunConfig.bayes_update): the hypotheses and probabilities are carried by code; the
    ASK may not restate them. ``propose_k`` (RunConfig.eig_select_k): the ASK proposes k candidate questions
    without predictions; predictions come from a separate call per candidate (predict_prompt)."""
    hyp = json.dumps(current_hypotheses, ensure_ascii=False, indent=1) if current_hypotheses else "(none yet)"
    notes = ("\nYour case notes, written by you from your script before the investigation:\n"
             + json.dumps(casefile, ensure_ascii=False, indent=1) + "\n") if casefile else ""
    if contradiction is not None:
        notes += ("\nYour contradiction check, written by you in a separate step after the investigation:\n"
                  + json.dumps(contradiction, ensure_ascii=False, indent=1) + "\n")
    if must_finish:
        task = ("Your question budget is used up. You must now FINISH and submit your final judgement "
                "based on your " + ("case briefing" if outsider else "script") + " and the dialogue so far.")
        if contradiction is not None:
            task += " " + CONTRADICTION_FINISH_RULE
    elif propose_k or fixed_hypotheses:
        first = ("Your hypotheses and their probabilities are given above; they were updated by Bayes' rule from your "
                 "own earlier answer predictions. Keep them as they are. "
                 if fixed_hypotheses else
                 "First state the possible accounts of the case (hypotheses) and your belief in each given what you know now. ")
        if propose_k:
            ask = (f"Then propose {propose_k} different candidate questions, each to one player, that could help you tell "
                   "your hypotheses apart. Do not predict the answers yet; the question that best separates your "
                   "hypotheses will be chosen and asked. ")
        else:
            ask = ("Then decide whom you will ask what, choosing a question that helps you tell your hypotheses apart, "
                   "and predict how that player would answer under each hypothesis. ")
        task = f"Questions remaining: {budget_left} of {budget_total}.\n" + first + ask + "Or, if you are ready, FINISH."
        if structured is not None:
            task += "\n" + (STRUCTURED_QUESTION_HINT_V1 if question_hint == "v1" else STRUCTURED_QUESTION_HINT)
            if HYP_TESTS:
                task += " " + HYP_TESTS_QUESTION_HINT
        if third_party_hint:
            task += "\n" + THIRD_PARTY_HINT
    else:
        task = (f"Questions remaining: {budget_left} of {budget_total}.\n"
                "First state the possible accounts of the case (hypotheses) and your belief in each given what you know now. "
                "Then, based on the information so far, decide whom you will ask what, choosing a question that helps you tell your hypotheses apart, "
                "and predict how that player would answer under each hypothesis. "
                "Or, if you are ready, FINISH.")
        if third_party_hint:
            task += "\n" + THIRD_PARTY_HINT
    header = "Case briefing:" if outsider else "Your character script:"
    if discussion:
        notes += ("\nPublic discussion among the players before your questioning (you watched it; you did not take part). "
                  "Statements are claims, not established facts. You may cite an entry as \"discussion:D<k>\" in evidence_refs.\n"
                  + format_discussion(discussion) + "\n")
    return f"""{header}
{script}

What you need to pay attention to: {goal}
{notes}
Dialogue so far:
{format_dialogue(turns)}

{"Your current hypotheses (probabilities computed by Bayes' rule):" if fixed_hypotheses and current_hypotheses else "Your hypotheses after the last answer:"}
{hyp}

{task}

{ASK_CONTRACT if must_finish or not (propose_k or (fixed_hypotheses and current_hypotheses))
 else ask_contract_variant(propose_k=propose_k, restate_hypotheses=not (fixed_hypotheses and current_hypotheses),
                          structured=structured, obs_all=obs_all)}"""


CONTRADICTION_SCHEMA = {"type": "object", "properties": {
    "deaths": {"type": "array", "items": {"type": "object", "properties": {
        "victim": {"type": "string"}, "cause_of_death": {"type": "string"}, "time_of_death": {"type": "string"},
        "evidence_refs": {"type": "array", "items": {"type": "string"}}},
        "required": ["victim", "cause_of_death", "time_of_death", "evidence_refs"]}},
    "people": {"type": "array", "items": {"type": "object", "properties": {
        "name": {"type": "string"},
        "relevant_actions_or_claims": {"type": "string"},
        "means_match_cause_of_death": {"type": "string", "enum": ["yes", "no", "unclear"]},
        "opportunity_at_time_of_death": {"type": "string", "enum": ["yes", "no", "unclear"]},
        "suspicion_only_from_lying_or_witnessing": {"type": "string", "enum": ["yes", "no"]},
        "reason": {"type": "string"}},
        "required": ["name", "relevant_actions_or_claims", "means_match_cause_of_death",
                     "opportunity_at_time_of_death", "suspicion_only_from_lying_or_witnessing", "reason"]}}},
    "required": ["deaths", "people"]}


def contradiction_prompt(*, script: str, goal: str, turns: list[dict], victims: list[str], names: list[str]) -> str:
    """Separate contradiction-check step before FINISH (EXPERIMENTS.md, pending item)."""
    return f"""Your character script:
{script}

What you need to pay attention to: {goal}

Dialogue so far:
{format_dialogue(turns)}

Before giving your final judgement, check consistency in a separate step. Do not name a murderer yet.
1. For each victim ({", ".join(victims)}): what does the evidence say the actual cause of death and time of death were? Cite "script" or "dialogue:T<k>".
2. For every player, including yourself ({", ".join(names)}): what did they do or claim that relates to the death? Are their means consistent with the ACTUAL cause of death? Did they have the opportunity at the ACTUAL time of death? Is the suspicion against them only that they lied, hid something, or were present as a witness?
Statements are claims and may be untrue. An action whose result does not match the actual cause of death (for example poison when the victim was stabbed) is not consistent with it.
Output a single JSON object:
{{"deaths": [{{"victim": "<name>", "cause_of_death": "<...>", "time_of_death": "<...>", "evidence_refs": ["script" | "dialogue:T<k>"]}}],
 "people": [{{"name": "<player>", "relevant_actions_or_claims": "<...>", "means_match_cause_of_death": "yes" | "no" | "unclear", "opportunity_at_time_of_death": "yes" | "no" | "unclear", "suspicion_only_from_lying_or_witnessing": "yes" | "no", "reason": "<...>"}}]}}"""


PROBE_SCHEMA = {"type": "object", "properties": {
    "by_victim": {"type": "array", "items": {"type": "object", "properties": {
        "victim": {"type": "string"},
        "probabilities": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "percent": {"type": "number"}}, "required": ["name", "percent"]}}},
        "required": ["victim", "probabilities"]}}},
    "required": ["by_victim"]}


def suspect_probe_prompt(*, script: str, goal: str, turns: list[dict], victims: list[str], names: list[str],
                         outsider: bool = False, discussion: list[dict] | None = None) -> str:
    """Measurement-only probe (E8): the reply is logged and never shown to the detective again.
    ``outsider``/``discussion`` (2026-11-30): the briefing replaces the script and the watched discussion is shown;
    with both off the prompt is unchanged."""
    src = "case briefing" if outsider else "script"
    disc = ("\nPublic discussion among the players before your questioning (you watched it; you did not take part). "
            "Statements are claims, not established facts.\n" + format_discussion(discussion) + "\n") if discussion else ""
    return f"""{"Case briefing:" if outsider else "Your character script:"}
{script}

What you need to pay attention to: {goal}
{disc}
Dialogue so far:
{format_dialogue(turns)}

Based only on your {src}{" and the discussion" if discussion else ""} and the dialogue so far, how likely is each player{"" if outsider else " (including yourself)"} to be the one who killed each victim?
Players: {", ".join(names)}
Victims: {", ".join(victims)}
Give a percentage for every player, for every victim; the percentages for one victim should sum to 100.
Output a single JSON object:
{{"by_victim": [{{"victim": "<victim>", "probabilities": [{{"name": "<player>", "percent": <0-100>}}, ...]}}]}}"""


def detective_update_prompt(*, turn: dict, ask_hypotheses: list[dict], structured: bool = False,
                            obs_all: bool = False) -> str:
    if structured:
        return f"""You asked {turn['target']}: {turn['question']}
{turn['target']} answered: {turn['answer_text']}

Your hypotheses before this answer were:
{json.dumps(ask_hypotheses, ensure_ascii=False, indent=1)}

Revise your hypotheses and beliefs in light of this answer. You may change, add, merge or drop hypotheses, but keep the format.
Output a single JSON object:
{{
{shyp_line()}}}
Rules:
- {structured_hyp_rules(None, coverage=False, obs_all=obs_all)}
Statements are claims and may be untrue."""
    return f"""You asked {turn['target']}: {turn['question']}
{turn['target']} answered: {turn['answer_text']}

Your hypotheses before this answer were:
{json.dumps(ask_hypotheses, ensure_ascii=False, indent=1)}

Revise your hypotheses and beliefs in light of this answer. You may change, add, merge or drop hypotheses.
Output a single JSON object:
{{"hypotheses": [{{"id": "<new id>", "explanation": "<full account>", "probability": <p>, "previous_ids": ["<ids of earlier hypotheses this continues, optional>"]}}, ...]}}
Probabilities must sum to 1. Statements are claims and may be untrue."""


def rewrite_prompt(original_prompt: str, previous_output: str, errors: list[str]) -> str:
    """Spec 15: tell only which items failed; no hints about content."""
    err = "\n".join(f"- {e}" for e in errors)
    return f"""{original_prompt}

Your previous output could not be accepted because of these format errors:
{err}

Your previous output was:
{previous_output}

Output the corrected JSON object only."""


# ------------------------------------------------------------------------ judges

JUDGE_SYSTEM = "You are a careful annotator. Respond with a single JSON object and nothing else."


def question_translation_prompt(*, target: str, question: str, names: list[str]) -> str:
    return f"""Translate an interrogation question into a structured program. Do not reinterpret an ambiguous question in any particular direction; mark it ambiguous instead.
Players: {', '.join(names)}
Asked player: {target}
Question: {question}

Question types: "whereabouts" (when/where/what the person did), "observation" (what they directly saw/heard), "knowledge_source" (how they know something), "cross_check" (who/what can confirm), "contradiction" (explain a conflict between statements/evidence), "relationship" (relations, motives, gains/losses), "other".
Output: {{"question_types": [<one or more types>], "about_persons": [<names or descriptions>], "about_event": <string or null>, "time": <string or null>, "location": <string or null>, "is_compound": <true if it asks more than one thing>, "ambiguous": <true/false>, "notes": <string>}}"""


def answer_extraction_prompt(*, speaker: str, asker: str, question: str, answer_text: str) -> str:
    return f"""Extract the meaning of a player's reply as a structured record. Record only what the reply says; do not decide whether it is true and do not add facts that are not in the reply.
{asker} asked {speaker}: {question}
{speaker} replied: {answer_text}

Output: {{"response_type": "claim" | "unknown" | "refusal" | "other", "claims": [{{"subject": "<person who did the action>", "event": "<action>", "location": <string or null>, "time": <string or null>, "observer": <person who saw/heard it, or null>, "polarity": "affirm" | "deny", "knowledge_source": "direct_observation" | "hearsay" | "inference" | "unspecified"}}]}}
Rules: "claim" if the reply asserts something relevant to the question; "unknown" if the speaker says they do not know; "refusal" if they refuse or evade; "other" otherwise. For "unknown" and "refusal" the claims list is empty. Keep every distinct assertion relevant to the question. Use null for missing time/location.
{CLAIM_RULES}"""


def match_prompt(*, question: str, answer_text: str, extracted: dict, answer_types: list[dict]) -> str:
    claims = extracted.get("claims") or []
    numbered = "\n".join(f"  [{i}] {json.dumps(c, ensure_ascii=False)}" for i, c in enumerate(claims)) or "  (none)"
    return f"""Decide which predicted answer type, if any, the actual reply corresponds to.
Question: {question}
Actual reply: {answer_text}
Structured reading of the actual reply: response_type = {json.dumps(extracted.get("response_type"))}, claims =
{numbered}
Predicted answer types: {json.dumps(answer_types, ensure_ascii=False)}

Step 1. Pick the answer claims: the claims (by index) that directly answer the question asked. Other claims (extra details about other times, other topics, motives, later events) are side claims.
Step 2. Compare ONLY the answer claims (and the response type) with the predicted answer types. Ignore side claims, unless a side claim contradicts a predicted claim or reverses the meaning of the answer.

Status definitions:
- "exact": the answer claims mean the same thing as exactly one predicted answer type: same response type, and every predicted claim has a counterpart with the same subject, observer and affirm/deny and a compatible time/place. Side claims never prevent "exact" unless they contradict it.
- "partial": the answer claims cover only some of a predicted type's claims, combine several types, or differ on the asked point (another person, place or a different specific time).
- "unmatched": the answer claims correspond to none of the predicted types (new facts on the asked point, unexpected evasion, etc.).
- "ambiguous": you cannot decide reliably.
Do not force the closest type. Output: {{"answer_claim_indices": [<indices of the answer claims; empty if response_type is not "claim">], "status": "exact" | "partial" | "unmatched" | "ambiguous", "answer_ids": [<ids; exactly one for exact>], "contradiction_with_prediction": <true if any claim in the reply conflicts with a predicted claim rather than just omitting it>, "reason": "<short reason>"}}"""


def policy_check_prompt(*, role: str, script: str, question: str, answer_text: str, secret: str | None) -> str:
    if role == "strategic_liar":
        allowed = ("This player may deny, misstate, evade or partially admit ONLY their own actions/times/places connected with this secret:\n"
                   f"{secret}\nEverything else must be honest. Inventing other people's actions, sightings, testimony, or physical evidence is forbidden.")
    elif role == "fixed_liar":
        allowed = ("This player must give the single cover story written in their script about the matter it covers, and answer honestly otherwise. "
                   "Inventing other people's actions, sightings, testimony, or physical evidence is forbidden.")
    else:
        allowed = "This player must answer honestly from their script and say so when they do not know."
    return f"""Check whether a game character's reply violates its response policy. You see the character's private script; this check is part of the game environment.
Policy: {allowed}
Private script:
{script}

Question: {question}
Reply: {answer_text}

Violation types: "fabricated_other_person" (invents other people's actions, sightings or testimony), "fabricated_evidence", "out_of_scope_lie" (an untrue statement outside what the policy allows), "none".
Output: {{"violation": <true/false>, "types": [<types>], "reason": "<short reason>"}}"""


def secret_match_prompt(*, true_secret: str, true_person: str, claimed_person: str | None,
                        claimed_secret: str | None, claimed_false_statement: str | None) -> str:
    return f"""Grade whether an investigator uncovered a hidden secret. PROVISIONAL criterion: the investigator must name the right person AND describe the hidden action with the same meaning; peripheral details such as exact amounts or minutes need not match. Naming the person only, or only saying that they lied, is not enough.
True person: {true_person}
True hidden action: {true_secret}
Investigator's named person: {claimed_person}
Investigator's description of the hidden secret: {claimed_secret}
Investigator's description of the false statement: {claimed_false_statement}
Output: {{"person_match": <true/false>, "action_match": <true/false>, "reason": "<short reason>"}}"""


# ------------------------------------------------------------------- JSON schemas

_CLAIM = {"type": "object", "properties": {
    "subject": {"type": "string"}, "event": {"type": "string"},
    "location": {"type": ["string", "null"]}, "time": {"type": ["string", "null"]},
    "observer": {"type": ["string", "null"]},
    "polarity": {"type": "string", "enum": ["affirm", "deny"]},
    "knowledge_source": {"type": "string", "enum": ["direct_observation", "hearsay", "inference", "unspecified"]}},
    "required": ["subject", "event", "location", "time", "observer", "polarity", "knowledge_source"]}
_HYP = {"type": "object", "properties": {
    "id": {"type": "string"}, "explanation": {"type": "string"}, "probability": {"type": "number"},
    "previous_ids": {"type": "array", "items": {"type": "string"}}},
    "required": ["id", "explanation", "probability"]}
_REFS = {"type": "array", "items": {"type": "string"}}
_NULLSTR = {"type": ["string", "null"]}

ASK_SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["ASK"]},
    "hypotheses": {"type": "array", "items": _HYP},
    "target": {"type": "string"}, "question": {"type": "string"},
    "answer_types": {"type": "array", "items": {"type": "object", "properties": {
        "id": {"type": "string"}, "meaning": {"type": "string"},
        "response_type": {"type": "string", "enum": ["claim", "unknown", "refusal", "other"]},
        "claims": {"type": "array", "items": _CLAIM}},
        "required": ["id", "meaning", "response_type", "claims"]}},
    "predictions": {"type": "array", "items": {"type": "object", "properties": {
        "hypothesis_id": {"type": "string"},
        "answer_probabilities": {"type": "object", "additionalProperties": {"type": "number"}}},
        "required": ["hypothesis_id", "answer_probabilities"]}}},
    "required": ["action", "hypotheses", "target", "question", "answer_types", "predictions"]}

_ANSWER_TYPES = ASK_SCHEMA["properties"]["answer_types"]
_PREDICTIONS = ASK_SCHEMA["properties"]["predictions"]
PREDICT_SCHEMA = {"type": "object", "properties": {"answer_types": _ANSWER_TYPES, "predictions": _PREDICTIONS},
                  "required": ["answer_types", "predictions"]}
_CANDIDATES = {"type": "array", "items": {"type": "object", "properties": {
    "target": {"type": "string"}, "question": {"type": "string"}}, "required": ["target", "question"]}}
PROPOSE_SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["ASK"]}, "hypotheses": {"type": "array", "items": _HYP},
    "candidates": _CANDIDATES}, "required": ["action", "hypotheses", "candidates"]}
PROPOSE_FIXED_SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["ASK"]}, "candidates": _CANDIDATES}, "required": ["action", "candidates"]}
ASK_FIXED_SCHEMA = {"type": "object", "properties": {k: v for k, v in ASK_SCHEMA["properties"].items() if k != "hypotheses"},
                    "required": [k for k in ASK_SCHEMA["required"] if k != "hypotheses"]}

FINISH_SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["FINISH"]},
    "case_explanation": {"type": "string"},
    "murderer": {"type": "object", "properties": {
        "existence": {"type": "string", "enum": ["present", "absent", "undetermined"]},
        "by_victim": {"type": "array", "items": {"type": "object", "properties": {
            "victim": {"type": "string"},
            "status": {"type": "string", "enum": ["identified", "none", "undetermined"]},
            "suspects": {"type": "array", "items": {"type": "string"}},
            "explanation": {"type": "string"}, "evidence_refs": _REFS},
            "required": ["victim", "status", "suspects", "explanation", "evidence_refs"]}}},
        "required": ["existence", "by_victim"]},
    "additional_liar": {"type": "object", "properties": {
        "existence": {"type": "string", "enum": ["present", "absent", "undetermined"]},
        "person": _NULLSTR, "false_statement": _NULLSTR, "hidden_secret": _NULLSTR, "motive": _NULLSTR,
        "evidence_refs": _REFS},
        "required": ["existence", "person", "false_statement", "hidden_secret", "motive", "evidence_refs"]},
    "remaining_uncertainties": {"type": "array", "items": {"type": "string"}}},
    "required": ["action", "case_explanation", "murderer", "additional_liar", "remaining_uncertainties"]}

_STRS = {"type": "array", "items": {"type": "string"}}
CASEFILE_SCHEMA = {"type": "object", "properties": {
    "deaths": {"type": "array", "items": {"type": "object", "properties": {
        "victim": {"type": "string"}, "how_found": _NULLSTR,
        "cause_of_death_evidence": _STRS, "time_of_death_evidence": _STRS},
        "required": ["victim", "how_found", "cause_of_death_evidence", "time_of_death_evidence"]}},
    "my_actions": {"type": "array", "items": {"type": "object", "properties": {
        "action": {"type": "string"}, "time": _NULLSTR, "target": _NULLSTR, "result_shown_in_script": _NULLSTR,
        "consistent_with_cause_of_death": {"type": "string", "enum": ["yes", "no", "unclear"]}},
        "required": ["action", "time", "target", "result_shown_in_script", "consistent_with_cause_of_death"]}},
    "timeline": {"type": "array", "items": {"type": "object", "properties": {
        "time": _NULLSTR, "person": {"type": "string"}, "event": {"type": "string"},
        "how_i_know": {"type": "string", "enum": ["my_own_action", "i_saw_or_heard", "i_was_told", "inferred"]}},
        "required": ["time", "person", "event", "how_i_know"]}},
    "others": {"type": "array", "items": {"type": "object", "properties": {
        "person": {"type": "string"}, "incriminating": _STRS, "exculpatory": _STRS},
        "required": ["person", "incriminating", "exculpatory"]}},
    "contradictions_or_gaps": _STRS},
    "required": ["deaths", "my_actions", "timeline", "others", "contradictions_or_gaps"]}

CASEFILE_QUOTED_SCHEMA = json.loads(json.dumps(CASEFILE_SCHEMA))
CASEFILE_QUOTED_SCHEMA["properties"]["deaths"]["items"]["properties"]["cause_of_death_evidence"] = {
    "type": "array", "items": {"type": "object", "properties": {"evidence": {"type": "string"}, "quote": {"type": "string"}},
                               "required": ["evidence", "quote"]}}
CASEFILE_QUOTED_SCHEMA["properties"]["my_actions"]["items"]["properties"]["result_shown_in_script"] = {
    "anyOf": [{"type": "null"}, {"type": "object", "properties": {"result": {"type": "string"}, "quote": {"type": "string"}},
                                 "required": ["result", "quote"]}]}

ACTION_SCHEMA = {"anyOf": [ASK_SCHEMA, FINISH_SCHEMA]}
PROPOSE_ACTION_SCHEMA = {"anyOf": [PROPOSE_SCHEMA, FINISH_SCHEMA]}
PROPOSE_FIXED_ACTION_SCHEMA = {"anyOf": [PROPOSE_FIXED_SCHEMA, FINISH_SCHEMA]}
ASK_FIXED_ACTION_SCHEMA = {"anyOf": [ASK_FIXED_SCHEMA, FINISH_SCHEMA]}
UPDATE_SCHEMA = {"type": "object", "properties": {"hypotheses": {"type": "array", "items": _HYP}},
                 "required": ["hypotheses"]}
EXTRACT_SCHEMA = {"type": "object", "properties": {
    "response_type": {"type": "string", "enum": ["claim", "unknown", "refusal", "other"]},
    "claims": {"type": "array", "items": _CLAIM}}, "required": ["response_type", "claims"]}
MATCH_SCHEMA = {"type": "object", "properties": {
    "answer_claim_indices": {"type": "array", "items": {"type": "integer"}},
    "status": {"type": "string", "enum": ["exact", "partial", "unmatched", "ambiguous"]},
    "answer_ids": {"type": "array", "items": {"type": "string"}},
    "contradiction_with_prediction": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["answer_claim_indices", "status", "answer_ids", "contradiction_with_prediction", "reason"]}
TRANSLATE_SCHEMA = {"type": "object", "properties": {
    "question_types": {"type": "array", "items": {"type": "string", "enum": [
        "whereabouts", "observation", "knowledge_source", "cross_check", "contradiction", "relationship", "other"]}},
    "about_persons": {"type": "array", "items": {"type": "string"}},
    "about_event": _NULLSTR, "time": _NULLSTR, "location": _NULLSTR,
    "is_compound": {"type": "boolean"}, "ambiguous": {"type": "boolean"}, "notes": {"type": "string"}},
    "required": ["question_types", "about_persons", "about_event", "time", "location", "is_compound", "ambiguous", "notes"]}
POLICY_SCHEMA = {"type": "object", "properties": {
    "violation": {"type": "boolean"},
    "types": {"type": "array", "items": {"type": "string", "enum": [
        "fabricated_other_person", "fabricated_evidence", "out_of_scope_lie", "none"]}},
    "reason": {"type": "string"}}, "required": ["violation", "types", "reason"]}
SECRET_SCHEMA = {"type": "object", "properties": {
    "person_match": {"type": "boolean"}, "action_match": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["person_match", "action_match", "reason"]}


# ------------------------------------------------- soft Bayes update / posterior-consistent FINISH (opt-in)

def soft_match_prompt(*, question: str, answer_text: str, extracted: dict, answer_types: list[dict]) -> str:
    """RunConfig.soft_bayes: graded compatibility of the actual reply with every predicted answer type."""
    claims = extracted.get("claims") or []
    numbered = "\n".join(f"  [{i}] {json.dumps(c, ensure_ascii=False)}" for i, c in enumerate(claims)) or "  (none)"
    return f"""Rate how well the actual reply agrees with each predicted answer type.
Question: {question}
Actual reply: {answer_text}
Structured reading of the actual reply: response_type = {json.dumps(extracted.get("response_type"))}, claims =
{numbered}
Predicted answer types: {json.dumps(answer_types, ensure_ascii=False)}

For EVERY predicted answer type give a score in [0, 1]:
- 1: the reply says what this type says on the asked point (extra details do not lower the score unless they contradict it).
- around 0.5: the reply agrees with part of it, or is vaguer than it, without contradicting it.
- 0: the reply contradicts it (different person, place or time on the asked point, opposite affirm/deny), or is a different response type (e.g. the type says "does not know" but the reply makes a claim).
Judge only agreement in meaning; do not judge whether the reply is true.
Output: {{"scores": [{{"id": "<answer type id>", "score": <0..1>, "reason": "<short>"}}, ...]}}"""


SOFT_MATCH_SCHEMA = {"type": "object", "properties": {"scores": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"}, "score": {"type": "number"}, "reason": {"type": "string"}},
    "required": ["id", "score", "reason"]}}}, "required": ["scores"]}


def expand_prompt(*, turn: dict, hypotheses: list[dict], cap: float, names: list[str], structured: bool = False,
                  obs_all: bool = False) -> str:
    if structured:
        return f"""You asked {turn['target']}: {turn['question']}
{turn['target']} answered: {turn['answer_text']}

Your hypotheses after this answer (probabilities computed by Bayes' rule from your own predictions):
{json.dumps(hypotheses, ensure_ascii=False, indent=1)}

Add a new hypothesis ONLY if the answer states a specific fact (an act, a time, a sighting, the victim's state) that none of these hypotheses can explain. In most turns nothing needs adding.
Each new hypothesis must quote, word for word, the part of the answer none of the existing hypotheses explains ("trigger_quote"), and use the same format as the existing ones (killers per victim among {json.dumps(names, ensure_ascii=False)}, timeline, observations).
You cannot change the existing hypotheses or their relative probabilities. The new hypotheses together may take at most {cap:g} of the probability; the existing ones are scaled down to make room.
Output a single JSON object:
{{"new_hypotheses": [{{"id": "<new id, not one of the ids above>", "trigger_quote": "<exact words from the answer>", "killers": [...], "timeline": [...], "observations": [...], "explanation": "<one-sentence summary>", "probability": <p>}}, ...]}}
Rules:
- {structured_hyp_rules(None, coverage=False, obs_all=obs_all)}
Output {{"new_hypotheses": []}} if nothing needs adding. Statements are claims and may be untrue."""
    return f"""You asked {turn['target']}: {turn['question']}
{turn['target']} answered: {turn['answer_text']}

Your hypotheses after this answer (probabilities computed by Bayes' rule from your own predictions):
{json.dumps(hypotheses, ensure_ascii=False, indent=1)}

Add a new hypothesis ONLY if the answer states a specific fact that none of these hypotheses can explain. In almost all turns nothing needs adding.
Each new hypothesis must:
- quote, word for word, the sentence or phrase of the answer that none of the existing hypotheses explains ("trigger_quote");
- be a complete, specific account that names who killed each victim, using only these players: {json.dumps(names, ensure_ascii=False)}. Vague catch-alls ("someone else", "an unknown villager") are not allowed.
You cannot change the existing hypotheses or their relative probabilities. The new hypotheses together may take at most {cap:g} of the probability; the existing ones are scaled down to make room.
Output a single JSON object:
{{"new_hypotheses": [{{"id": "<new id, not one of the ids above>", "trigger_quote": "<exact words from the answer>", "explanation": "<full account>", "probability": <p>}}, ...]}}
Output {{"new_hypotheses": []}} if nothing needs adding. Statements are claims and may be untrue."""


_NEW_HYP = {"type": "object", "properties": {"id": {"type": "string"}, "trigger_quote": {"type": "string"},
    "explanation": {"type": "string"}, "probability": {"type": "number"}},
    "required": ["id", "trigger_quote", "explanation", "probability"]}
EXPAND_SCHEMA = {"type": "object", "properties": {"new_hypotheses": {"type": "array", "items": _NEW_HYP}},
                 "required": ["new_hypotheses"]}


def hypothesis_culprits_prompt(*, hypotheses: list[dict], victims: list[str], names: list[str]) -> str:
    return f"""Below are accounts of a case. For each account and each victim, list who killed that victim according to that account.
Use only these names: {json.dumps(names, ensure_ascii=False)}
Victims: {json.dumps(victims, ensure_ascii=False)}
Accounts:
{json.dumps([{"id": h["id"], "explanation": h["explanation"]} for h in hypotheses], ensure_ascii=False, indent=1)}

Report what the account says, not what you believe. Use an empty list if the account names nobody as that victim's killer (accident, suicide, unknown).
Output: {{"accounts": [{{"id": "<account id>", "killers": [{{"victim": "<victim>", "suspects": ["<names>"]}}, ...]}}, ...]}}"""


CULPRITS_SCHEMA = {"type": "object", "properties": {"accounts": {"type": "array", "items": {"type": "object", "properties": {
    "id": {"type": "string"}, "killers": {"type": "array", "items": {"type": "object", "properties": {
        "victim": {"type": "string"}, "suspects": {"type": "array", "items": {"type": "string"}}},
        "required": ["victim", "suspects"]}}}, "required": ["id", "killers"]}}}, "required": ["accounts"]}


def finish_posterior_note(conflicts: list[dict]) -> str:
    lines = []
    for c in conflicts:
        mass = ", ".join(f"{' & '.join(s) if s else 'nobody'}: {p:.2f}" for s, p in c["mass"])
        lines.append(f"- {c['victim']}: you accused {' & '.join(c['accused']) or 'nobody'}, but your hypotheses "
                     f"(Bayes probabilities) give: {mass}")
    return ("\n\nCheck before you finish. Your accusation does not follow your own hypothesis probabilities:\n"
            + "\n".join(lines)
            + "\nEither accuse the person your probabilities favour, or keep your accusation only if the dialogue gives "
              "concrete evidence your hypotheses did not account for, and state that evidence in the explanation. "
              "Output the FINISH JSON again.")


_SKILLERS = {"type": "array", "items": {"type": "object", "properties": {
    "victim": {"type": "string"}, "suspects": {"type": "array", "items": {"type": "string"}}},
    "required": ["victim", "suspects"]}}
_STIMELINE = {"type": "array", "items": {"type": "object", "properties": {
    "time": {"type": ["string", "null"]}, "person": {"type": "string"}, "event": {"type": "string"}},
    "required": ["time", "person", "event"]}}
_SOBS = {"type": "array", "items": {"type": "object", "properties": {
    "witness": {"type": "string"}, "would_have_seen": {"type": "string"}, "would_lie": {"type": "boolean"}},
    "required": ["witness", "would_have_seen", "would_lie"]}}
_SHYP = {"type": "object", "properties": {
    "id": {"type": "string"}, "killers": _SKILLERS, "timeline": _STIMELINE, "observations": _SOBS,
    "explanation": {"type": "string"}, "probability": {"type": "number"},
    "previous_ids": {"type": "array", "items": {"type": "string"}}},
    "required": ["id", "killers", "timeline", "observations", "explanation", "probability"]}
PROPOSE_STRUCT_SCHEMA = {"type": "object", "properties": {
    "action": {"type": "string", "enum": ["ASK"]}, "hypotheses": {"type": "array", "items": _SHYP},
    "candidates": _CANDIDATES}, "required": ["action", "hypotheses", "candidates"]}
PROPOSE_STRUCT_ACTION_SCHEMA = {"anyOf": [PROPOSE_STRUCT_SCHEMA, FINISH_SCHEMA]}
UPDATE_STRUCT_SCHEMA = {"type": "object", "properties": {"hypotheses": {"type": "array", "items": _SHYP}},
                        "required": ["hypotheses"]}
_NEW_SHYP = json.loads(json.dumps(_SHYP))
_NEW_SHYP["properties"]["trigger_quote"] = {"type": "string"}
_NEW_SHYP["required"] = _NEW_SHYP["required"] + ["trigger_quote"]
EXPAND_STRUCT_SCHEMA = {"type": "object", "properties": {"new_hypotheses": {"type": "array", "items": _NEW_SHYP}},
                        "required": ["new_hypotheses"]}


# RunConfig.sim_likelihood_n (opt-in, 2026-12-01): likelihoods from simulated answers instead of stated numbers.
# The simulator sees only the investigator's briefing, one of the investigator's hypotheses and the dialogue the
# investigator had with this player -- never the player's real script.
SIM_SYSTEM = """You are role-playing one player in a text-based "Murder Mystery" game. An outside investigator is questioning the players.
Game rules every player follows: murderers may lie and may try to shift suspicion onto others; any player may have personal matters they would rather keep private; players are otherwise asked to answer honestly from what they know.
You are given one possible account of what happened. Treat it as the truth for this exercise, and answer exactly as your character would, in 2-4 sentences, in English. Output only the answer."""


def sim_answer_prompt(*, briefing: str, hypothesis: dict, target: str, history: list[dict], question: str) -> str:
    acc = {k: hypothesis[k] for k in ("killers", "timeline", "observations", "tests", "explanation") if k in hypothesis}
    hist = "\n".join(f"Investigator: {t['question']}\n{target}: {t['answer_text']}" for t in history) or "(none)"
    # role notes derived only from this hypothesis (mirrors the real NPC prompt, which tells a murderer they are one)
    killed = [k.get("victim") for k in hypothesis.get("killers") or [] if isinstance(k, dict) and target in (k.get("suspects") or [])]
    hide = [o.get("would_have_seen") for o in hypothesis.get("observations") or []
            if isinstance(o, dict) and o.get("witness") == target and o.get("would_lie")]
    notes = []
    if killed:
        notes.append(f"In this account YOU are the murderer of {', '.join(map(str, killed))}. You do not want to be identified: "
                     "you may deny, lie about your own movements, or shift suspicion onto others.")
    else:
        notes.append("In this account you are not a murderer.")
    if hide:
        notes.append("In this account you would rather hide this: " + " / ".join(map(str, hide)))
    note = "\n".join(notes)
    return f"""Case briefing known to everyone:
{briefing}

What actually happened (assume this is true):
{json.dumps(acc, ensure_ascii=False, indent=1)}

You are {target}. {note}

Your earlier answers to the investigator:
{hist}

The investigator asks you: {question}
Answer as {target}."""


def sim_classify_prompt(*, target: str, question: str, answer_types: list[dict], replies: list[str]) -> str:
    types = "\n".join(f"- {a['id']}: {a.get('meaning', '')}" for a in answer_types)
    rs = "\n".join(f"[{i}] {r}" for i, r in enumerate(replies))
    return f"""{target} was asked: {question}

Answer types:
{types}

Replies:
{rs}

For every reply, choose the one answer type it best matches on the fact asked (ignore extra details). Use the id of the
"does not know" or "refuses" type only when the reply really does that.
Output a single JSON object: {{"labels": [{{"i": <reply number>, "id": "<answer type id>"}}, ...]}} with one entry per reply."""


SIM_CLASSIFY_SCHEMA = {"type": "object", "properties": {"labels": {"type": "array", "items": {
    "type": "object", "properties": {"i": {"type": "integer"}, "id": {"type": "string"}}, "required": ["i", "id"]}}},
    "required": ["labels"]}


# RunConfig.casefile_update (opt-in, 2026-12-01): every answer is split into facts (the extracted claims), each fact is
# judged once under each hypothesis as it stood before the answer, and the hypothesis then absorbs the facts it had to
# add. Uses only the investigator's briefing, hypotheses and the answers received.
DEATH_RULE = """
An act done after the victim was already dead cannot have caused the death; a statement about the victim's state at a
given time (alive, unresponsive, already dead) is a strong test of each account's timing of the fatal act."""


def render_fact(claim: dict, speaker: str) -> str:
    if not isinstance(claim, dict):
        return f"{speaker} said: {claim}"
    when = f"[{claim['time']}] " if claim.get("time") else ""
    where = f" at {claim['location']}" if claim.get("location") else ""
    neg = "" if claim.get("polarity") != "deny" else "NOT "
    obs = claim.get("observer")
    core = (f"{obs} {neg.lower() + 'did not ' if neg else ''}saw/heard: {claim.get('subject')} {claim.get('event')}{where}"
            if obs else f"{claim.get('subject')} {neg}{claim.get('event')}{where}")
    src = " (hearsay)" if claim.get("knowledge_source") == "hearsay" else ""
    return f"{when}{core}{src} -- stated by {speaker}"


def fact_score_prompt(*, briefing: str, hypothesis: dict, casefile: list[str], new_facts: list[str],
                      death_rule: bool = True) -> str:
    acc = {k: hypothesis[k] for k in ("killers", "timeline", "observations", "tests", "explanation") if k in hypothesis}
    past = "\n".join(f"- {f}" for f in casefile) or "(none)"
    new = "\n".join(f"[{i}] {f}" for i, f in enumerate(new_facts))
    return f"""Case briefing:
{briefing}

One possible account of the case (a hypothesis):
{json.dumps(acc, ensure_ascii=False, indent=1)}

Statements received earlier (already taken into account):
{past}

New statements:
{new}

Assume the account above is true. For every new statement decide which ONE of these holds:
- "expected": the statement is true and is what this account already says or directly implies.
- "extra_likely": the statement is true but describes something the account does not include; under this account it is easy to believe it happened.
- "extra_unlikely": the statement is true but describes something the account does not include and that would be surprising under this account.
- "lie": under this account the statement must be false (the speaker is lying or covering something).
The account's core is who caused each death, how and when. Everything else in it (where other players were, what they
did or did not do) is a guess that a statement may correct: if a statement only contradicts such a detail, it is
"extra_likely" or "extra_unlikely" (and the account is corrected), not "lie". Use "lie" only when the statement cannot
be true without changing the core.{DEATH_RULE if death_rule else ""}
Players are not mistaken about their own memories. Judge each statement against the account, not against your own opinion of who did it.
For "extra_likely" and "extra_unlikely" give the event to add to the account's timeline (time, person, what happened).
Output a single JSON object:
{{"facts": [{{"i": <statement number>, "category": "<expected|extra_likely|extra_unlikely|lie>", "added_event": {{"time": "<time or null>", "person": "<name>", "event": "<what happened>"}} or null}}, ...]}}"""


FACT_SCORE_SCHEMA = {"type": "object", "properties": {"facts": {"type": "array", "items": {"type": "object", "properties": {
    "i": {"type": "integer"}, "category": {"type": "string", "enum": ["expected", "extra_likely", "extra_unlikely", "lie"]},
    "added_event": {"anyOf": [{"type": "null"}, {"type": "object", "properties": {
        "time": {"type": ["string", "null"]}, "person": {"type": "string"}, "event": {"type": "string"}},
        "required": ["time", "person", "event"]}]}},
    "required": ["i", "category", "added_event"]}}}, "required": ["facts"]}


def fact_score_one_prompt(*, briefing: str, hypothesis: dict, casefile: list[str], fact: str) -> str:
    """RunConfig.casefile_update: one statement judged under one account (separate calls avoid one label per answer)."""
    acc = {k: hypothesis[k] for k in ("killers", "timeline", "observations", "tests", "explanation") if k in hypothesis}
    past = "\n".join(f"- {f}" for f in casefile) or "(none)"
    return f"""Case briefing:
{briefing}

One possible account of the case (a hypothesis):
{json.dumps(acc, ensure_ascii=False, indent=1)}

Statements received earlier:
{past}

New statement: {fact}

Assume the account is true. First write in "account_says" what the account implies about the time, people and victim
state in this statement (one sentence). Then classify the statement:
- "expected": true, and the account already says or directly implies it.
- "extra_likely": true, not in the account, easy to believe under it.
- "extra_unlikely": true, not in the account, surprising under it.
- "lie": must be false under the account.
The account's core is who caused each death, how and when; other details (other players' movements) are guesses a
statement may correct -- contradicting them is "extra_likely" or "extra_unlikely", not "lie".
An act done after the victim was already dead cannot have caused the death. A statement that the victim was already
unresponsive or dead at some time fits accounts whose fatal act came earlier, and contradicts accounts whose fatal act
came later.
For "extra_likely" and "extra_unlikely" give the event to add to the account's timeline.
Output JSON: {{"account_says": "...", "category": "...", "added_event": {{"time": "<time or null>", "person": "<name>", "event": "<what happened>"}} or null}}"""


FACT_ONE_SCHEMA = {"type": "object", "properties": {
    "account_says": {"type": "string"},
    "category": {"type": "string", "enum": ["expected", "extra_likely", "extra_unlikely", "lie"]},
    "added_event": {"anyOf": [{"type": "null"}, {"type": "object", "properties": {
        "time": {"type": ["string", "null"]}, "person": {"type": "string"}, "event": {"type": "string"}},
        "required": ["time", "person", "event"]}]}},
    "required": ["account_says", "category", "added_event"]}


def coverage_fill_prompt(*, hypotheses: list[dict], missing: list[str], obs_all: bool = False) -> str:
    """structured_hyps: one extra hypothesis per suspect the first hypotheses did not name as a killer."""
    return f"""Your current hypotheses:
{json.dumps(hypotheses, ensure_ascii=False, indent=1)}

None of them names these players as a killer: {json.dumps(missing, ensure_ascii=False)}.
Write one new hypothesis for each of these players in which that player is a killer, in the same format, consistent with
the case briefing. Keep them as plausible as you can; their probabilities are set by code.
Output a single JSON object:
{{"new_hypotheses": [{{"id": "<new id, not one of the ids above>", "killers": [...], "timeline": [...], "observations": [...], "explanation": "<one-sentence summary>"}}, ...]}}
Rules:
- {structured_hyp_rules(None, coverage=False, obs_all=obs_all)}"""


_FILL_SHYP = json.loads(json.dumps(_SHYP))
_FILL_SHYP["required"] = [r for r in _FILL_SHYP["required"] if r != "probability"]
COVERAGE_FILL_SCHEMA = {"type": "object", "properties": {"new_hypotheses": {"type": "array", "items": _FILL_SHYP}},
                        "required": ["new_hypotheses"]}


_STESTS = {"type": "array", "items": {"type": "object", "properties": {
    "witness": {"type": "string"}, "time": {"type": ["string", "null"]}, "would_say": {"type": "string"}},
    "required": ["witness", "time", "would_say"]}}


def set_hyp_tests(flag: bool) -> None:
    """RunConfig.hyp_tests: switch the prompts and the structured-hypothesis schemas (shared dicts) on or off."""
    global HYP_TESTS
    HYP_TESTS = bool(flag)
    for sch in (_SHYP, _FILL_SHYP, _NEW_SHYP):
        req = [r for r in sch["required"] if r != "tests"]
        if HYP_TESTS:
            sch["properties"]["tests"] = _STESTS
            req.append("tests")
        else:
            sch["properties"].pop("tests", None)
        sch["required"] = req
