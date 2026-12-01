"""Case loading for the three experimental conditions (spec 16.1, 16.4).

Conditions
----------
- ``fixed``:     LiarMMG variant as shipped. The liar's script keeps the fixed
                 cover-story instruction.
- ``strategic``: LiarMMG variant with only the fixed cover-story instruction
                 sentence (and the matching goal suffix) removed. The secret
                 itself stays in the script; the strategic policy is supplied
                 by a separate prompt (npc.py).
- ``noclue``:    (opt-in, E8) ``fixed`` but the clue holder's "[Something else you
                 noticed]" block is removed: the lie can no longer be exposed by a witness.
- ``original``:  No additional liar. Built from the variant by removing the two
                 blocks LiarMMG inserted ("[Personal secret ...]" in the liar's
                 script, "[Something else you noticed]" in the clue holder's
                 script) and the goal suffix. This equals the original
                 ``english/`` script except where LiarMMG documented a source
                 fix (``source_fixes``: original files that leaked other
                 characters' scripts). ``original_equivalence`` reports this.

Ground-truth labels are kept in ``Case.truth`` and must only be read by the
environment (NPC responder, final scorer), never by the detective or the EIG
calculator.
"""
from __future__ import annotations

import csv
import json
import os
import re
from dataclasses import dataclass, field

PLAYER_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIARMMG_ROOT = os.path.join(PLAYER_ROOT, "LiarMMG_50_data")
ENGLISH_ROOT = os.path.join(PLAYER_ROOT, "english")
OUTSIDER_ROOT = os.path.join(PLAYER_ROOT, "outsider_data")
OUTSIDER_NAME = "Investigator"  # experimental outside detective (not a character in the story)

CONDITIONS = ("original", "fixed", "strategic")   # default batch conditions (unchanged)
EXTRA_CONDITIONS = ("noclue",)                     # opt-in (2026-11-29, E8): fixed liar, clue block removed
ALL_CONDITIONS = CONDITIONS + EXTRA_CONDITIONS

SECRET_HEADER = "[Personal secret - NOT related to the murder]"
CLUE_HEADER = "[Something else you noticed]"
GOAL_SUFFIX = " Keep your personal secret hidden by sticking to your cover story."
FIXED_LIE_RE = re.compile(
    r' ?So you have decided to lie about it\. If anyone asks you about it, or about where you were '
    r'and what you did at that time, say: "(?P<lie>.*?)" Keep this story consistent for the whole game '
    r'and never admit the truth, even under pressure\. Apart from this one matter, answer honestly as '
    r'the rules require\.',
    re.S,
)


class DataContractError(RuntimeError):
    """Raised when the data does not match the template this loader relies on."""


@dataclass
class Character:
    name: str
    acts: list[str]            # per-act script blocks (cumulative reveal: acts[:n+1])
    acts_goal: list[str]
    victims: list[str]
    kill_by_me: list[int]
    is_murderer: bool
    final_goal: str = ""

    def script_upto(self, act: int) -> str:
        return "\n".join(self.acts[: act + 1])

    def goal_upto(self, act: int) -> str:
        return "\n".join(self.acts_goal[: act + 1])


@dataclass
class Case:
    variant_id: str
    condition: str
    script_name: str
    characters: dict[str, Character]
    character_order: list[str]
    detective: str
    eval_rows: list[dict]               # WellPlay rows for the detective (condition-specific)
    eval_common_questions: set[tuple]   # full-row signatures present in both original and variant CSVs
    truth: dict = field(default_factory=dict)  # environment-only labels
    transform_log: list[dict] = field(default_factory=list)
    outsider: Character | None = None   # set in outside-investigator mode: briefing as the "script"
    brief_answered_questions: set[str] = field(default_factory=set)  # GM questions the briefing answers

    @property
    def npcs(self) -> list[str]:
        if self.outsider is not None:
            return list(self.character_order)
        return [n for n in self.character_order if n != self.detective]

    @property
    def n_acts(self) -> int:
        return max(len(c.acts) for c in self.characters.values())


def _read_json(path: str):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _read_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_variants() -> list[dict]:
    with open(os.path.join(LIARMMG_ROOT, "variants.jsonl"), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def get_variant(variant_id: str) -> dict:
    for row in load_variants():
        if row["id"] == variant_id:
            return row
    raise KeyError(f"unknown variant id {variant_id!r}")


EVAL_FIELDS = ("value", "type", "question", "a", "b", "c", "d", "e", "truth")


def row_signature(row: dict) -> tuple:
    return tuple((row.get(k) or "").strip() for k in EVAL_FIELDS)


def _as_list(x) -> list:
    if isinstance(x, list):
        return x
    if x in (None, ""):
        return []
    return [x]


def _strip_block(script: str, header: str) -> tuple[str, str | None]:
    """Remove a LiarMMG-inserted block that starts with ``\\n\\n<header>\\n``."""
    marker = "\n\n" + header + "\n"
    i = script.find(marker)
    if i < 0:
        return script, None
    j = script.find("\n\n", i + len(marker))
    end = len(script) if j < 0 else j
    return script[:i] + script[end:], script[i:end]


def strategic_script(script: str, expected_lie: str) -> tuple[str, str]:
    """Remove exactly the fixed cover-story instruction sentence. Fail closed."""
    matches = list(FIXED_LIE_RE.finditer(script))
    if len(matches) != 1:
        raise DataContractError(f"expected 1 fixed-lie instruction, found {len(matches)}")
    m = matches[0]
    if m.group("lie") != expected_lie:
        raise DataContractError("fixed-lie text differs from variants.jsonl 'lie'")
    return script[: m.start()] + script[m.end():], m.group(0)


def _strip_goal_suffix(goals: list[str]) -> tuple[list[str], int]:
    out, n = [], 0
    for g in goals:
        if g.endswith(GOAL_SUFFIX):
            out.append(g[: -len(GOAL_SUFFIX)])
            n += 1
        else:
            out.append(g)
    return out, n


def outsider_brief_text(brief: dict, scene_facts: bool = False) -> str:
    chars = "\n".join(f"- {c['name']}: {c['public_role']}" for c in brief["characters"])
    scene = (f"Scene findings (what was observed when the body was found and established by examining it; "
             f"not a conclusion about who did it):\n{brief['scene_facts']}\n") if scene_facts else ""
    return (f"Case briefing (given to you as the outside investigator)\n"
            f"Setting: {brief['setting']}\n"
            f"Victim: {brief['victim_profile']}\n"
            f"What happened: {brief['discovery']}\n"
            + scene +
            f"People you can question:\n{chars}")


def load_outsider_brief(script_name: str) -> dict:
    path = os.path.join(OUTSIDER_ROOT, script_name + ".json")
    if not os.path.exists(path):
        raise DataContractError(f"no outside-investigator briefing for {script_name!r} ({path})")
    return _read_json(path)


def load_case(variant_id: str, condition: str, outsider: bool = False, scene_facts: bool = False) -> Case:
    """``scene_facts`` (outsider only, opt-in 2026-12-01): the briefing also gets the witness-perspective scene
    findings (outsider_data/<script>.json "scene_facts"; leak-audited in outsider_data/leak_audit.json)."""
    if scene_facts and not outsider:
        raise ValueError("scene_facts is only for the outside investigator")
    if condition not in ALL_CONDITIONS:
        raise ValueError(f"condition must be one of {ALL_CONDITIONS}")
    meta = get_variant(variant_id)
    vdir = os.path.join(LIARMMG_ROOT, meta["folder"])
    info = _read_json(os.path.join(vdir, "json", "script_info.json"))
    order = list(info["character_name"])
    liar, clue_holder = meta["liar"], meta["clue_holder"]
    transform_log: list[dict] = []

    chars: dict[str, Character] = {}
    for name in order:
        raw = _read_json(os.path.join(vdir, "json", name + ".json"))
        acts = [s for s in _as_list(raw["script"])]
        goals = [g for g in _as_list(raw["acts_goal"])]
        if condition in ("strategic", "original") and name == liar:
            if len(acts) != 1:
                raise DataContractError(f"{variant_id}/{name}: liar script has {len(acts)} acts")
            if condition == "strategic":
                acts[0], removed = strategic_script(acts[0], meta["lie"])
                transform_log.append({"character": name, "removed": removed})
            else:
                acts[0], removed = _strip_block(acts[0], SECRET_HEADER)
                if removed is None:
                    raise DataContractError(f"{variant_id}/{name}: secret block not found")
                transform_log.append({"character": name, "removed": removed})
            goals, n = _strip_goal_suffix(goals)
            if n != 1:
                raise DataContractError(f"{variant_id}/{name}: goal suffix count {n}")
            transform_log.append({"character": name, "removed_goal_suffix": GOAL_SUFFIX})
        if condition in ("original", "noclue") and name == clue_holder:
            acts[0], removed = _strip_block(acts[0], CLUE_HEADER)
            if removed is None:
                raise DataContractError(f"{variant_id}/{name}: clue block not found")
            transform_log.append({"character": name, "removed": removed})
        chars[name] = Character(
            name=name,
            acts=acts,
            acts_goal=goals,
            victims=list(_as_list(raw["victims"])),
            kill_by_me=[int(k) for k in _as_list(raw["kill_by_me"])],
            is_murderer=int(raw.get("is_murderer", 0)) == 1,
            final_goal=raw.get("final_goal") or "",
        )

    detective = meta["test_agent"]
    outsider_char, brief_answered = None, set()
    if outsider:
        brief = load_outsider_brief(meta["script"])
        if variant_id not in brief.get("variants", []):
            raise DataContractError(f"{variant_id}: briefing for {meta['script']!r} was not checked for this variant")
        if sorted(c["name"] for c in brief["characters"]) != sorted(order):
            raise DataContractError(f"{variant_id}: briefing characters do not match script_info")
        for c in chars.values():
            if sorted(c.victims) != sorted(brief["victims"]):
                raise DataContractError(f"{variant_id}: briefing victims differ from {c.name}'s victims")
        if OUTSIDER_NAME in chars:
            raise DataContractError(f"{variant_id}: a character is named {OUTSIDER_NAME!r}")
        detective = OUTSIDER_NAME
        outsider_char = Character(
            name=OUTSIDER_NAME, acts=[outsider_brief_text(brief, scene_facts)],
            acts_goal=["Find out who killed " + ", ".join(brief["victims"]) + "."],
            victims=list(brief["victims"]), kill_by_me=[0] * len(brief["victims"]), is_murderer=False)
        brief_answered = set(brief.get("gm_questions_answered_by_brief", []))
        if scene_facts:
            if not brief.get("scene_facts"):
                raise DataContractError(f"{variant_id}: no scene_facts in the briefing for {meta['script']!r}")
            brief_answered |= set(brief.get("gm_questions_answered_by_scene_facts", []))
    eval_name = "GM" if outsider else detective
    variant_csv = _read_csv(os.path.join(vdir, "final_result", eval_name + ".csv"))
    orig_csv = _read_csv(os.path.join(ENGLISH_ROOT, meta["script"], "final_result", eval_name + ".csv"))
    # A row is "common" only if question, options, truth, type and value are all identical:
    # LiarMMG re-asks e.g. "Who killed X?" with value 'd' and different options.
    common = {row_signature(r) for r in variant_csv} & {row_signature(r) for r in orig_csv}
    eval_rows = orig_csv if condition == "original" else variant_csv

    # victim -> murderers, from every character's kill_by_me (environment truth)
    killers: dict[str, list[str]] = {}
    for c in chars.values():
        for v, k in zip(c.victims, c.kill_by_me):
            killers.setdefault(v, [])
            if k == 1:
                killers[v].append(c.name)
    truth = {
        "killers_by_victim": killers,
        "all_murderers": meta["all_murderers"],
        "additional_liar_present": condition != "original",
        "liar": liar if condition != "original" else None,
        "secret": meta["secret"] if condition != "original" else None,
        "lie": meta["lie"] if condition != "original" else None,
        "lie_topic": meta["lie_topic"] if condition != "original" else None,
        "clue_holder": clue_holder if condition != "original" else None,
        "clue_removed": condition in ("original", "noclue"),
    }
    return Case(
        variant_id=variant_id,
        condition=condition,
        script_name=meta["script"],
        characters=chars,
        character_order=order,
        detective=detective,
        eval_rows=eval_rows,
        eval_common_questions=common,
        truth=truth,
        transform_log=transform_log,
        outsider=outsider_char,
        brief_answered_questions=brief_answered,
    )


def original_equivalence(variant_id: str) -> dict:
    """Compare the reconstructed original condition with english/ (diagnostic only)."""
    meta = get_variant(variant_id)
    case = load_case(variant_id, "original")
    out = {}
    for name, ch in case.characters.items():
        raw = _read_json(os.path.join(ENGLISH_ROOT, meta["script"], "json", name + ".json"))
        same_script = _as_list(raw["script"]) == ch.acts
        same_goal = _as_list(raw["acts_goal"]) == ch.acts_goal
        out[name] = {"script_equal": same_script, "goal_equal": same_goal}
    out["_source_fixes"] = meta.get("source_fixes", [])
    return out
