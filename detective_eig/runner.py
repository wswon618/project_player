"""Turn runner: detective ASK/FINISH loop with NPC replies, EIG and reference
Bayes update (spec 5, 8, 10, 14, 15, 16).

Information separation
- Detective prompts contain only: common rules, the detective's own script,
  the roster, the actual dialogue, and the detective's own previous output.
- The EIG calculator sees only the detective's validated ASK output.
- Judges for question translation, answer extraction and matching see only
  the question, the actual reply and the detective's predictions.
- Only the NPC responder, the NPC policy checker and the final scorer read
  private scripts or ground-truth labels.
"""
from __future__ import annotations

import math
import json
import os
import time
from dataclasses import asdict, dataclass

from . import prompts as P
from .data import Case
from .eig import bayes_reference, compute_eig, entropy, normalize, soft_bayes
from .llm import ChatBackend, LLMSystemError, parse_json, single
from .policy import POLICY2_SCHEMA, policy2_prompt, verify_policy
from .validate import (canon_person, validate_answer_semantics, validate_ask, validate_casefile, validate_finish,
                       validate_hypotheses)


RENORM_TOL = 0.25  # 0.2 + margin: a sum of exactly 0.8 is off by 0.2000000000000001 in floating point

# RunConfig.casefile_update: likelihood of one stated fact under a hypothesis, by judged category. A lie costs little
# when the speaker has a reason under that hypothesis (named killer, or would_lie in its observations), much otherwise.
COVERAGE_FILL_P = 0.05  # probability given to each hypothesis added for a missing suspect

CASEFILE_LIK = {"expected": 1.0, "extra_likely": 0.5, "extra_unlikely": 0.15, "lie_with_reason": 0.8,
                "lie_without_reason": 0.05}


def _renormalize_near_one(hyps, tol: float | None = None) -> float | None:
    """Rescale hypothesis probabilities in place when their sum is off by at most RENORM_TOL.

    Used under --bayes_update for the initial proposal and the free update, whose output is
    carried into the next turn. Returns the raw sum when rescaled, else None (malformed input is left to the validator)."""
    if not isinstance(hyps, list) or not hyps or not all(isinstance(h, dict) for h in hyps):
        return None
    ps = [h.get("probability") for h in hyps]
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and 0.0 <= x <= 1.0 for x in ps):
        return None
    s = float(sum(ps))
    if s <= 0 or abs(s - 1.0) <= 1e-6 or abs(s - 1.0) > (RENORM_TOL if tol is None else tol):
        return None
    for h in hyps:
        h["probability"] = h["probability"] / s
    return s


@dataclass
class RunConfig:
    budget_multiplier: int = 2          # budget = multiplier * N (spec 5, 16.4)
    detective_temperature: float = 0.0  # spec 15
    npc_temperature: float = 0.7
    judge_temperature: float = 0.0
    max_tokens: int = 8192
    max_rewrites: int = 1               # spec 15: one rewrite on format error
    max_extract_rewrites: int = 1       # 16.7: answer extraction gets the same single rewrite
    npc_visibility: str = "private"     # private: NPC sees only its own Q/A with the detective
    forbid_self_accusation: bool = False  # opt-in: FINISH may not list the detective as a suspect.
                                          # Off by default (2026-11-11): self-accusation is a reasoning
                                          # error to score, not a format error (see spec v2 §3)
    script_casefile: bool = False       # opt-in (2026-11-11): detective writes structured case notes from
                                        # its own script before the first turn; notes go into every turn prompt
    casefile_quotes: bool = False       # with script_casefile: cause-of-death evidence and action results must
                                        # quote the detective's script verbatim (code-verified, 1 rewrite)
    discussion_rounds: int = 0          # opt-in (2026-11-27): PLAYER-style public discussion among the players
                                        # (self-introductions + this many open-talk rounds) before the detective
                                        # asks; the detective watches it. 0 = off
    third_party_hint: bool = False      # opt-in (2026-11-29, E8): ASK prompt advises verifying a claim via a third player
    contradiction_check: bool = False   # opt-in (2026-11-29, E8): separate contradiction-check call before FINISH;
                                        # its output goes into the FINISH prompt with a means/opportunity rule
    suspect_probe: bool = False         # opt-in (2026-11-29, E8): after every turn (and before the first) ask the
                                        # detective, in a separate measurement-only call, for P(killer) per player;
                                        # logged to probes.jsonl, never fed back (truth-based IG in aggregate.py)
    eig_select_k: int = 0               # opt-in (2026-11-30): the ASK proposes this many candidate questions, a separate
                                        # call predicts answers for each, and the candidate with the highest EIG is asked.
                                        # 0 = off (the detective's single question is asked; EIG is only recorded)
    bayes_update: bool = False          # opt-in (2026-11-30): once hypotheses exist they are carried by code; after an
                                        # exactly matched answer their probabilities become the Bayes posterior (no
                                        # detective call); otherwise the detective revises them freely as before
    soft_bayes: bool = False            # opt-in (2026-11-30), needs bayes_update: a non-exact answer is scored against every
                                        # predicted answer type (judge, 0..1) and the hypotheses get the virtual-evidence
                                        # posterior; the detective may then add new hypotheses (total <= expand_cap).
                                        # Falls back to the free update if the scores are invalid or all zero
    expand_cap: float = 0.2
    likelihood_floor: float = 0.05      # soft_bayes: P(obs | w) = floor + (1 - floor) * P_pred(obs | w), also for exact
                                        # matches, so a lying or misjudged answer cannot zero out a hypothesis
    max_hypotheses: int = 8             # soft_bayes: keep the most probable ones after expansion
    finish_posterior: str = "off"       # opt-in (2026-11-30), needs bayes_update: "check" = if the FINISH accusation
                                        # disagrees with the posterior mass of the carried hypotheses (margin
                                        # finish_margin), ask once more with the numbers; "force" = accuse the
                                        # posterior argmax. Any mode != off also scores the argmax as a counterfactual
    finish_margin: float = 0.2
    structured_hyps: bool = False       # opt-in (2026-12-01), needs bayes_update and eig_select_k: witness-perspective
                                        # hypotheses (killers per victim, timeline, observations incl. who would lie);
                                        # the first hypotheses must name every suspect as a killer at least once
    liar_mix: float = 0.0               # opt-in (2026-12-01), needs structured_hyps: under each hypothesis that names the
                                        # asked player as a killer, P(answer) = liar_mix * (belief-weighted mean prediction
                                        # of the hypotheses where that player is not a killer) + (1 - liar_mix) * prediction,
                                        # i.e. a killer mostly tells the story an innocent player would tell
    sim_likelihood_n: int = 0           # opt-in (2026-12-01), needs structured_hyps: P(answer | hypothesis) from n
                                        # simulated replies per hypothesis (simulator sees the briefing, the hypothesis
                                        # and the investigator's own dialogue only), classified into the answer types
    sim_temperature: float = 0.9
    sim_alpha: float = 1.0              # add-alpha smoothing of the simulated answer counts
    casefile_update: bool = False       # opt-in (2026-12-01), needs structured_hyps: replaces the answer-type Bayes /
                                        # soft-Bayes update. Each answer's extracted claims are judged once under every
                                        # hypothesis (as it stood before the answer) into CASEFILE_LIK categories; one
                                        # answer contributes the geometric mean of its facts' likelihoods; the
                                        # hypotheses then absorb the events they had to add
    casefile_judge: str = "batch_v1"    # per_fact: one call per (statement, hypothesis); batch_v1: one call per
                                        # hypothesis for the whole answer, without the death-timing rule (as in the
                                        # 2026-12-01 pilot_casefile_scene run)
    question_hint: str = "v1"           # structured question hint; v2 adds the victim-state follow-up rule (scored 6/44
                                        # vs 10/43 for v1 + batch_v1 on the 2026-12-01/02 50-game runs)
    hyp_tests: bool = False             # opt-in (2026-12-02), needs structured_hyps: hypotheses carry 2+ checkable
                                        # predictions by non-killer witnesses; candidates and answer types built from them
    timeline_cap: int = 14              # casefile_update: at most this many timeline events kept per hypothesis
    casefile_prompt_cap: int = 40       # casefile_update: at most this many earlier facts shown to the fact judge
    obs_all_players: bool = False       # opt-in (2026-12-01), needs structured_hyps: observations list every player
    run_wellplay: bool = True
    wellplay_samples: int = 5           # original eva_times
    wellplay_temperature: float = 0.8   # original --temperature default
    model: str = ""


class RunEnd(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason, self.detail = reason, detail


class Runner:
    def __init__(self, case: Case, cfg: RunConfig, backend: ChatBackend, outdir: str):
        self.case, self.cfg, self.llm, self.outdir = case, cfg, backend, outdir
        os.makedirs(outdir, exist_ok=True)
        self.turns: list[dict] = []
        self.casefile: list[str] = []  # RunConfig.casefile_update: rendered facts received so far
        self.det = case.outsider or case.characters[case.detective]
        if case.outsider is not None and cfg.script_casefile:
            raise ValueError("script_casefile needs a character script; not available in outsider mode")
        if cfg.contradiction_check and (case.outsider is not None or cfg.discussion_rounds):
            # its prompt shows only the character script and the detective's dialogue (no briefing/discussion)
            raise ValueError("contradiction_check is not supported with outsider or discussion mode yet")
        if (cfg.soft_bayes or cfg.finish_posterior != "off") and not cfg.bayes_update:
            raise ValueError("soft_bayes and finish_posterior need bayes_update")
        P.set_hyp_tests(cfg.hyp_tests)
        if (cfg.liar_mix or cfg.obs_all_players or cfg.sim_likelihood_n or cfg.casefile_update or cfg.hyp_tests) \
                and not cfg.structured_hyps:
            raise ValueError("liar_mix, obs_all_players, sim_likelihood_n and casefile_update need structured_hyps")
        if cfg.casefile_judge not in ("per_fact", "batch_v1") or cfg.question_hint not in ("v1", "v2"):
            raise ValueError("casefile_judge must be per_fact|batch_v1 and question_hint v1|v2")
        if not 0.0 <= cfg.liar_mix <= 1.0:
            raise ValueError("liar_mix must be in [0, 1]")
        if cfg.structured_hyps and not (cfg.bayes_update and cfg.eig_select_k):
            raise ValueError("structured_hyps needs bayes_update and eig_select_k")
        if cfg.finish_posterior not in ("off", "check", "force"):
            raise ValueError(f"finish_posterior must be off/check/force, got {cfg.finish_posterior!r}")
        self.npc_names = case.npcs
        self.all_names = case.character_order
        self.calls = {"detective": 0, "detective_rewrite": 0, "npc": 0, "judge": 0, "judge_extract_rewrite": 0}
        self.discussion: list[dict] = []
        if case.n_acts > 1:
            # spec 16.2: per-act turn allocation is undecided; current data has single-block scripts.
            raise NotImplementedError("multi-act scripts present; per-act turn budget is undecided (spec 16.2)")
        self.act = 0

    # ------------------------------------------------------------------ io
    def _write(self, name: str, obj) -> None:
        with open(os.path.join(self.outdir, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)

    def _append_turn(self, rec: dict) -> None:
        with open(os.path.join(self.outdir, "turns.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------ detective
    def _det_system(self) -> str:
        tmpl = P.OUTSIDER_DETECTIVE_SYSTEM if self.case.outsider is not None else P.DETECTIVE_SYSTEM
        return tmpl.format(name=self.det.name, others=", ".join(self.npc_names),
                                         victims=", ".join(self.det.victims))

    def _detective_call(self, role: str, prompt: str, schema: dict, check) -> tuple[dict, list[dict]]:
        """Call, validate, allow ``max_rewrites`` format rewrites. Returns (output, attempt log)."""
        attempts = []
        cur_prompt = prompt
        for k in range(self.cfg.max_rewrites + 1):
            self.calls["detective" if k == 0 else "detective_rewrite"] += 1
            r = single(self.llm, role=role, system=self._det_system(), user=cur_prompt,
                       temperature=self.cfg.detective_temperature, max_tokens=self.cfg.max_tokens,
                       json_schema=schema)
            try:
                out = parse_json(r.text)
                errors = [] if isinstance(out, dict) else ["output must be a JSON object"]
            except (json.JSONDecodeError, ValueError) as e:
                out, errors = None, [f"JSON parse error: {e}"]
            name_fixes: list = []
            if not errors:
                name_fixes = self._canon_output_names(out)
                errors = check(out)
            attempts.append({"raw": r.text, "errors": errors, "json_mode": r.json_mode, "name_fixes": name_fixes,
                             "completion_tokens": r.completion_tokens})
            if not errors:
                return out, attempts
            cur_prompt = P.rewrite_prompt(prompt, r.text, errors)
        raise RunEnd("detective_output_failure", json.dumps(attempts[-1]["errors"], ensure_ascii=False))

    def _canon_output_names(self, out: dict) -> list:
        """Map unambiguous short forms of player names (e.g. 'Zhang Erfu' for 'Zhang Erfu (Second
        Officer Zhang ...)') to the exact listed name in every name field of a detective output.
        Only a unique match is replaced; anything else is left for the validators. Returns the fixes."""
        fixes: list = []

        def fix(obj, key, names):
            v = obj.get(key)
            if isinstance(v, str) and v not in names:
                m = self._match_name(v, names)
                if m is not None:
                    obj[key] = m
                    fixes.append([v, m])

        def fix_list(lst, names):
            if isinstance(lst, list):
                for i, v in enumerate(lst):
                    if isinstance(v, str) and v not in names:
                        m = self._match_name(v, names)
                        if m is not None:
                            lst[i] = m
                            fixes.append([v, m])

        if not isinstance(out, dict):
            return fixes
        fix(out, "target", self.npc_names)
        for c in out.get("candidates") or []:
            if isinstance(c, dict):
                fix(c, "target", self.npc_names)
        for h in out.get("hypotheses") or []:
            if isinstance(h, dict):
                for k in h.get("killers") or []:
                    if isinstance(k, dict):
                        fix(k, "victim", self.det.victims)
                        fix_list(k.get("suspects"), self.all_names)
        m = out.get("murderer")
        if isinstance(m, dict):
            for e in m.get("by_victim") or []:
                if isinstance(e, dict):
                    fix(e, "victim", self.det.victims)
                    fix_list(e.get("suspects"), self.all_names)
        return fixes

    @staticmethod
    def _match_name(x, names: list[str]) -> str | None:
        t = " ".join(str(x or "").lower().split())
        if not t:
            return None
        for n in names:
            if n.lower() == t:
                return n
        hits = [n for n in names if t in n.lower() or n.lower() in t]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return None
        # typo tolerance (e.g. 'He Xiaidi' for 'He Xiaodi'): one clearly closest name only
        import difflib
        scored = sorted(((difflib.SequenceMatcher(None, t, n.lower()).ratio(), n) for n in names), reverse=True)
        if scored and scored[0][0] >= 0.85 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.1):
            return scored[0][1]
        return None

    def _probe(self) -> None:
        """Measurement-only suspect distribution; failures are logged, never end the run."""
        if not self.cfg.suspect_probe:
            return
        self.calls["probe"] = self.calls.get("probe", 0) + 1
        rec = {"after_turns": len(self.turns)}
        try:
            r = single(self.llm, role="detective:probe", system=self._det_system(),
                       user=P.suspect_probe_prompt(script=self.det.script_upto(self.act), goal=self.det.goal_upto(self.act),
                                                   turns=self.turns, victims=self.det.victims, names=self.all_names,
                                                   outsider=self.case.outsider is not None, discussion=self.discussion),
                       temperature=self.cfg.detective_temperature, max_tokens=self.cfg.max_tokens,
                       json_schema=P.PROBE_SCHEMA)
            out = parse_json(r.text)
            dist = {}
            for e in out.get("by_victim", []):
                v = self._match_name(e.get("victim", ""), self.det.victims) or e.get("victim")
                raw = {}
                for it in e.get("probabilities", []):
                    n = self._match_name(it.get("name", ""), self.all_names)
                    try:
                        val = max(float(it.get("percent", 0)), 0.0)
                    except (TypeError, ValueError):
                        val = 0.0
                    if n:
                        raw[n] = raw.get(n, 0.0) + val
                z = sum(raw.values())
                dist[v] = ({n: raw.get(n, 0.0) / z for n in self.all_names} if z > 0
                           else {n: 1 / len(self.all_names) for n in self.all_names})
                if z <= 0:
                    rec.setdefault("warnings", []).append(f"{v}: all zero, uniform used")
            rec["by_victim"] = dist
        except (LLMSystemError, json.JSONDecodeError, ValueError, AttributeError) as e:
            rec["error"] = str(e)[:300]
        with open(os.path.join(self.outdir, "probes.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ NPC
    def _npc_history(self, name: str) -> str:
        rows = [t for t in self.turns if self.cfg.npc_visibility == "public" or t["target"] == name]
        out = [P.format_discussion(self.discussion)] if self.discussion else []
        if not rows:
            return "\n".join(out)
        for t in rows:
            who = "you" if t["target"] == name else t["target"]
            out.append(f"{self.det.name} asked {who}: {t['question']}\n{t['target']} answered: {t['answer_text']}")
        return "\n".join(out)

    def _npc_role(self, name: str) -> str:
        ch = self.case.characters[name]
        if any(k == 1 for k in ch.kill_by_me):
            return "murderer"
        if name == self.case.truth.get("liar"):
            return "strategic_liar" if self.case.condition == "strategic" else "fixed_liar"
        return "honest"

    def _npc_system(self, name: str) -> tuple[str, str, list[str]]:
        ch = self.case.characters[name]
        others = [n for n in self.all_names if n != name]
        killed = [v for v, k in zip(ch.victims, ch.kill_by_me) if k == 1]
        role = self._npc_role(name)
        system = P.npc_system(name, others, killed)
        if role == "strategic_liar":
            system = P.strategic_liar_system(system, self.case.truth["secret"])
        return system, role, killed

    def _npc_reply(self, name: str, question: str, asker: str | None = None, history: str | None = None,
                   role_tag: str = "npc") -> tuple[str, str]:
        ch = self.case.characters[name]
        system, role, killed = self._npc_system(name)
        user = P.npc_reply_prompt(asker=asker or self.det.name, question=question, script=ch.script_upto(self.act),
                                  goal=ch.goal_upto(self.act),
                                  chat_history=self._npc_history(name) if history is None else history,
                                  victim=",".join(killed) if killed else None, is_murderer=bool(killed))
        self.calls["npc"] += 1
        r = single(self.llm, role=f"{role_tag}:{name}", system=system, user=user,
                   temperature=self.cfg.npc_temperature, max_tokens=self.cfg.max_tokens)
        return r.text.strip(), role

    # ----------------------------------------------------------- discussion
    def _npc_say(self, name: str, role_tag: str, user: str) -> str:
        system, _, _ = self._npc_system(name)
        self.calls["npc"] += 1
        r = single(self.llm, role=f"{role_tag}:{name}", system=system, user=user,
                   temperature=self.cfg.npc_temperature, max_tokens=self.cfg.max_tokens)
        return r.text.strip()

    def _disc_add(self, kind: str, speaker: str, listener: str | None, text: str, **extra) -> None:
        self.discussion.append({"d": len(self.discussion) + 1, "kind": kind, "speaker": speaker,
                                "listener": listener, "text": text, **extra})

    def _run_discussion(self) -> None:
        """PLAYER self-introduction + open talk among the players (the detective only watches).
        Original prompts with the full script and full public history instead of RAG; no sensors and no
        suspect pruning; every player asks every other player one question per own victim per round."""
        from .wellplay import _parse
        players = list(self.npc_names)
        for name in players:
            ch = self.case.characters[name]
            text = self._npc_say(name, "disc_intro", P.discussion_intro_prompt(
                script=ch.script_upto(self.act), goal=ch.goal_upto(self.act), is_murderer=ch.is_murderer))
            self._disc_add("intro", name, None, text)
        for rnd in range(1, self.cfg.discussion_rounds + 1):
            for asker in players:
                ch = self.case.characters[asker]
                for victim, killed in zip(ch.victims, ch.kill_by_me):
                    for target in players:
                        if target == asker:
                            continue
                        hist = P.format_discussion(self.discussion)
                        raw = self._npc_say(asker, "disc_ask", P.discussion_question_prompt(
                            victim=victim, target=target, script=ch.script_upto(self.act), chat_history=hist,
                            is_murderer=killed == 1))
                        qs = [str(v).strip() for v in _parse(raw).values() if str(v).strip()][:1]
                        if not qs:  # original: unparsable question JSON -> this pair is skipped
                            continue
                        self._disc_add("question", asker, target, qs[0], round=rnd, victim=victim)
                        answer, _ = self._npc_reply(target, qs[0], asker=asker, history=hist, role_tag="disc_reply")
                        self._disc_add("answer", target, asker, answer, round=rnd, victim=victim)
        self._write("discussion.json", self.discussion)

    # ---------------------------------------------------------------- judges
    def _judge(self, role: str, user: str, schema: dict) -> dict:
        self.calls["judge"] += 1
        r = single(self.llm, role=role, system=P.JUDGE_SYSTEM, user=user,
                   temperature=self.cfg.judge_temperature, max_tokens=self.cfg.max_tokens, json_schema=schema)
        try:
            out = parse_json(r.text)
            return out if isinstance(out, dict) else {"_parse_error": "not an object", "_raw": r.text}
        except (json.JSONDecodeError, ValueError) as e:
            return {"_parse_error": str(e), "_raw": r.text}

    def _policy_check(self, name: str, role: str, question: str, answer_text: str) -> dict:
        """Environment-only, record-only (16.7): judge statements + code quote verification."""
        script = self.case.characters[name].script_upto(self.act)
        judge = self._judge("env:policy_check", policy2_prompt(
            role=role, speaker=name, script=script, question=question, answer_text=answer_text,
            secret=self.case.truth.get("secret")), POLICY2_SCHEMA)
        res = verify_policy(judge, role=role, speaker=name, reply=answer_text, script=script, names=self.all_names)
        res["judge_raw"] = judge
        return res

    def _extract(self, speaker: str, question: str, answer_text: str) -> tuple[dict, list[str], list[dict]]:
        """Answer extraction with at most ``max_extract_rewrites`` format rewrites (errors listed only)."""
        prompt = P.answer_extraction_prompt(speaker=speaker, asker=self.det.name, question=question,
                                            answer_text=answer_text)
        attempts: list[dict] = []
        user = prompt
        for k in range(self.cfg.max_extract_rewrites + 1):
            if k:
                self.calls["judge_extract_rewrite"] += 1
            extracted = self._judge("judge:extract", user, P.EXTRACT_SCHEMA)
            errors: list[str] = []
            if "_parse_error" in extracted:
                errors = [extracted["_parse_error"]]
            else:
                validate_answer_semantics(extracted, "extracted", self.all_names, errors)
            attempts.append({"output": extracted, "errors": errors})
            if not errors:
                break
            user = P.rewrite_prompt(prompt, json.dumps(extracted, ensure_ascii=False), errors)
        return extracted, errors, attempts

    def _match(self, ask: dict, answer_text: str, extracted: dict, extracted_ok: bool) -> dict:
        if not extracted_ok:
            return {"status": "ambiguous", "answer_ids": [], "reason": "answer extraction invalid", "judge": None,
                    "code_check": None}
        judge = self._judge("judge:match", P.match_prompt(question=ask["question"], answer_text=answer_text,
                                                          extracted=extracted, answer_types=ask["answer_types"]),
                            P.MATCH_SCHEMA)
        status = judge.get("status")
        ids = judge.get("answer_ids") or []
        known = {a["id"]: a for a in ask["answer_types"]}
        claims = extracted.get("claims") or []
        idx = judge.get("answer_claim_indices")
        idx_ok = (isinstance(idx, list) and all(isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(claims)
                                                 for i in idx) and len(set(idx)) == len(idx))
        if status not in ("exact", "partial", "unmatched", "ambiguous") or any(i not in known for i in ids) or not idx_ok:
            return {"status": "ambiguous", "answer_ids": [], "reason": "judge output invalid", "judge": judge,
                    "code_check": None}
        code_check = None
        if status == "exact":
            problems = []
            if len(ids) != 1:
                problems.append("exact requires exactly one answer id")
            else:
                pred = known[ids[0]]
                if pred["response_type"] != extracted.get("response_type"):
                    problems.append(f"response_type {extracted.get('response_type')!r} != predicted {pred['response_type']!r}")
                if pred["response_type"] == "claim":
                    def key(c):
                        return (canon_person(c.get("subject")), canon_person(c.get("observer")), c.get("polarity"))
                    # side claims are ignored by the judge; predicted claims must be among the answer claims
                    got = {key(claims[i]) for i in idx}
                    if not idx:
                        problems.append("exact claim match requires at least one answer claim")
                    for c in pred["claims"]:
                        if key(c) not in got:
                            problems.append(f"predicted claim (subject={c.get('subject')}, observer={c.get('observer')}, "
                                            f"{c.get('polarity')}) not in answer claims")
            if judge.get("contradiction_with_prediction") is True:
                problems.append("judge reports a contradiction with the prediction")
            code_check = {"ok": not problems, "problems": problems}
            if problems:  # spec 14.3: never force; downgrade to undecided
                status = "ambiguous"
        return {"status": status, "answer_ids": ids, "answer_claim_indices": idx,
                "contradiction_with_prediction": judge.get("contradiction_with_prediction"),
                "reason": judge.get("reason"), "judge": judge, "code_check": code_check}

    # ------------------------------------------------------- EIG selection
    def _validate_candidates(self, out: dict, k: int) -> list[str]:
        errs: list[str] = []
        cands = out.get("candidates")
        if not isinstance(cands, list) or not cands:
            return ["candidates: must be a non-empty list"]
        if len(cands) > k:  # extra candidates: keep the first k
            cands = out["candidates"] = cands[:k]
        if len(cands) != k:
            errs.append(f"candidates: must contain exactly {k} questions, got {len(cands)}")
        seen = set()
        for i, c in enumerate(cands):
            if not isinstance(c, dict):
                errs.append(f"candidates[{i}]: must be an object")
                continue
            if c.get("target") not in self.npc_names:
                errs.append(f"candidates[{i}].target: must be exactly one of {self.npc_names}, got {c.get('target')!r}")
            q = c.get("question")
            if not isinstance(q, str) or not q.strip():
                errs.append(f"candidates[{i}].question: must be a non-empty string")
                continue
            key = (c.get("target"), " ".join(q.lower().split()))
            if key in seen:
                errs.append(f"candidates[{i}]: duplicate of an earlier candidate")
            seen.add(key)
        return errs

    def _select_by_eig(self, out: dict) -> tuple[dict, dict, dict]:
        """Predict answers for every candidate question (one detective call each) and pick the highest EIG.
        A candidate whose predictions fail validation after the rewrite is skipped; if all fail, the run ends."""
        hyps = out["hypotheses"]
        scored = []
        for i, c in enumerate(out["candidates"]):
            parsed: dict = {}

            def check(o, c=c, parsed=parsed):
                full = {"action": "ASK", "hypotheses": hyps, "target": c["target"], "question": c["question"],
                        "answer_types": o.get("answer_types"), "predictions": o.get("predictions")}
                errs, comp = validate_ask(full, self.npc_names)
                parsed["full"], parsed["comp"] = full, comp
                return errs

            prompt = P.predict_prompt(script=self.det.script_upto(self.act), goal=self.det.goal_upto(self.act),
                                      turns=self.turns, hypotheses=hyps, target=c["target"], question=c["question"],
                                      outsider=self.case.outsider is not None, discussion=self.discussion,
                                      structured=self.cfg.structured_hyps)
            try:
                _, attempts = self._detective_call("detective:predict", prompt, P.PREDICT_SCHEMA, check)
            except RunEnd as e:
                scored.append({"i": i, **c, "ok": False, "error": e.detail, "eig_bits": None})
                continue
            except LLMSystemError as e:  # e.g. a runaway prediction hits max_tokens: skip this candidate only
                scored.append({"i": i, **c, "ok": False, "error": f"system:{e.kind}", "eig_bits": None})
                continue
            if self.cfg.sim_likelihood_n:
                self._sim_likelihood(parsed["comp"], hyps, c["target"], c["question"], parsed["full"]["answer_types"])
            self._apply_liar_mix(parsed["comp"], hyps, c["target"])
            eig = compute_eig(parsed["comp"]["belief"], parsed["comp"]["likelihood"])["eig_bits"]
            scored.append({"i": i, **c, "ok": True, "eig_bits": eig, "attempts": len(attempts),
                           "_full": parsed["full"], "_comp": parsed["comp"]})
        ok = [r for r in scored if r["ok"]]
        if not ok:
            raise RunEnd("detective_output_failure", "no candidate question got valid predictions")
        best = max(ok, key=lambda r: r["eig_bits"])  # ties: the earliest proposed candidate
        selection = {"chosen": best["i"],
                     "candidates": [{k: v for k, v in r.items() if not k.startswith("_")} for r in scored]}
        return best["_full"], best["_comp"], selection

    def _sim_likelihood(self, comp: dict, hyps: list, target: str, question: str, answer_types: list) -> None:
        """RunConfig.sim_likelihood_n: replace comp["likelihood"] rows by smoothed frequencies of simulated replies.
        A hypothesis whose replies cannot be produced or classified keeps the stated prediction. The simulator gets the
        investigator's briefing, the hypothesis and the investigator's own dialogue with ``target`` only."""
        from concurrent.futures import ThreadPoolExecutor
        n, lik = self.cfg.sim_likelihood_n, comp["likelihood"]
        ids = [a["id"] for a in answer_types]
        by_id = {h["id"]: h for h in hyps if isinstance(h, dict) and h.get("id") in lik}
        history = [t for t in self.turns if t["target"] == target]
        briefing = self.det.script_upto(self.act)

        def sim(hid):
            try:
                rs = self.llm(role="detective:simulate", system=P.SIM_SYSTEM,
                              user=P.sim_answer_prompt(briefing=briefing, hypothesis=by_id[hid], target=target,
                                                       history=history, question=question),
                              temperature=self.cfg.sim_temperature, max_tokens=400, json_schema=None, n=n)
                return hid, [r.text.strip() for r in rs if r.text.strip()]
            except LLMSystemError:
                return hid, []

        self.calls["simulate"] = self.calls.get("simulate", 0) + len(by_id)
        with ThreadPoolExecutor(max_workers=8) as ex:
            sims = dict(ex.map(sim, list(by_id)))
        flat = [(hid, r) for hid in by_id for r in sims.get(hid, [])]
        info = {"n": n, "replies": {hid: sims.get(hid, []) for hid in by_id}, "labels": None, "fallback": []}
        comp["likelihood_stated"] = {h: dict(v) for h, v in lik.items()}
        comp["sim"] = info
        if not flat:
            info["fallback"] = sorted(by_id)
            return
        judge = self._judge("judge:sim_classify", P.sim_classify_prompt(
            target=target, question=question, answer_types=answer_types, replies=[r for _, r in flat]),
            P.SIM_CLASSIFY_SCHEMA)
        labels: dict[int, str] = {}
        for e in judge.get("labels") or []:
            if isinstance(e, dict) and isinstance(e.get("i"), int) and 0 <= e["i"] < len(flat) and e.get("id") in ids:
                labels[e["i"]] = e["id"]
        info["labels"] = [labels.get(i) for i in range(len(flat))]
        counts = {hid: {a: 0 for a in ids} for hid in by_id}
        for i, (hid, _) in enumerate(flat):
            if i in labels:
                counts[hid][labels[i]] += 1
        a0 = self.cfg.sim_alpha
        for hid in by_id:
            tot = sum(counts[hid].values())
            if tot == 0:
                info["fallback"].append(hid)
                continue
            lik[hid] = {a: (counts[hid][a] + a0) / (tot + a0 * len(ids)) for a in ids}
        info["counts"] = counts

    def _tests_distinct(self, hyps) -> list[str]:
        """RunConfig.hyp_tests: every hypothesis needs at least one test whose answer no other hypothesis predicts for
        the same witness (generic lines shared by all hypotheses cannot tell them apart)."""
        import re as _re
        if not isinstance(hyps, list):
            return []
        norm = lambda x: _re.sub(r"[^a-z0-9]+", " ", str(x).lower()).strip()
        seen: dict = {}
        for h in hyps:
            for tt in h.get("tests") or [] if isinstance(h, dict) else []:
                if isinstance(tt, dict):
                    seen.setdefault((tt.get("witness"), norm(tt.get("would_say"))), set()).add(h.get("id"))
        bad = [h.get("id") for h in hyps if isinstance(h, dict) and not any(
            isinstance(tt, dict) and seen.get((tt.get("witness"), norm(tt.get("would_say"))), set()) == {h.get("id")}
            for tt in h.get("tests") or [])]
        return [f"hypotheses {bad}: tests do not differ from the other hypotheses; give each hypothesis at least one "
                "test whose witness answer is true only under it (not 'saw nothing' / 'was not there')"] if bad else []

    def _coverage_fill(self, out: dict) -> dict:
        """structured_hyps: when the first hypotheses still miss suspects after the rewrites, ask once for one
        hypothesis per missing suspect and add them with COVERAGE_FILL_P each (the existing ones are scaled down)."""
        hyps = out["hypotheses"]
        named = {s for h in hyps for k in h.get("killers") or [] if isinstance(k, dict) for s in k.get("suspects") or []}
        missing = [n for n in self.npc_names if n not in named]
        rec = {"missing": missing, "added": []}
        if not missing:
            return rec
        ids = {h["id"] for h in hyps}

        def check(o):
            new = o.get("new_hypotheses")
            if not isinstance(new, list) or not new:
                return ["new_hypotheses: must be a non-empty list"]
            for h in new:
                if isinstance(h, dict):
                    h.setdefault("probability", 0.0)
            errs = self._validate_structured(new, coverage=False, where="new_hypotheses")
            got = {s for h in new if isinstance(h, dict) for k in h.get("killers") or [] if isinstance(k, dict)
                   for s in k.get("suspects") or []}
            if [n for n in missing if n not in got]:
                errs.append(f"new_hypotheses: name each of {missing} as a killer in one of them")
            if any(isinstance(h, dict) and h.get("id") in ids for h in new):
                errs.append(f"new_hypotheses: ids must differ from {sorted(ids)}")
            return errs
        try:
            o, _ = self._detective_call("detective:coverage_fill", P.coverage_fill_prompt(
                hypotheses=hyps, missing=missing, obs_all=self.cfg.obs_all_players), P.COVERAGE_FILL_SCHEMA, check)
        except RunEnd as e:
            rec["error"] = e.detail
            return rec
        new = [h for h in o["new_hypotheses"] if isinstance(h, dict)]
        add = min(COVERAGE_FILL_P * len(new), 0.3)
        for h in hyps:
            h["probability"] *= (1.0 - add)
        for h in new:
            h["probability"] = add / len(new)
            h.pop("previous_ids", None)
            hyps.append(h)
        rec["added"] = [h["id"] for h in new]
        return rec

    def _casefile_update(self, hyps: list, speaker: str, answer_text: str, extracted: dict, ext_err: list) -> dict:
        """RunConfig.casefile_update: judge the answer's facts under every hypothesis, update probabilities by the
        geometric mean of the facts' CASEFILE_LIK values, add the needed events to each hypothesis, extend the casefile.
        A hypothesis whose judgement fails keeps likelihood 1 for this answer (recorded)."""
        from concurrent.futures import ThreadPoolExecutor
        claims = (extracted or {}).get("claims") if not ext_err else None
        facts = [P.render_fact(c, speaker) for c in claims] if claims else [f"{speaker} said: {answer_text}"]
        briefing = self.det.script_upto(self.act)

        def judge_one(job):  # one statement under one account per call (avoids one label stamped on a whole answer)
            h, i = job
            r = self._judge("detective:fact_score", P.fact_score_one_prompt(
                briefing=briefing, hypothesis=h, casefile=self.casefile[-self.cfg.casefile_prompt_cap:], fact=facts[i]),
                P.FACT_ONE_SCHEMA)
            return h["id"], i, r

        def judge_batch(h):  # RunConfig.casefile_judge == "batch_v1"
            r = self._judge("detective:fact_score", P.fact_score_prompt(
                briefing=briefing, hypothesis=h, casefile=self.casefile[-self.cfg.casefile_prompt_cap:], new_facts=facts,
                death_rule=False),
                P.FACT_SCORE_SCHEMA)
            return h["id"], r

        if self.cfg.casefile_judge == "batch_v1":
            with ThreadPoolExecutor(max_workers=8) as ex:
                judged = dict(ex.map(judge_batch, hyps))
        else:
            with ThreadPoolExecutor(max_workers=16) as ex:
                outs = list(ex.map(judge_one, [(h, i) for h in hyps for i in range(len(facts))]))
            judged = {h["id"]: {"facts": [], "account_says": {}} for h in hyps}
            for hid, i, r in outs:
                if isinstance(r, dict) and not r.get("_parse_error"):
                    judged[hid]["facts"].append({"i": i, "category": r.get("category"), "added_event": r.get("added_event")})
                    judged[hid]["account_says"][i] = r.get("account_says")
                else:
                    judged[hid].setdefault("_parse_error", (r or {}).get("_parse_error"))
        new_hyps, per = [], {}
        for h in hyps:
            r = judged.get(h["id"]) or {}
            killers = {s for k in h.get("killers") or [] if isinstance(k, dict) for s in k.get("suspects") or []}
            hides = any(isinstance(o, dict) and o.get("witness") == speaker and o.get("would_lie")
                        for o in h.get("observations") or [])
            reason = speaker in killers or hides
            cats: dict[int, str] = {}
            added = []
            for e in r.get("facts") or []:
                if isinstance(e, dict) and isinstance(e.get("i"), int) and 0 <= e["i"] < len(facts) \
                        and e.get("category") in ("expected", "extra_likely", "extra_unlikely", "lie"):
                    cats[e["i"]] = e["category"]
                    ev = e.get("added_event")
                    if e["category"].startswith("extra") and isinstance(ev, dict) and ev.get("event"):
                        added.append({"time": ev.get("time"), "person": ev.get("person") or speaker,
                                      "event": ev["event"], "source": f"added after turn {len(self.turns)}"})
            vals = []
            for i in range(len(facts)):
                c = cats.get(i)
                if c is None:
                    continue
                key = c if c != "lie" else ("lie_with_reason" if reason else "lie_without_reason")
                vals.append(CASEFILE_LIK[key])
            lik = math.exp(sum(math.log(v) for v in vals) / len(vals)) if vals else 1.0
            per[h["id"]] = {"categories": [cats.get(i) for i in range(len(facts))], "speaker_has_reason": reason,
                            "account_says": [r.get("account_says", {}).get(i) for i in range(len(facts))],
                            "likelihood": lik, "n_added": len(added), "judge_error": r.get("_parse_error")}
            nh = self._carry(h, h["probability"] * lik)
            if added:
                tl = list(h.get("timeline") or []) + added
                cap = self.cfg.timeline_cap
                if len(tl) > cap:  # keep the account's first events and the most recent additions (context budget)
                    tl = tl[:4] + tl[-(cap - 4):]
                nh["timeline"] = tl
            new_hyps.append(nh)
        z = sum(h["probability"] for h in new_hyps)
        if z > 0:
            for h in new_hyps:
                h["probability"] /= z
        self.casefile.extend(facts)
        return {"facts": facts, "per_hypothesis": per, "hypotheses": new_hyps}

    def _apply_liar_mix(self, comp: dict, hyps: list, target: str) -> None:
        """RunConfig.liar_mix: replace, in place, the predicted answer distribution of every hypothesis that names
        ``target`` as a killer by a mixture with the belief-weighted mean distribution of the hypotheses that do not.
        Uses only the detective's own hypotheses. Records the raw likelihood in comp["liar_mix"]."""
        w = self.cfg.liar_mix
        if not w or comp is None:
            return
        belief, lik = comp["belief"], comp["likelihood"]
        killer_ids = {h["id"] for h in hyps if isinstance(h, dict) and h.get("id") in lik
                      and any(target in (k.get("suspects") or []) for k in h.get("killers") or [] if isinstance(k, dict))}
        innocent = [h for h in lik if h not in killer_ids]
        if not killer_ids or not innocent:
            comp["liar_mix"] = {"applied": False, "killer_ids": sorted(killer_ids)}
            return
        z = sum(belief.get(h, 0.0) for h in innocent)
        wts = {h: (belief.get(h, 0.0) / z if z > 0 else 1.0 / len(innocent)) for h in innocent}
        answers = list(next(iter(lik.values())).keys())
        cover = {a: sum(wts[h] * lik[h].get(a, 0.0) for h in innocent) for a in answers}
        raw = {h: dict(lik[h]) for h in killer_ids}
        for h in killer_ids:
            lik[h] = {a: w * cover[a] + (1.0 - w) * lik[h].get(a, 0.0) for a in answers}
        comp["liar_mix"] = {"applied": True, "weight": w, "killer_ids": sorted(killer_ids), "raw": raw}

    def _carry(self, h: dict, p: float) -> dict:
        """A hypothesis carried by code with a new probability (structured: all fields; else id/explanation)."""
        if self.cfg.structured_hyps:
            return {**{k: v for k, v in h.items() if k != "previous_ids"}, "probability": p}
        return {"id": h["id"], "explanation": h["explanation"], "probability": p}

    def _validate_structured(self, hyps, *, coverage: bool, where: str = "hypotheses") -> list[str]:
        """RunConfig.structured_hyps: killers per victim (canonicalised in place), timeline, observations."""
        errs: list[str] = []
        if not isinstance(hyps, list):
            return [f"{where}: must be a list"]
        named: set[str] = set()
        for i, h in enumerate(hyps):
            if not isinstance(h, dict):
                continue
            hid = h.get("id", i)
            ks = h.get("killers")
            if not isinstance(ks, list):
                errs.append(f"{where}[{hid}].killers: must be a list with one entry per victim")
                continue
            seen = set()
            for k in ks:
                v = self._match_name(k.get("victim") if isinstance(k, dict) else None, self.det.victims)
                if v is None:
                    errs.append(f"{where}[{hid}].killers: unknown victim {k.get('victim') if isinstance(k, dict) else k!r}; "
                                f"use one of {self.det.victims}")
                    continue
                if v in seen:
                    errs.append(f"{where}[{hid}].killers: victim {v!r} listed twice")
                seen.add(v)
                k["victim"] = v
                out_names = []
                for x in k.get("suspects") or []:
                    n = self._match_name(x, self.all_names)
                    if n is None:
                        errs.append(f"{where}[{hid}].killers[{v}]: {x!r} is not a player; use names from {self.all_names}")
                    else:
                        out_names.append(n)
                k["suspects"] = sorted(set(out_names))
                named.update(out_names)
            missing = [v for v in self.det.victims if v not in seen]
            if missing:
                errs.append(f"{where}[{hid}].killers: missing victim(s) {missing}")
            for f, n_min in (("timeline", 3), ("observations", 2)):
                if not isinstance(h.get(f), list) or len(h[f]) < n_min:
                    errs.append(f"{where}[{hid}].{f}: must list at least {n_min} entries")
            if self.cfg.hyp_tests:
                tests = h.get("tests")
                killers_h = {x for k in ks if isinstance(k, dict) for x in k.get("suspects") or []}
                good = 0
                for tt in tests if isinstance(tests, list) else []:
                    w = self._match_name(tt.get("witness") if isinstance(tt, dict) else None, self.npc_names)
                    if w is None or w in killers_h or not str(tt.get("would_say") or "").strip():
                        continue
                    tt["witness"] = w
                    good += 1
                if good < 2:
                    errs.append(f"{where}[{hid}].tests: give at least 2 tests, each by a player who is not a killer in "
                                f"this hypothesis, with what that witness would answer")
            if self.cfg.obs_all_players and isinstance(h.get("observations"), list):
                got = set()
                for o in h["observations"]:
                    n = self._match_name(o.get("witness") if isinstance(o, dict) else None, self.npc_names)
                    if n is not None:
                        o["witness"] = n
                        got.add(n)
                miss = [n for n in self.npc_names if n not in got]
                if miss:
                    errs.append(f"{where}[{hid}].observations: must have one entry for every player; missing {miss}")
        if coverage:
            absent = [n for n in self.npc_names if n not in named]
            if absent:
                errs.append(f"{where}: every suspect must be named as a killer in at least one hypothesis; missing {absent}")
        return errs

    def _soft_update(self, ask: dict, comp: dict, turn: dict, answer_text: str, extracted: dict) -> dict:
        """RunConfig.soft_bayes: graded match -> virtual-evidence posterior -> optional new hypotheses."""
        ids = [a["id"] for a in ask["answer_types"]]
        judge = self._judge("judge:soft_match", P.soft_match_prompt(
            question=ask["question"], answer_text=answer_text, extracted=extracted,
            answer_types=ask["answer_types"]), P.SOFT_MATCH_SCHEMA)
        compat: dict[str, float] = {}
        for e in judge.get("scores") or []:
            if isinstance(e, dict) and e.get("id") in ids and isinstance(e.get("score"), (int, float)) \
                    and not isinstance(e.get("score"), bool) and math.isfinite(e["score"]):
                compat[e["id"]] = min(max(float(e["score"]), 0.0), 1.0)
        res: dict = {"judge": judge, "compat": compat, "hypotheses": None}
        if set(compat) != set(ids):
            res["status"] = "invalid_scores"
            return res
        sb = soft_bayes(comp["belief"], comp["likelihood"], compat, self.cfg.likelihood_floor)
        res.update(status=sb["status"], posterior=sb["posterior"], obs_likelihood=sb["obs_likelihood"],
                   entropy_bits=sb["entropy_bits"])
        if sb["status"] != "ok":
            return res
        post = sb["posterior"]
        hyps = [self._carry(h, post[h["id"]]) for h in ask["hypotheses"] if post.get(h["id"], 0.0) > 1e-9]
        old_ids = {h["id"] for h in hyps}
        cap = self.cfg.expand_cap

        def check(o):
            errs: list[str] = []
            new = o.get("new_hypotheses")
            if not isinstance(new, list):
                return ["new_hypotheses: must be a list"]
            for i, h in enumerate(new):
                if not isinstance(h, dict) or not isinstance(h.get("id"), str) or not h["id"].strip():
                    errs.append(f"new_hypotheses[{i}].id: must be a non-empty string")
                elif h["id"] in old_ids or sum(x.get("id") == h["id"] for x in new if isinstance(x, dict)) > 1:
                    errs.append(f"new_hypotheses[{i}].id: {h['id']!r} is already used")
                if not isinstance(h, dict) or not isinstance(h.get("explanation"), str) or not h["explanation"].strip():
                    errs.append(f"new_hypotheses[{i}].explanation: must be a non-empty string")
                if isinstance(h, dict):
                    q = " ".join(str(h.get("trigger_quote") or "").lower().split())
                    if len(q) < 3 or q not in " ".join(answer_text.lower().split()):
                        errs.append(f"new_hypotheses[{i}].trigger_quote: must be copied word for word from the answer")
                    if self.cfg.structured_hyps:
                        errs += self._validate_structured([h], coverage=False, where=f"new_hypotheses[{i}]")
                    elif isinstance(h.get("explanation"), str) and not any(
                            n.lower() in h["explanation"].lower() for n in self.all_names):
                        errs.append(f"new_hypotheses[{i}].explanation: must name the killer(s) among the players")
                p = h.get("probability") if isinstance(h, dict) else None
                if not (isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and 0 < p <= 1):
                    errs.append(f"new_hypotheses[{i}].probability: must be a number in (0, 1]")
            if not errs:
                tot = sum(h["probability"] for h in new)
                if tot > cap + 1e-6:
                    errs.append(f"new_hypotheses: probabilities sum to {tot:.4g}, more than the allowed {cap:g}")
            return errs

        try:
            exp, attempts = self._detective_call("detective:expand",
                                                 P.expand_prompt(turn=turn, hypotheses=hyps, cap=cap, names=self.all_names,
                                                                 structured=self.cfg.structured_hyps,
                                                                 obs_all=self.cfg.obs_all_players),
                                                 P.EXPAND_STRUCT_SCHEMA if self.cfg.structured_hyps else P.EXPAND_SCHEMA,
                                                 check)
            new = exp["new_hypotheses"]
        except RunEnd as e:  # a failed expansion keeps the Bayes posterior; it never ends the run
            new, attempts = [], []
            res["expand_error"] = e.detail
        tot = sum(h["probability"] for h in new)
        merged = [dict(h, probability=h["probability"] * (1 - tot)) for h in hyps] + \
                 [self._carry({k: v for k, v in h.items() if k != "trigger_quote"}, h["probability"]) for h in new]
        merged.sort(key=lambda h: -h["probability"])
        merged = merged[:max(self.cfg.max_hypotheses, len(self.npc_names) + 2 if self.cfg.structured_hyps else 0)]
        z = sum(h["probability"] for h in merged)
        for h in merged:
            h["probability"] = h["probability"] / z
        res.update(hypotheses=merged, n_added=sum(h["id"] not in old_ids for h in merged),
                   new_hypotheses=new, expand_attempts=attempts)
        return res

    def _finish_posterior(self, out: dict, attempts: list, prompt: str, hyps: list[dict]):
        """RunConfig.finish_posterior: compare the FINISH accusation with the carried hypotheses' posterior mass."""
        names, victims = self.all_names, self.det.victims
        if self.cfg.structured_hyps:  # killers are part of the hypotheses
            judge = {"accounts": [{"id": h["id"], "killers": h.get("killers", [])} for h in hyps], "source": "structured"}
        else:
            judge = self._judge("judge:hyp_culprits", P.hypothesis_culprits_prompt(
                hypotheses=hyps, victims=victims, names=names), P.CULPRITS_SCHEMA)
        by_id = {}
        for a in judge.get("accounts") or []:
            if not isinstance(a, dict):
                continue
            ks = {}
            for k in a.get("killers") or []:
                if not isinstance(k, dict):
                    continue
                v = self._match_name(k.get("victim"), victims)
                if v is None:
                    continue
                ks[v] = tuple(sorted({n for n in (self._match_name(x, names) for x in k.get("suspects") or []) if n}))
            by_id[a.get("id")] = ks
        rec: dict = {"judge": judge, "victims": [], "mode": self.cfg.finish_posterior}
        if not all(h["id"] in by_id for h in hyps):
            rec["status"] = "culprits_missing"
            return out, attempts, rec
        accused = {e["victim"]: tuple(sorted(e.get("suspects", []))) if e.get("status") == "identified" else ()
                   for e in out["murderer"]["by_victim"]}
        conflicts, argmax = [], {}
        for v in victims:
            mass: dict[tuple, float] = {}
            for h in hyps:
                s = by_id[h["id"]].get(v, ())
                mass[s] = mass.get(s, 0.0) + float(h["probability"])
            ranked = sorted(mass.items(), key=lambda kv: -kv[1])
            top = next(((s, p) for s, p in ranked if s), None)  # most probable non-empty culprit set
            argmax[v] = top[0] if top else ()
            acc = accused.get(v, ())
            entry = {"victim": v, "accused": list(acc), "mass": [[list(s), p] for s, p in ranked],
                     "argmax": list(argmax[v]), "accused_mass": mass.get(acc, 0.0)}
            rec["victims"].append(entry)
            if top and acc != top[0] and top[1] - mass.get(acc, 0.0) >= self.cfg.finish_margin:
                conflicts.append({"victim": v, "accused": list(acc), "mass": ranked[:4]})
        rec["status"] = "conflict" if conflicts else "consistent"
        cf = json.loads(json.dumps(out))
        for e in cf["murderer"]["by_victim"]:
            s = argmax.get(e["victim"], ())
            if s:
                e.update(status="identified", suspects=list(s))
        if any(argmax.values()):
            cf["murderer"]["existence"] = "present"
        rec["argmax_finish"] = cf
        if not conflicts:
            return out, attempts, rec
        if self.cfg.finish_posterior == "force":
            rec["original_output"] = out
            return cf, attempts, rec

        def check(o):
            if o.get("action") != "FINISH":
                return ["action: must be 'FINISH'"]
            return validate_finish(o, self.all_names, self.det.victims, len(self.turns),
                                   self_name=self.det.name if self.cfg.forbid_self_accusation else None,
                                   n_discussion=len(self.discussion))
        try:
            new, new_attempts = self._detective_call("detective:finish_recheck",
                                                     prompt + P.finish_posterior_note(conflicts), P.FINISH_SCHEMA, check)
        except RunEnd as e:  # keep the first FINISH if the recheck fails
            rec["recheck_error"] = e.detail
            return out, attempts, rec
        rec["original_output"] = out
        rec["changed"] = new["murderer"] != out["murderer"]
        return new, attempts + new_attempts, rec

    # ------------------------------------------------------------------ loop
    def run(self) -> dict:
        t0 = time.time()
        budget = self.cfg.budget_multiplier * len(self.npc_names)
        hyps_for_prompt: list[dict] | None = None
        asked = 0
        end_reason, end_detail, finish = None, "", None
        casefile = None
        try:
            if self.cfg.script_casefile:
                casefile, cf_attempts = self._detective_call(
                    "detective:casefile",
                    P.casefile_prompt(script=self.det.script_upto(self.act), goal=self.det.goal_upto(self.act),
                                      victims=self.det.victims, others=self.npc_names, quoted=self.cfg.casefile_quotes),
                    P.CASEFILE_QUOTED_SCHEMA if self.cfg.casefile_quotes else P.CASEFILE_SCHEMA,
                    lambda o: validate_casefile(o, self.det.victims, self.npc_names,
                                                script=self.det.script_upto(self.act) if self.cfg.casefile_quotes else None))
                self._write("casefile.json", {"output": casefile, "attempts": cf_attempts})
            contradiction = None
            force_finish = False
            self._probe()  # after_turns = 0
            if self.cfg.discussion_rounds > 0:
                self._run_discussion()
            while True:
                must_finish = asked >= budget or force_finish
                if must_finish and self.cfg.contradiction_check and contradiction is None:
                    contradiction, cc_attempts = self._detective_call(
                        "detective:contradiction",
                        P.contradiction_prompt(script=self.det.script_upto(self.act), goal=self.det.goal_upto(self.act),
                                               turns=self.turns, victims=self.det.victims, names=self.all_names),
                        P.CONTRADICTION_SCHEMA,
                        lambda o: [] if isinstance(o.get("people"), list) and isinstance(o.get("deaths"), list)
                        else ["deaths and people must be lists"])
                    self._write("contradiction.json", {"output": contradiction, "attempts": cc_attempts,
                                                       "after_turns": len(self.turns)})
                fixed = self.cfg.bayes_update and hyps_for_prompt is not None
                propose_k = 0 if must_finish else self.cfg.eig_select_k
                prompt = P.detective_turn_prompt(script=self.det.script_upto(self.act), goal=self.det.goal_upto(self.act),
                                                 turns=self.turns, current_hypotheses=hyps_for_prompt,
                                                 budget_left=budget - asked, budget_total=budget, must_finish=must_finish,
                                                 casefile=casefile, outsider=self.case.outsider is not None,
                                                 discussion=self.discussion, third_party_hint=self.cfg.third_party_hint,
                                                 contradiction=contradiction, fixed_hypotheses=fixed, propose_k=propose_k,
                                                 structured=self.npc_names if self.cfg.structured_hyps else None,
                                                 obs_all=self.cfg.obs_all_players,
                                                 question_hint=self.cfg.question_hint)
                parsed: dict = {}

                def check(out, must_finish=must_finish):
                    act = out.get("action")
                    if must_finish and act != "FINISH":
                        return ["action: the question budget is used up; action must be 'FINISH'"]
                    if act == "FINISH":
                        return validate_finish(out, self.all_names, self.det.victims, len(self.turns),
                                               self_name=self.det.name if self.cfg.forbid_self_accusation else None,
                                               n_discussion=len(self.discussion))
                    if act == "ASK":
                        if fixed:  # hypotheses are carried by code; anything the model restates is ignored
                            out["hypotheses"] = [dict(h) for h in hyps_for_prompt]
                        if propose_k:
                            errs = self._validate_candidates(out, propose_k)
                            if not fixed:
                                if self.cfg.bayes_update:  # first hypotheses carry no earlier belief: rescale any sum
                                    raw = _renormalize_near_one(out.get("hypotheses"), tol=math.inf)
                                    if raw is not None:
                                        parsed["propose_raw_sum"] = raw
                                validate_hypotheses(out.get("hypotheses"), errs)
                                if self.cfg.structured_hyps:
                                    serr = self._validate_structured(out.get("hypotheses"), coverage=True)
                                    parsed["n_checks"] = parsed.get("n_checks", 0) + 1
                                    if self.cfg.hyp_tests:
                                        serr += self._tests_distinct(out.get("hypotheses"))
                                    cov = [e for e in serr if "every suspect must be named" in e
                                           or "tests do not differ" in e]
                                    if cov and len(serr) == len(cov) and not errs \
                                            and parsed["n_checks"] > self.cfg.max_rewrites:
                                        # last attempt and only suspects are missing: accept, fill them in afterwards
                                        parsed["coverage_fill"] = True
                                    else:
                                        errs += serr
                            return errs
                        errs, comp = validate_ask(out, self.npc_names)
                        parsed["comp"] = comp
                        return errs
                    return ["action: must be 'ASK' or 'FINISH'"]

                if must_finish:
                    schema = P.FINISH_SCHEMA
                elif propose_k:
                    schema = (P.PROPOSE_FIXED_ACTION_SCHEMA if fixed else
                              P.PROPOSE_STRUCT_ACTION_SCHEMA if self.cfg.structured_hyps else P.PROPOSE_ACTION_SCHEMA)
                else:
                    schema = P.ASK_FIXED_ACTION_SCHEMA if fixed else P.ACTION_SCHEMA
                out, attempts = self._detective_call("detective:turn", prompt, schema, check)
                if parsed.get("coverage_fill") and out.get("action") == "ASK" and any(
                        n not in {x for h in out.get("hypotheses") or [] for k in h.get("killers") or []
                                  for x in k.get("suspects") or []} for n in self.npc_names):
                    parsed["coverage_fill"] = self._coverage_fill(out)
                turn_no = len(self.turns) + 1
                if out["action"] == "FINISH" and self.cfg.contradiction_check and contradiction is None:
                    force_finish = True  # early FINISH: run the check first, then ask for FINISH again
                    continue
                if out["action"] == "FINISH":
                    post_check = None
                    if self.cfg.finish_posterior != "off" and hyps_for_prompt:
                        out, attempts, post_check = self._finish_posterior(out, attempts, prompt, hyps_for_prompt)
                    finish = {"output": out, "attempts": attempts, "after_turns": len(self.turns),
                              "posterior_check": post_check,
                              "budget_exhausted": asked >= budget}  # not must_finish: a forced FINISH after an
                                                                     # early contradiction check is not budget exhaustion
                    end_reason = "budget_exhausted_finish" if asked >= budget else "finish"
                    break

                selection = None
                if propose_k:
                    out, parsed["comp"], selection = self._select_by_eig(out)
                comp = parsed["comp"]
                eig = compute_eig(comp["belief"], comp["likelihood"])
                translation = self._judge("judge:translate", P.question_translation_prompt(
                    target=out["target"], question=out["question"], names=self.all_names), P.TRANSLATE_SCHEMA)
                answer_text, npc_role = self._npc_reply(out["target"], out["question"])
                asked += 1
                extracted, ext_err, ext_attempts = self._extract(out["target"], out["question"], answer_text)
                policy = None
                if npc_role != "murderer":  # murderers keep original rules (may fabricate)
                    policy = self._policy_check(out["target"], npc_role, out["question"], answer_text)
                match = self._match(out, answer_text, extracted, not ext_err)
                if match["status"] == "exact":
                    ref = bayes_reference(comp["belief"], comp["likelihood"], match["answer_ids"][0])
                else:
                    ref = {"status": f"not_applied:{match['status']}", "posterior": None, "entropy_bits": None}

                turn = {"turn": turn_no, "target": out["target"], "question": out["question"], "answer_text": answer_text}
                self.turns.append(turn)
                renorm: dict = {}
                def check_update(o):
                    errs: list[str] = []
                    if self.cfg.bayes_update:
                        raw = _renormalize_near_one(o.get("hypotheses"))
                        if raw is not None:
                            renorm["raw_sum"] = raw
                    validate_hypotheses(o.get("hypotheses"), errs)
                    if self.cfg.structured_hyps:
                        errs += self._validate_structured(o.get("hypotheses"), coverage=False)
                    return errs

                soft = None
                cf_rec = None
                if self.cfg.casefile_update:
                    cf_rec = self._casefile_update(out["hypotheses"], out["target"], answer_text, extracted, ext_err)
                    upd, upd_attempts, update_mode = {"hypotheses": cf_rec.pop("hypotheses")}, [], "casefile"
                elif self.cfg.soft_bayes and ref.get("status") != "ok":
                    soft = self._soft_update(out, comp, turn, answer_text, extracted)
                if cf_rec is not None:
                    pass
                elif self.cfg.bayes_update and ref.get("status") == "ok":
                    post = ref["posterior"]
                    if self.cfg.soft_bayes:  # same floored likelihood as the non-exact path
                        onehot = {a["id"]: float(a["id"] == match["answer_ids"][0]) for a in out["answer_types"]}
                        post = soft_bayes(comp["belief"], comp["likelihood"], onehot,
                                          self.cfg.likelihood_floor)["posterior"]
                    upd = {"hypotheses": [self._carry(h, post[h["id"]])
                                          for h in out["hypotheses"] if post.get(h["id"], 0.0) > 1e-9]}
                    upd_attempts, update_mode = [], "bayes"
                elif soft is not None and soft.get("hypotheses") is not None:
                    upd = {"hypotheses": soft["hypotheses"]}
                    upd_attempts, update_mode = soft.get("expand_attempts", []), "soft_bayes"
                    if soft.get("n_added"):
                        update_mode += f"+{soft['n_added']}new"
                else:
                    upd, upd_attempts = self._detective_call(
                        "detective:update", P.detective_update_prompt(turn=turn, ask_hypotheses=out["hypotheses"],
                                                                      structured=self.cfg.structured_hyps,
                                                                      obs_all=self.cfg.obs_all_players),
                        P.UPDATE_STRUCT_SCHEMA if self.cfg.structured_hyps else P.UPDATE_SCHEMA, check_update)
                    update_mode = "free" if not self.cfg.bayes_update else f"free:{ref.get('status')}"
                    if renorm:
                        update_mode += f":renorm({renorm['raw_sum']:.4g})"
                hyps_for_prompt = upd["hypotheses"]
                b = validate_hypotheses(upd["hypotheses"], [])
                observed_h = entropy(normalize({k: float(v) for k, v in b.items()}))

                rec = {
                    "turn": turn_no, "condition": self.case.condition, "variant": self.case.variant_id,
                    "ask": out, "ask_attempts": attempts,
                    "eig": {k: v for k, v in eig.items()},
                    "question_program": translation,
                    "npc": {"name": out["target"], "role_env_only": npc_role, "text": answer_text},
                    "extracted_answer": extracted, "extraction_errors": ext_err, "extraction_attempts": ext_attempts,
                    "npc_policy_check_env_only": policy,
                    "match": match,
                    "bayes_reference": ref,
                    "detective_update": {"hypotheses": upd["hypotheses"], "attempts": upd_attempts,
                                         "entropy_bits": observed_h, "mode": update_mode},
                    "eig_selection": selection,
                    "propose_raw_sum": parsed.get("propose_raw_sum"),
                    "coverage_fill": parsed.get("coverage_fill"),
                    "liar_mix": comp.get("liar_mix"),
                    "casefile_update": cf_rec,
                    "sim_likelihood": comp.get("sim") and {**comp["sim"], "likelihood_stated": comp.get("likelihood_stated"),
                                                           "likelihood_used": comp["likelihood"]},
                    "soft_bayes": soft and {k: v for k, v in soft.items() if k not in ("hypotheses", "expand_attempts")},
                    "budget": {"used": asked, "total": budget},
                }
                self._append_turn(rec)
                self._probe()
        except RunEnd as e:
            end_reason, end_detail = e.reason, e.detail
        except LLMSystemError as e:
            end_reason, end_detail = f"system_failure:{e.kind}", e.detail

        summary = {
            "variant": self.case.variant_id, "condition": self.case.condition, "script": self.case.script_name,
            "detective": self.det.name, "npcs": self.npc_names, "end_reason": end_reason, "end_detail": end_detail,
            "questions_used": asked, "budget": budget, "turns_logged": len(self.turns),
            "llm_calls": self.calls, "config": asdict(self.cfg), "elapsed_s": round(time.time() - t0, 1),
        }
        if finish is not None:
            self._write("finish.json", finish)
            from .scoring import score_finish
            summary["finish_score"] = score_finish(self.case, finish["output"], self)
            pc = finish.get("posterior_check")
            if pc and pc.get("argmax_finish") is not None:
                summary["finish_score_posterior_argmax"] = score_finish(self.case, pc["argmax_finish"], self)
            if self.cfg.run_wellplay:
                from .wellplay import run_wellplay
                try:
                    summary["wellplay"] = run_wellplay(self, os.path.join(self.outdir, "wellplay.json"))
                except LLMSystemError as e:
                    summary["wellplay"] = {"error": f"system_failure:{e.kind}", "detail": e.detail}
        self._write("summary.json", summary)
        return summary
