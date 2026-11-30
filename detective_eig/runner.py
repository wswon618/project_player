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

import json
import os
import time
from dataclasses import asdict, dataclass

from . import prompts as P
from .data import Case
from .eig import bayes_reference, compute_eig, entropy, normalize
from .llm import ChatBackend, LLMSystemError, parse_json, single
from .policy import POLICY2_SCHEMA, policy2_prompt, verify_policy
from .validate import (canon_person, validate_answer_semantics, validate_ask, validate_casefile, validate_finish,
                       validate_hypotheses)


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
        self.det = case.outsider or case.characters[case.detective]
        if case.outsider is not None and cfg.script_casefile:
            raise ValueError("script_casefile needs a character script; not available in outsider mode")
        if cfg.contradiction_check and (case.outsider is not None or cfg.discussion_rounds):
            # its prompt shows only the character script and the detective's dialogue (no briefing/discussion)
            raise ValueError("contradiction_check is not supported with outsider or discussion mode yet")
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
            if not errors:
                errors = check(out)
            attempts.append({"raw": r.text, "errors": errors, "json_mode": r.json_mode,
                             "completion_tokens": r.completion_tokens})
            if not errors:
                return out, attempts
            cur_prompt = P.rewrite_prompt(prompt, r.text, errors)
        raise RunEnd("detective_output_failure", json.dumps(attempts[-1]["errors"], ensure_ascii=False))

    @staticmethod
    def _match_name(x, names: list[str]) -> str | None:
        t = " ".join(str(x or "").lower().split())
        if not t:
            return None
        for n in names:
            if n.lower() == t:
                return n
        hits = [n for n in names if t in n.lower() or n.lower() in t]
        return hits[0] if len(hits) == 1 else None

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
                                      outsider=self.case.outsider is not None, discussion=self.discussion)
            try:
                _, attempts = self._detective_call("detective:predict", prompt, P.PREDICT_SCHEMA, check)
            except RunEnd as e:
                scored.append({"i": i, **c, "ok": False, "error": e.detail, "eig_bits": None})
                continue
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
                                                 contradiction=contradiction, fixed_hypotheses=fixed, propose_k=propose_k)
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
                                validate_hypotheses(out.get("hypotheses"), errs)
                            return errs
                        errs, comp = validate_ask(out, self.npc_names)
                        parsed["comp"] = comp
                        return errs
                    return ["action: must be 'ASK' or 'FINISH'"]

                if must_finish:
                    schema = P.FINISH_SCHEMA
                elif propose_k:
                    schema = P.PROPOSE_FIXED_ACTION_SCHEMA if fixed else P.PROPOSE_ACTION_SCHEMA
                else:
                    schema = P.ASK_FIXED_ACTION_SCHEMA if fixed else P.ACTION_SCHEMA
                out, attempts = self._detective_call("detective:turn", prompt, schema, check)
                turn_no = len(self.turns) + 1
                if out["action"] == "FINISH" and self.cfg.contradiction_check and contradiction is None:
                    force_finish = True  # early FINISH: run the check first, then ask for FINISH again
                    continue
                if out["action"] == "FINISH":
                    finish = {"output": out, "attempts": attempts, "after_turns": len(self.turns),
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
                def check_update(o):
                    errs: list[str] = []
                    validate_hypotheses(o.get("hypotheses"), errs)
                    return errs

                if self.cfg.bayes_update and ref.get("status") == "ok":
                    post = ref["posterior"]
                    upd = {"hypotheses": [{"id": h["id"], "explanation": h["explanation"], "probability": post[h["id"]]}
                                          for h in out["hypotheses"] if post.get(h["id"], 0.0) > 1e-9]}
                    upd_attempts, update_mode = [], "bayes"
                else:
                    upd, upd_attempts = self._detective_call(
                        "detective:update", P.detective_update_prompt(turn=turn, ask_hypotheses=out["hypotheses"]),
                        P.UPDATE_SCHEMA, check_update)
                    update_mode = "free" if not self.cfg.bayes_update else f"free:{ref.get('status')}"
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
            if self.cfg.run_wellplay:
                from .wellplay import run_wellplay
                try:
                    summary["wellplay"] = run_wellplay(self, os.path.join(self.outdir, "wellplay.json"))
                except LLMSystemError as e:
                    summary["wellplay"] = {"error": f"system_failure:{e.kind}", "detail": e.detail}
        self._write("summary.json", summary)
        return summary
