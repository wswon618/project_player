"""Question / belief-update evaluation from finished outside-investigator runs (no LLM calls).

Reads turns.jsonl + summary.json under the given run directories and reports the metrics of
QUESTION_EVAL_METRICS.md:
  1. Bayesian question metrics: predicted EIG, realized information (KL), true-killer log-score change
  2. Filter consistency: answer surprise vs predicted answer entropy (NIS-like, no answer key),
     discrimination (log2 P(answer | true-killer hyps) / P(answer | other hyps), answer key),
     true-killer surprise vs belief entropy (NEES-like), reliability table
  3. Behaviour: who was asked, where probability flowed, duplicate questions
The answer key is used only for scoring, never by the investigator.

  python -m detective_eig.analysis.eval_metrics logs_detective/full_v1cfg_g1 logs_detective/full_v1cfg_g2 ...
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import re
import statistics as st


def _H(ps) -> float:
    return -sum(p * math.log2(p) for p in ps if p > 0)


def _is_truth(h: dict, truth: dict) -> bool:
    return all(any(k.get("victim") == v and set(k.get("suspects") or []) == tr for k in h.get("killers") or [])
               for v, tr in truth.items())


def _norm(hs: list[dict], ids=None) -> dict:
    b = {h["id"]: float(h["probability"]) for h in hs if ids is None or h["id"] in ids}
    z = sum(b.values()) or 1.0
    return {k: v / z for k, v in b.items()}


def load_games(run_dirs: list[str]) -> list[dict]:
    games = []
    for d in run_dirs:
        for s in sorted(glob.glob(os.path.join(d, "runs", "*", "summary.json"))):
            S = json.load(open(s))
            if not S.get("finish_score"):
                continue
            r = os.path.dirname(s)
            T = [json.loads(l) for l in open(os.path.join(r, "turns.jsonl"))]
            if T:
                truth = {m["victim"]: set(m["truth"]) for m in S["finish_score"]["murderer_by_victim"]}
                games.append({"S": S, "T": T, "truth": truth, "ok": bool(S["finish_score"]["murderer_all_exact"])})
    return games


def metrics(games: list[dict]) -> dict:
    eig, kl, dls, sur, ent, nees, bent, per_game, disc, disc_pts = [], [], [], [], [], [], [], [], [], []
    rel = collections.defaultdict(list)
    roles = collections.Counter()
    dls_by_role = collections.defaultdict(list)
    flow = collections.defaultdict(float)
    dup = 0
    n_q = 0
    for g in games:
        T, truth = g["T"], g["truth"]
        killers = set().union(*truth.values())
        role = {t["ask"]["target"]: t["npc"].get("role_env_only") for t in T}

        def cls(h):
            if _is_truth(h, truth):
                return "truth"
            rs = {role.get(n, "unasked") for k in h.get("killers") or [] for n in k.get("suspects") or []}
            return "innocent_liar" if "fixed_liar" in rs else ("honest" if "honest" in rs else "other")

        start = end = None
        seen = []
        for t in T:
            n_q += 1
            hyps = t["ask"]["hypotheses"]
            b = _norm(hyps)
            a = _norm(t["detective_update"]["hypotheses"], set(b))
            tid = [h["id"] for h in hyps if _is_truth(h, truth)]
            pt0 = max(sum(b[h] for h in tid), 1e-4)
            pt1 = max(sum(a.get(h, 0.0) for h in tid), 1e-4)
            eig.append(t["eig"]["eig_bits"])
            kl.append(sum(a[h] * math.log2(a[h] / b[h]) for h in a if a[h] > 0 and b.get(h, 0) > 0))
            dls.append(math.log2(pt1 / pt0))
            start = pt0 if start is None else start
            end = pt1
            r_ = role.get(t["ask"]["target"])
            roles[r_] += 1
            dls_by_role[r_].append(math.log2(pt1 / pt0))
            C = {h["id"]: cls(h) for h in hyps}
            for h in b:
                flow[C[h]] += a.get(h, 0.0) - b[h]
            # NIS-like: only answers that matched one predicted answer type exactly
            m = t.get("match") or {}
            ids = m.get("answer_ids") or []
            if m.get("status") == "exact" and len(ids) == 1:
                P = {k: x["p_answer"] for k, x in t["eig"]["per_answer"].items()}
                if P.get(ids[0], 0) > 0:
                    sur.append(-math.log2(P[ids[0]]))
                    ent.append(_H(P.values()))
            # discrimination: did the true-killer hypotheses predict the actual answer better than the others?
            if m.get("status") == "exact" and len(ids) == 1:
                L = (t.get("sim_likelihood") or {}).get("likelihood_used")
                if not L:  # stated predictions: recover P(a|h) from the per-answer posteriors
                    pa = t["eig"]["per_answer"]
                    L = {h: {k: (x["posterior"][h] * x["p_answer"] / b[h]) if x.get("posterior") and b[h] > 0 else 0.0
                             for k, x in pa.items()} for h in b}
                lt = [L[h].get(ids[0], 0.0) for h in tid if h in L]
                lo = [L[h].get(ids[0], 0.0) for h in b if h not in tid and h in L]
                if lt and lo:
                    r_ = math.log2(max(st.mean(lt), 1e-4) / max(st.mean(lo), 1e-4))
                    disc.append(r_)
                    disc_pts.append([round(st.mean(lo), 4), round(st.mean(lt), 4)])
            # NEES-like + reliability on the belief after the answer
            nees.append(-math.log2(pt1))
            bent.append(_H(a.values()))
            for h in t["detective_update"]["hypotheses"]:
                if h["id"] in a:
                    rel[min(int(a[h["id"]] * 5), 4)].append(_is_truth(h, truth))
            q = set(re.findall(r"[a-z]+", t["ask"]["question"].lower()))
            if any(p[0] == t["ask"]["target"] and len(q & p[1]) / max(1, len(q | p[1])) > 0.6 for p in seen):
                dup += 1
            seen.append((t["ask"]["target"], q))
        per_game.append(math.log2(end / start))
    n = len(eig)

    def pct(x):
        return round(100 * x / n, 1)

    return {
        "games": len(games), "correct": sum(g["ok"] for g in games), "questions": n,
        "bayes": {"predicted_eig_bits": st.mean(eig), "realized_kl_bits": st.mean(kl),
                  "truth_logscore_change_per_q": st.mean(dls),
                  "toward_truth_pct": pct(sum(x > 0.05 for x in dls)), "away_pct": pct(sum(x < -0.05 for x in dls)),
                  "per_game_truth_logscore_mean": st.mean(per_game),
                  "games_truth_gained": sum(x > 0 for x in per_game)},
        "consistency": {"answer_surprise_bits": st.mean(sur) if sur else None,
                        "predicted_answer_entropy_bits": st.mean(ent) if ent else None,
                        "exact_matched_share_pct": pct(len(sur)),
                        "discrimination_log2_ratio": st.mean(disc) if disc else None,
                        "discrimination_points_others_truth": disc_pts,
                        "discrimination_better_worse_tie": [sum(x > 0.01 for x in disc), sum(x < -0.01 for x in disc),
                                                            sum(abs(x) <= 0.01 for x in disc)],
                        "truth_surprise_bits": st.mean(nees), "belief_entropy_bits": st.mean(bent),
                        "reliability": {f"{k * 20}-{k * 20 + 20}%": {"n": len(v), "truth_pct": round(100 * sum(v) / len(v), 1)}
                                        for k, v in sorted(rel.items())}},
        "behaviour": {"asked_role_pct": {k: pct(v) for k, v in roles.items()},
                      "truth_logscore_change_by_role": {k: st.mean(v) for k, v in dls_by_role.items()},
                      "probability_flow_by_hypothesis_type": dict(flow),
                      "duplicate_question_pct": pct(dup)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    a = ap.parse_args()
    print(json.dumps(metrics(load_games(a.run_dirs)), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
