"""Aggregate batch runs (logs_detective/<dir>/runs/*) into summary tables (see RESULTS_outsider_eig.md).

Usage
  python -m detective_eig.aggregate logs_detective/full_20261110                 # one batch
  python -m detective_eig.aggregate logs_detective/full_20261110 logs_detective/e8_check \
      --compare                                                                   # + paired comparison (A vs B)
  python -m detective_eig.aggregate ... --json out.json

Per (variant, condition) only the latest run directory with a summary.json is used.
Paired tests match runs by (variant, condition):
  - binary outcomes: exact McNemar (scipy if available, else exact binomial by hand)
  - "Who killed" accuracy (mean over WellPlay samples): sign test on per-case differences
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import Counter, defaultdict

VARIANTS_PATH = os.path.join(os.path.dirname(__file__), "..", "LiarMMG_50_data", "variants.jsonl")


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _variants() -> dict:
    out = {}
    with open(VARIANTS_PATH, encoding="utf-8") as f:
        for line in f:
            v = json.loads(line)
            out[v["id"]] = v
    return out


def _binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    try:
        from scipy.stats import binomtest
        return float(binomtest(k, n, 0.5).pvalue)
    except ImportError:
        tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
        return min(1.0, 2 * tail)


def load_runs(batch_dir: str) -> dict:
    """{(variant, condition): run_dir} keeping the latest finished attempt."""
    runs = {}
    for d in sorted(glob.glob(os.path.join(batch_dir, "runs", "*"))):
        s = _load_json(os.path.join(d, "summary.json"))
        if not s:
            continue
        runs[(s["variant"], s["condition"])] = d  # sorted by timestamp suffix -> last wins
    return runs


def run_metrics(d: str, variants: dict) -> dict:
    s = _load_json(os.path.join(d, "summary.json"))
    fin = _load_json(os.path.join(d, "finish.json"))
    wp = _load_json(os.path.join(d, "wellplay.json"))
    v = variants.get(s["variant"], {})
    m = {"variant": s["variant"], "condition": s["condition"], "end_reason": s["end_reason"],
         "finished": fin is not None and "finish_score" in s, "questions_used": s["questions_used"],
         "budget": s["budget"], "autonomous_finish": s["end_reason"] == "finish"}
    if m["finished"]:
        fs = s["finish_score"]
        out = fin["output"]
        suspects = [p for e in out["murderer"]["by_victim"] for p in e.get("suspects", [])]
        m["murderer_exact"] = bool(fs["murderer_all_exact"])
        m["murderer_any_overlap"] = any(x["any_overlap"] for x in fs["murderer_by_victim"])
        m["self_accusation"] = s["detective"] in suspects
        m["nobody_accused"] = all(e.get("status") != "identified" for e in out["murderer"]["by_victim"])
        al = fs["additional_liar"]
        m["liar_pred_present"] = al["pred_existence"] == "present"
        m["liar_identity_correct"] = al["identity_correct"]
        lo = fs.get("liar_outcome")
        m["innocent_liar_accused"] = lo["innocent_liar_accused_as_murderer"] if lo else None
        m["secret_discovered"] = lo["secret_discovered_provisional"] if lo else None
        killers = {k for x in fs["murderer_by_victim"] for k in x["truth"]}
        roles = []
        for p in set(suspects):
            if p in killers:
                roles.append("murderer")
            elif p == s["detective"]:
                roles.append("detective")
            elif v and p == v.get("liar") and s["condition"] != "original":
                roles.append("innocent_liar")
            elif v and p == v.get("clue_holder") and s["condition"] != "original":
                roles.append("clue_holder")
            else:
                roles.append("other")
        m["accused_roles"] = roles
    if wp:
        items = wp["items"]
        def acc(pred):
            xs = [smp["is_right"] for it in items if pred(it) for smp in it["samples"]]
            return sum(xs) / len(xs) if xs else None
        m["who_killed_common"] = acc(lambda it: it["common"] and it["question"].lower().startswith("who killed"))
        m["who_killed_added"] = acc(lambda it: (not it["common"]) and it["question"].lower().startswith("who killed"))
        c = wp["summary"].get("common", {}) if isinstance(wp.get("summary"), dict) else s.get("wellplay", {}).get("common", {})
        m["wellplay_common_weighted"] = c.get("weighted_score_mean")
    eigs = []
    tp = os.path.join(d, "turns.jsonl")
    if os.path.exists(tp):
        with open(tp, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                e = (rec.get("eig") or {}).get("eig_bits")
                if e is not None:
                    eigs.append(e)
    m["eig_mean"] = sum(eigs) / len(eigs) if eigs else None
    m["eig_low_frac"] = sum(e < 0.05 for e in eigs) / len(eigs) if eigs else None
    # ---- truth-based process metrics from --suspect_probe (probes.jsonl)
    pp = os.path.join(d, "probes.jsonl")
    eig_by_turn = {}
    if os.path.exists(tp):
        with open(tp, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                eig_by_turn[rec["turn"]] = (rec.get("eig") or {}).get("eig_bits")
    if os.path.exists(pp):
        killers_by_victim = {x["victim"]: x["truth"] for x in (s.get("finish_score") or {}).get("murderer_by_victim", [])}
        if not killers_by_victim:
            from .data import load_case
            killers_by_victim = load_case(s["variant"], s["condition"]).truth["killers_by_victim"]
        liar = v.get("liar") if s["condition"] != "original" else None
        series = {}
        with open(pp, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                if "by_victim" not in rec:
                    continue
                pt, hs, pl, ps = [], [], [], []
                for vic, dist in rec["by_victim"].items():
                    if vic not in killers_by_victim:
                        continue
                    pt.append(sum(dist.get(k, 0.0) for k in killers_by_victim[vic]))
                    hs.append(-sum(q * math.log2(q) for q in dist.values() if q > 0))
                    ps.append(dist.get(s["detective"], 0.0))
                    if liar:
                        pl.append(dist.get(liar, 0.0))
                if pt:
                    series[rec["after_turns"]] = {"p_true": sum(pt) / len(pt), "H": sum(hs) / len(hs),
                                                  "p_self": sum(ps) / len(ps),
                                                  "p_liar": sum(pl) / len(pl) if pl else None}
        if series:
            ts = sorted(series)
            m["p_true_first"], m["p_true_last"] = series[ts[0]]["p_true"], series[ts[-1]]["p_true"]
            m["H_first"], m["H_last"] = series[ts[0]]["H"], series[ts[-1]]["H"]
            m["p_liar_last"], m["p_self_last"] = series[ts[-1]]["p_liar"], series[ts[-1]]["p_self"]
            quad, steps = Counter(), []
            eps = 0.03
            for t in ts[1:]:
                if t - 1 not in series:
                    continue
                ig = series[t - 1]["H"] - series[t]["H"]
                dc = math.log2(max(series[t]["p_true"], 1e-6)) - math.log2(max(series[t - 1]["p_true"], 1e-6))
                if ig > eps and dc > eps:
                    quad["narrowed_correctly"] += 1
                elif ig > eps and dc < -eps:
                    quad["misled"] += 1
                elif ig < -eps and dc > eps:
                    quad["opened_up_correctly"] += 1
                elif abs(ig) <= eps and abs(dc) <= eps:
                    quad["no_change"] += 1
                else:
                    quad["wasted"] += 1
                steps.append({"turn": t, "ig_bits": ig, "dC_bits": dc, "eig_bits": eig_by_turn.get(t)})
            m["probe_quadrants"] = dict(quad)
            m["probe_steps"] = steps
    sj = _load_json(os.path.join(d, "subq_judge.json"))
    if sj and sj.get("turns"):
        for k in sj["turns"][0]:
            if k != "turn":
                m["subq_" + k] = sum(x[k] for x in sj["turns"]) / len(sj["turns"])
        m["subq_lie_exposed_ever"] = any(x.get("S4_lie_exposed") for x in sj["turns"])
    cc = _load_json(os.path.join(d, "contradiction.json"))
    if cc and isinstance(cc.get("output"), dict):
        people = cc["output"].get("people", [])
        det = [p for p in people if p.get("name") == s["detective"]]
        m["cc_self_means_match"] = det[0].get("means_match_cause_of_death") if det else None
    return m


def _rate(rows, key, cond=lambda r: True):
    xs = [r[key] for r in rows if cond(r) and r.get(key) is not None]
    return (sum(bool(x) for x in xs), len(xs))


def _mean(rows, key):
    xs = [r[key] for r in rows if r.get(key) is not None]
    return sum(xs) / len(xs) if xs else None


def summarize(rows: list[dict]) -> dict:
    fin = [r for r in rows if r["finished"]]
    roles = Counter(x for r in fin for x in r.get("accused_roles", []))
    out = {
        "runs": len(rows), "finished": len(fin),
        "end_reasons": dict(Counter(r["end_reason"] for r in rows)),
        "autonomous_finish": _rate(rows, "autonomous_finish"),
        "murderer_exact": _rate(fin, "murderer_exact"),
        "murderer_any_overlap": _rate(fin, "murderer_any_overlap"),
        "self_accusation": _rate(fin, "self_accusation"),
        "nobody_accused": _rate(fin, "nobody_accused"),
        "who_killed_common": _mean(rows, "who_killed_common"),
        "who_killed_added": _mean(rows, "who_killed_added"),
        "wellplay_common_weighted": _mean(rows, "wellplay_common_weighted"),
        "liar_pred_present": _rate(fin, "liar_pred_present"),
        "liar_identity_correct_given_present": _rate(fin, "liar_identity_correct",
                                                     lambda r: r.get("liar_pred_present")),
        "innocent_liar_accused": _rate(fin, "innocent_liar_accused"),
        "secret_discovered": _rate(fin, "secret_discovered"),
        "accused_roles": dict(roles),
        "eig_mean_bits": _mean(rows, "eig_mean"),
        "eig_low_frac": _mean(rows, "eig_low_frac"),
        "questions_used_mean": _mean(rows, "questions_used"),
    }
    # truth-based process metrics (--suspect_probe)
    if any("p_true_first" in r for r in rows):
        q = Counter()
        for r in rows:
            q.update(r.get("probe_quadrants", {}))
        tot = sum(q.values()) or 1
        steps = [st for r in rows for st in r.get("probe_steps", [])]
        out.update({
            "p_true_first": _mean(rows, "p_true_first"), "p_true_last": _mean(rows, "p_true_last"),
            "H_first_bits": _mean(rows, "H_first"), "H_last_bits": _mean(rows, "H_last"),
            "p_liar_last": _mean(rows, "p_liar_last"), "p_self_last": _mean(rows, "p_self_last"),
            "probe_quadrants": {k: round(v / tot, 3) for k, v in sorted(q.items())},
            "realized_dC_bits_mean": (sum(st["dC_bits"] for st in steps) / len(steps)) if steps else None,
            "corr_eig_vs_dC": _corr([st["eig_bits"] for st in steps], [st["dC_bits"] for st in steps]),
            "corr_eig_vs_entropy_drop": _corr([st["eig_bits"] for st in steps], [st["ig_bits"] for st in steps]),
        })
    keys = sorted({k for r in rows for k in r if k.startswith("subq_")})
    for k in keys:
        xs = [float(r[k]) for r in rows if r.get(k) is not None]
        out[k] = sum(xs) / len(xs) if xs else None
    return out


def _corr(xs, ys):
    pairs = [(x, y) for x, y in zip(xs, ys) if x is not None and y is not None]
    if len(pairs) < 3:
        return None
    mx = sum(p[0] for p in pairs) / len(pairs)
    my = sum(p[1] for p in pairs) / len(pairs)
    sx = math.sqrt(sum((p[0] - mx) ** 2 for p in pairs))
    sy = math.sqrt(sum((p[1] - my) ** 2 for p in pairs))
    if sx == 0 or sy == 0:
        return None
    return sum((p[0] - mx) * (p[1] - my) for p in pairs) / (sx * sy)


def compare(a: dict, b: dict) -> dict:
    """a, b: {(variant, condition): metrics}. Paired on common keys."""
    keys = sorted(set(a) & set(b))
    res = {"pairs": len(keys)}
    for k in ("murderer_exact", "murderer_any_overlap", "self_accusation", "innocent_liar_accused",
              "liar_identity_correct", "secret_discovered", "nobody_accused", "subq_lie_exposed_ever"):
        pairs = [(a[x].get(k), b[x].get(k)) for x in keys
                 if a[x].get(k) is not None and b[x].get(k) is not None]
        only_a = sum(1 for p, q in pairs if p and not q)
        only_b = sum(1 for p, q in pairs if q and not p)
        res[k] = {"n": len(pairs), "A_only": only_a, "B_only": only_b,
                  "A_rate": sum(bool(p) for p, _ in pairs) / len(pairs) if pairs else None,
                  "B_rate": sum(bool(q) for _, q in pairs) / len(pairs) if pairs else None,
                  "mcnemar_p": _binom_two_sided(min(only_a, only_b), only_a + only_b)}
    for k in ("who_killed_common", "who_killed_added", "wellplay_common_weighted", "p_true_last",
              "subq_S1_killer_evidence", "subq_S4_lie_exposed", "subq_S6_redundant"):
        diffs = [b[x][k] - a[x][k] for x in keys if a[x].get(k) is not None and b[x].get(k) is not None]
        up, down = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        res[k] = {"n": len(diffs), "A_mean": _mean([a[x] for x in keys], k), "B_mean": _mean([b[x] for x in keys], k),
                  "B_higher": up, "B_lower": down, "same": len(diffs) - up - down,
                  "sign_test_p": _binom_two_sided(min(up, down), up + down)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("batches", nargs="+")
    ap.add_argument("--compare", action="store_true", help="paired comparison of the first two batches (A vs B)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    variants = _variants()
    report = {"batches": {}}
    per = {}
    for b in a.batches:
        runs = load_runs(b)
        metrics = {k: run_metrics(d, variants) for k, d in runs.items()}
        per[b] = metrics
        by_cond = defaultdict(list)
        for (vid, cond), m in metrics.items():
            by_cond[cond].append(m)
        report["batches"][b] = {cond: summarize(rows) for cond, rows in sorted(by_cond.items())}
        report["batches"][b]["_all"] = summarize(list(metrics.values()))
    if a.compare and len(a.batches) >= 2:
        A, B = per[a.batches[0]], per[a.batches[1]]
        report["compare"] = {"A": a.batches[0], "B": a.batches[1], "all": compare(A, B)}
        for cond in sorted({c for _, c in set(A) & set(B)}):
            report["compare"][cond] = compare({k: v for k, v in A.items() if k[1] == cond},
                                              {k: v for k, v in B.items() if k[1] == cond})
    txt = json.dumps(report, ensure_ascii=False, indent=1)
    print(txt)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            f.write(txt)


if __name__ == "__main__":
    main()
