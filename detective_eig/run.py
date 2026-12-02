"""CLI: run one (variant, condition) episode.

Example (dev case only, spec 16.4):
  python -m detective_eig.run --variant LM01 --condition strategic
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict

from .data import ALL_CONDITIONS, load_case
from .llm import HFClient, VLLMClient
from .runner import RunConfig, Runner

DEV_VARIANTS = ("LM01", "LM02")  # spec 15/16.4: same source case as the design example


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--condition", required=True, choices=ALL_CONDITIONS)
    ap.add_argument("--base_url", default="http://127.0.0.1:9999/v1")
    ap.add_argument("--served_model", default="Qwen")
    ap.add_argument("--model_id", default="Qwen/Qwen2.5-32B-Instruct-AWQ", help="recorded in the run config")
    ap.add_argument("--out_root", default="logs_detective/runs")
    ap.add_argument("--budget_multiplier", type=int, default=2)
    ap.add_argument("--npc_visibility", choices=("private", "public"), default="private")
    ap.add_argument("--no_wellplay", action="store_true")
    ap.add_argument("--forbid_self_accusation", action="store_true",
                    help="experimental: treat listing the detective as a suspect in FINISH as a format error")
    ap.add_argument("--script_casefile", action="store_true",
                    help="detective first writes structured case notes from its own script (spec v2 §3)")
    ap.add_argument("--casefile_quotes", action="store_true",
                    help="with --script_casefile: case-note results and cause-of-death evidence must quote the script")
    ap.add_argument("--outsider_detective", action="store_true",
                    help="experimental: detective is an outside investigator with only the case briefing "
                         "(outsider_data/); all characters are NPCs; WellPlay uses GM.csv")
    ap.add_argument("--discussion_rounds", type=int, default=0,
                    help="experimental: PLAYER-style public discussion among the players (self-introductions + this "
                         "many open-talk rounds) before the detective's questions; the detective watches it")
    ap.add_argument("--max_tokens", type=int, default=8192, help="per-call completion limit")
    ap.add_argument("--allow_self_accusation", action="store_true",
                    help="no-op, kept for runs launched while the rule was briefly on by default (now the default)")
    ap.add_argument("--api", choices=("vllm", "hf"), default="vllm",
                    help="hf: Hugging Face Inference Providers router (needs HF_TOKEN in env or .env)")
    ap.add_argument("--hf_model", default="Qwen/Qwen3-32B:deepinfra")
    ap.add_argument("--budget_usd", type=float, default=20.0, help="hf: stop when the shared ledger reaches this")
    ap.add_argument("--ledger", default="logs_detective/hf_cost_ledger.txt", help="hf: shared cost ledger file")
    ap.add_argument("--wellplay_samples", type=int, default=5)
    ap.add_argument("--third_party_hint", action="store_true",
                    help="E8: ASK prompt advises verifying claims through a third player")
    ap.add_argument("--contradiction_check", action="store_true",
                    help="E8: separate contradiction-check call before FINISH (means/opportunity vs. lying/witnessing)")
    ap.add_argument("--eig_select_k", type=int, default=0,
                    help="propose this many candidate questions per turn and ask the one with the highest EIG (0 = off)")
    ap.add_argument("--soft_bayes", action="store_true",
                    help="with --bayes_update: graded match + virtual-evidence posterior for non-exact answers")
    ap.add_argument("--expand_cap", type=float, default=0.2)
    ap.add_argument("--finish_posterior", choices=["off", "check", "force"], default="off",
                    help="with --bayes_update: check/force the FINISH accusation against the posterior")
    ap.add_argument("--scene_facts", action="store_true",
                    help="with --outsider_detective: add the leak-audited scene findings to the briefing")
    ap.add_argument("--structured_hyps", action="store_true",
                    help="with --bayes_update and --eig_select_k: witness-perspective hypotheses with killers per victim")
    ap.add_argument("--liar_mix", type=float, default=0.0,
                    help="with --structured_hyps: weight of the innocent-story mixture for hypotheses naming the asked player as killer")
    ap.add_argument("--sim_likelihood_n", type=int, default=0,
                    help="with --structured_hyps: likelihoods from N simulated replies per hypothesis (0 = stated numbers)")
    ap.add_argument("--sim_alpha", type=float, default=1.0, help="add-alpha smoothing of simulated answer counts")
    ap.add_argument("--hyp_tests", action="store_true",
                    help="with --structured_hyps: hypotheses carry checkable predictions; questions built from them")
    ap.add_argument("--casefile_judge", choices=["per_fact", "batch_v1"], default="batch_v1")
    ap.add_argument("--question_hint", choices=["v1", "v2"], default="v1")
    ap.add_argument("--request_timeout", type=float, default=600.0, help="seconds per LLM request (vLLM client)")
    ap.add_argument("--max_rewrites", type=int, default=1, help="format rewrites allowed per detective call")
    ap.add_argument("--casefile_update", action="store_true",
                    help="with --structured_hyps: update by judging each stated fact under each hypothesis")
    ap.add_argument("--obs_all_players", action="store_true",
                    help="with --structured_hyps: each hypothesis's observations must cover every player")
    ap.add_argument("--bayes_update", action="store_true",
                    help="carry hypotheses in code; after an exactly matched answer use the Bayes posterior")
    ap.add_argument("--suspect_probe", action="store_true",
                    help="E8: measurement-only P(killer) per player after every turn (probes.jsonl)")
    ap.add_argument("--allow_non_dev", action="store_true",
                    help="required to run anything other than the dev variants (validation runs are on hold)")
    a = ap.parse_args()
    if a.variant not in DEV_VARIANTS and not a.allow_non_dev:
        raise SystemExit(f"{a.variant} is not a dev variant {DEV_VARIANTS}; validation runs are on hold (spec 16.4)")

    case = load_case(a.variant, a.condition, outsider=a.outsider_detective, scene_facts=a.scene_facts)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = ("_outsider" if a.outsider_detective else "") + (f"_disc{a.discussion_rounds}" if a.discussion_rounds else "")
    outdir = os.path.join(a.out_root, f"{a.variant}_{a.condition}{tag}_{stamp}")
    os.makedirs(outdir, exist_ok=True)
    cfg = RunConfig(budget_multiplier=a.budget_multiplier, npc_visibility=a.npc_visibility,
                    run_wellplay=not a.no_wellplay, model=a.model_id,
                    forbid_self_accusation=a.forbid_self_accusation, script_casefile=a.script_casefile, casefile_quotes=a.casefile_quotes,
                    discussion_rounds=a.discussion_rounds, max_tokens=a.max_tokens,
                    third_party_hint=a.third_party_hint, contradiction_check=a.contradiction_check,
                    suspect_probe=a.suspect_probe, eig_select_k=a.eig_select_k, bayes_update=a.bayes_update, soft_bayes=a.soft_bayes,
                    expand_cap=a.expand_cap, finish_posterior=a.finish_posterior, structured_hyps=a.structured_hyps,
                    liar_mix=a.liar_mix, obs_all_players=a.obs_all_players,
                    sim_likelihood_n=a.sim_likelihood_n, sim_alpha=a.sim_alpha,
                    casefile_update=a.casefile_update, max_rewrites=a.max_rewrites,
                    casefile_judge=a.casefile_judge, question_hint=a.question_hint, hyp_tests=a.hyp_tests,
                    wellplay_samples=a.wellplay_samples)
    if a.api == "hf":
        cfg.model = a.hf_model
    with open(os.path.join(outdir, "case.json"), "w", encoding="utf-8") as f:
        json.dump({"variant": a.variant, "condition": a.condition, "detective": case.detective,
                   "outsider_detective": a.outsider_detective, "scene_facts": a.scene_facts,
                   "outsider_brief": case.outsider.acts[0] if case.outsider else None,
                   "npcs": case.npcs, "transform_log": case.transform_log, "config": asdict(cfg)},
                  f, ensure_ascii=False, indent=1)
    if a.api == "hf":
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("HF_TOKEN not set (env or .env)")
        backend = HFClient(a.hf_model, os.path.join(outdir, "llm_calls.jsonl"), token, a.ledger, a.budget_usd)
    else:
        backend = VLLMClient(a.base_url, a.served_model, os.path.join(outdir, "llm_calls.jsonl"), timeout=a.request_timeout)
    summary = Runner(case, cfg, backend, outdir).run()
    print(json.dumps({k: summary[k] for k in ("end_reason", "questions_used", "budget", "llm_calls", "elapsed_s")},
                     ensure_ascii=False))
    print("outdir:", outdir)


if __name__ == "__main__":
    main()
