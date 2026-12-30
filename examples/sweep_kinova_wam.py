"""Sweep the TABULAR agents on the deep study's Kinova whack-a-mole.

    python -m examples.sweep_kinova_wam --seeds 30 --jobs 12 --out results/kinova_wam

Answers one question: on the SAME environment, does the deep sweep beat a
tabular agent? The observed state space is only 2^6 * 6 = 384, so a table is a
serious baseline here, not a straw man.

PROTOCOL MATCHED TO THE DEEP SWEEP, because a comparison is only as good as its
budget and its metric:

  training budget   240,000 simulated SECONDS of env_info time -- the deep
                    study's `n_steps`, which is a time budget on this env, not a
                    decision count (its tau is seconds).
  evaluation        greedy (epsilon = 0), episodes capped at 300 simulated
                    seconds -- the deep `eval_max_seconds` -- and the reported
                    number is MOLES HIT PER EPISODE, which is what the deep
                    curves plot. Directly comparable to R-SMART/SMART/S-SMART
                    151.2, PPO 132.9, APO 129.5.
  seeds             30, as in the deep study.

HP GRID. The tabular agents' knobs are not the deep ones, so the grid is theirs:
learning rate and exploration rate are shared by all five, rho learning rate by
the four rate-based agents, and the discount factor belongs to Q-learning alone
(it is the only discounted agent). Champion = best MEAN eval over seeds, the
same rule the deep study uses (never the best single seed).
"""
from __future__ import annotations

import argparse, csv, itertools, json, os, statistics as st, sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

TRAIN_SECONDS = 240_000.0      # deep study n_steps (a TIME budget on this env)
TRAIN_EPISODE_SECONDS = 900.0  # deep max_seconds -- episodes are capped on TIME,
                               # never on a decision count (see build()'s docstring)
EVAL_SECONDS = 300.0           # deep eval_max_seconds
EVAL_EPISODES = 10

SHARED = {"learning_rate": [0.05, 0.1, 0.5], "exploration_rate": [0.01, 0.05, 0.2]}
RHO_LR = [0.001, 0.01, 0.1]
Q_DISCOUNT = [0.9, 0.99]
RATE_AGENTS = ["RLearning", "SMART", "RelaxedSMART", "SmoothedSMART"]


def _agent_cls(name):
    from smdp_agents.q_learning import QLearning
    from smdp_agents.r_learning import RLearning
    from smdp_agents.smart_r import SMART, SmoothedSMART
    from smdp_agents.relaxed_smart import RelaxedSMART
    return {"QLearning": QLearning, "RLearning": RLearning, "SMART": SMART,
            "RelaxedSMART": RelaxedSMART, "SmoothedSMART": SmoothedSMART}[name]


def grid(agent: str) -> List[Dict[str, Any]]:
    out = []
    for lr, eps in itertools.product(SHARED["learning_rate"], SHARED["exploration_rate"]):
        if agent == "QLearning":
            for g in Q_DISCOUNT:
                out.append({"learning_rate": lr, "exploration_rate": eps, "discount_factor": g})
        else:
            for rlr in RHO_LR:
                out.append({"learning_rate": lr, "exploration_rate": eps, "rho_learning_rate": rlr})
    return out


def one_run(job):
    agent_name, hp, seed = job
    from examples.envs.kinova_wam import build
    env = build()
    cls = _agent_cls(agent_name)
    agent = cls(name=agent_name, action_space=list(range(env.action_space.n)),
                seed=seed, env=env, **hp)

    obs, _ = env.reset(seed=seed)
    s = env.state_of(obs)
    elapsed, ep_t = 0.0, 0.0
    while elapsed < TRAIN_SECONDS:
        a = agent.act(s)
        obs, r, term, trunc, info = env.step(a)
        ns = env.state_of(obs)
        agent.learn(s, a, r, ns, info["tau"])
        dt = float(info["tau"])
        elapsed += dt; ep_t += dt
        s = ns
        # episodes end on ELAPSED TIME, matching the deep study's TimeBudget
        if term or trunc or ep_t >= TRAIN_EPISODE_SECONDS:
            obs, _ = env.reset()
            s = env.state_of(obs); ep_t = 0.0

    # greedy evaluation, episodes capped by simulated time -- the deep protocol
    hits = []
    saved_eps = getattr(agent, "exploration_rate", None)
    if saved_eps is not None:
        agent.exploration_rate = 0.0
    for ep in range(EVAL_EPISODES):
        obs, _ = env.reset(seed=10_000 + seed * 100 + ep)
        s = env.state_of(obs)
        t, got = 0.0, 0.0
        while t < EVAL_SECONDS:
            a = agent.act(s)
            obs, r, term, trunc, info = env.step(a)
            t += float(info["tau"]); got += float(r)
            s = env.state_of(obs)
            if term or trunc:
                obs, _ = env.reset(); s = env.state_of(obs)
        hits.append(got)
    if saved_eps is not None:
        agent.exploration_rate = saved_eps

    return dict(agent=agent_name, seed=seed, eval_return=st.mean(hits),
                states_visited=len(getattr(agent, "q_table", {})),
                rho=float(getattr(agent, "rho", 0.0) or 0.0), **hp)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--agents", nargs="+",
                    default=["QLearning", "RLearning", "SMART", "RelaxedSMART", "SmoothedSMART"])
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default=os.path.join(HERE, "results", "kinova_wam"))
    ap.add_argument("--screen-seeds", type=int, default=3,
                    help="seeds used to screen the HP grid before promoting the best")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)

    # stage 1: screen every HP point on a few seeds
    jobs = [(ag, hp, s) for ag in a.agents for hp in grid(ag)
            for s in range(1, a.screen_seeds + 1)]
    print("stage 1: %d runs (%d agents x grid x %d seeds)" % (len(jobs), len(a.agents), a.screen_seeds))
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        screen = list(ex.map(one_run, jobs))

    # champion per agent = best MEAN over the screening seeds
    best = {}
    for ag in a.agents:
        by = {}
        for r in (x for x in screen if x["agent"] == ag):
            key = json.dumps({k: v for k, v in r.items()
                              if k not in ("agent", "seed", "eval_return", "states_visited", "rho")},
                             sort_keys=True)
            by.setdefault(key, []).append(r["eval_return"])
        best[ag] = json.loads(max(by, key=lambda k: st.mean(by[k])))
        print("  %-15s champion %s  (screen mean %.2f)"
              % (ag, best[ag], max(st.mean(v) for v in by.values())))

    # stage 2: promote each champion to the full seed count
    jobs2 = [(ag, best[ag], s) for ag in a.agents for s in range(1, a.seeds + 1)]
    print("\nstage 2: %d runs (champions x %d seeds)" % (len(jobs2), a.seeds))
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        final = list(ex.map(one_run, jobs2))

    for tag, rows in (("screen", screen), ("champions", final)):
        p = os.path.join(a.out, "kinova_wam_%s.csv" % tag)
        keys = sorted({k for r in rows for k in r})
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
        print("wrote", p, "(%d rows)" % len(rows))

    print("\n%-15s %6s %14s %10s" % ("agent", "n", "eval return", "states"))
    for ag in a.agents:
        rs = [r for r in final if r["agent"] == ag]
        print("%-15s %6d %14.2f %10.0f"
              % (ag, len(rs), st.median([r["eval_return"] for r in rs]),
                 st.median([r["states_visited"] for r in rs])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
