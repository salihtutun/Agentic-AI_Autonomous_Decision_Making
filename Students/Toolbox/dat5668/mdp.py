"""Module 3 — Markov decision processes and the go/no-go memo (Sessions 5–6).

An MDP: state s, action a, transition P(s'|s,a), reward r, discount gamma. Unlike a bandit, the action
changes tomorrow's state (the shelf remembers).

    mdp = inventory_mdp(capacity=4, demand_p={0: .4, 1: .3, 2: .3})        # Session 5 shelf, or build your own:
    mdp = TabularMDP(states, actions, outcomes)                            # outcomes(s, a) -> [(prob, s_next, r), ...]
    expected_reward(mdp, s, a)                                             # sum_d P(d) r(s, a, d)
    history = run_episode(mdp, policy, start_state, n_steps=5, seed=0)     # run_day repeated, memory carried
    memo = go_no_go_template(); ...; review_memo(memo)                     # LLM vs RL vs hybrid vs do not automate
"""
from __future__ import annotations

import numpy as np

__all__ = ["TabularMDP", "inventory_mdp", "expected_reward", "run_day", "run_episode", "policy_return",
           "go_no_go_template", "review_memo"]


class TabularMDP:
    """A small MDP given by outcomes(s, a) -> list of (probability, next_state, reward)."""

    def __init__(self, states, actions, outcomes, name="MDP"):
        self.states, self.actions, self.outcomes_fn, self.name = list(states), list(actions), outcomes, name
        self._cache = {}  # Avoid recomputing and re-validating the same (s,a) list

    def outcomes(self, s, a):
        key = (s, a)
        if key not in self._cache:
            out = list(self.outcomes_fn(s, a))
            total = sum(p for p, _, _ in out)
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"probabilities for {key} sum to {total:.4f}, not 1")
            self._cache[key] = out
        return self._cache[key]

    def sample(self, s, a, rng):
        out = self.outcomes(s, a)
        i = rng.choice(len(out), p=[p for p, _, _ in out])  # One stochastic branch of the model
        _, s_next, r = out[i]
        return s_next, r


def inventory_mdp(capacity=4, max_order=2, demand_p=None, margin=2.0, hold=0.2, stockout=1.5):
    """Example MDP (Session 5 shelf). For other businesses build TabularMDP(states, actions, outcomes) yourself."""
    demand_p = demand_p or {0: 0.4, 1: 0.3, 2: 0.3}

    def outcomes(s, a):
        out = []
        for d, p in demand_p.items():
            started = min(capacity, s + a)  # Inventory after replenishment, capped by shelf space
            sales = min(started, d)
            left = started - sales  # Carrying cost on unsold units
            missed = max(0, d - started)  # Lost sales when demand exceeds on-hand
            out.append((p, left, margin * sales - hold * left - stockout * missed))
        return out

    return TabularMDP(range(capacity + 1), range(max_order + 1), outcomes, name="Inventory shelf")


def expected_reward(mdp, s, a):
    """One-step expected reward: sum over outcomes of P * r."""
    return float(sum(p * r for p, _, r in mdp.outcomes(s, a)))


def run_day(mdp, s, a, rng):
    """One environment step: observe s, act a, the world samples s' and r."""
    s_next, r = mdp.sample(s, a, rng)
    return {"s": s, "a": a, "r": r, "s_next": s_next}


def run_episode(mdp, policy, start_state, n_steps=5, seed=0, verbose=False):
    """Repeat run_day, carrying tomorrow = today's s'. policy(s) -> a."""
    rng = np.random.default_rng(seed)
    s, history = start_state, []
    for t in range(1, n_steps + 1):
        step = run_day(mdp, s, policy(s), rng)
        step["day"] = t
        history.append(step)
        if verbose:
            print(f"day {t}: s={step['s']} a={step['a']} r={step['r']:+.2f} s'={step['s_next']}")
        s = step["s_next"]  # Markov property: only current stock matters for the next decision
    return history


def policy_return(mdp, policy, start_state, n_steps=30, episodes=300, seed=0):
    """Average reward per step of a policy (simulation)."""
    totals = [sum(h["r"] for h in run_episode(mdp, policy, start_state, n_steps, seed=seed + i)) / n_steps
              for i in range(episodes)]
    return float(np.mean(totals))


def go_no_go_template():
    """Session 6 memo: design the process BOTH ways, then recommend one of four words."""
    return {
        "process": "",
        "llm_design": {"goal": "", "tools": [], "knowledge": "", "human_handoff": ""},
        "mdp_design": {"states": "", "actions": [], "reward": "", "why_repeatable": ""},
        "recommendation": "",            # "LLM", "RL", "hybrid", or "do not automate"
        "releases_frequent_action": "",  # who/what releases the routine decision
        "releases_exception": "",        # who/what releases the exception (a person stamps it)
        "because": "",                   # >= 40 characters, cite your data
        "data": "",                      # dataset / API you used
    }


def review_memo(memo, verbose=True):
    """Return True only if the go/no-go memo is complete enough to discuss."""
    llm, mdp = memo.get("llm_design", {}), memo.get("mdp_design", {})
    rec = (memo.get("recommendation") or "").strip()
    because = (memo.get("because") or "").strip()
    issues = []
    if not (llm.get("goal") and llm.get("tools") and llm.get("human_handoff")):
        issues.append("LLM design needs goal, tools, human_handoff")
    if not (mdp.get("states") and mdp.get("actions") and mdp.get("reward") and mdp.get("why_repeatable")):
        issues.append("MDP design needs states, actions, reward, why_repeatable")
    if rec not in {"LLM", "RL", "hybrid", "do not automate"}:
        issues.append("recommendation must be LLM / RL / hybrid / do not automate")
    if len(because) < 40:
        issues.append("because is too short (>= 40 characters, cite evidence)")
    if not (memo.get("data") or "").strip():
        issues.append("name the data you used")
    if len((memo.get("releases_frequent_action") or "").strip()) < 3 or len((memo.get("releases_exception") or "").strip()) < 3:
        issues.append("name both release owners (proposal is not release)")
    if verbose:
        print("PASS" if not issues else "NOT YET")
        for i in issues:
            print(" -", i)
    return not issues