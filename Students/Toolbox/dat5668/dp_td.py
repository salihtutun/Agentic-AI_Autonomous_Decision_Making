"""Module 4a — Bellman, dynamic programming, Monte Carlo, temporal difference (Session 7).

Works on any TabularMDP (dat5668.mdp). DP needs the model P(s'|s,a); Monte Carlo and TD learn from samples.

    Q, V, pi = value_iteration(mdp, gamma=0.95)
    V_pi = policy_evaluation(mdp, policy, gamma=0.95)
    pi, V = policy_iteration(mdp, gamma=0.95)
    V_mc = monte_carlo_evaluation(mdp, policy, start_states, gamma=0.95)
    V_td = td0_evaluation(mdp, policy, start_states, gamma=0.95, alpha=0.1)
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

__all__ = ["bellman_backup", "value_iteration", "policy_evaluation", "policy_iteration",
           "monte_carlo_evaluation", "td0_evaluation", "print_values"]


def bellman_backup(mdp, V, s, a, gamma):
    """Q(s,a) = sum P(s'|s,a) [ r + gamma V(s') ]."""
    return sum(p * (r + gamma * V[s2]) for p, s2, r in mdp.outcomes(s, a))


def value_iteration(mdp, gamma=0.95, tol=1e-9, max_iter=10000):
    """Returns (Q dict[s][a], V dict[s], greedy policy dict[s])."""
    V = {s: 0.0 for s in mdp.states}
    for _ in range(max_iter):
        Q = {s: {a: bellman_backup(mdp, V, s, a, gamma) for a in mdp.actions} for s in mdp.states}
        V_new = {s: max(Q[s].values()) for s in mdp.states}  # Best action value at each state
        if max(abs(V_new[s] - V[s]) for s in mdp.states) < tol:
            V = V_new
            break
        V = V_new
    pi = {s: max(Q[s], key=Q[s].get) for s in mdp.states}  # Greedy policy from converged Q
    return Q, V, pi


def policy_evaluation(mdp, policy, gamma=0.95, tol=1e-9, max_iter=10000):
    """V_pi for a deterministic policy(s) -> a (or a dict)."""
    act = policy if callable(policy) else (lambda s: policy[s])
    V = {s: 0.0 for s in mdp.states}
    for _ in range(max_iter):
        V_new = {s: bellman_backup(mdp, V, s, act(s), gamma) for s in mdp.states}  # Bellman for fixed pi
        if max(abs(V_new[s] - V[s]) for s in mdp.states) < tol:
            return V_new
        V = V_new
    return V


def policy_iteration(mdp, gamma=0.95):
    """Evaluate, improve, repeat until the policy stops changing. Returns (policy dict, V)."""
    pi = {s: mdp.actions[0] for s in mdp.states}  # Arbitrary start policy
    while True:
        V = policy_evaluation(mdp, pi, gamma)
        new_pi = {s: max(mdp.actions, key=lambda a: bellman_backup(mdp, V, s, a, gamma)) for s in mdp.states}
        if new_pi == pi:
            return pi, V
        pi = new_pi


def monte_carlo_evaluation(mdp, policy, start_states, gamma=0.95, episodes=2000, record_steps=20, seed=0):
    """Every-visit Monte Carlo: average the discounted return that followed each visit. Model-free.

    A continuing business has no last day, so each simulated run is long enough that gamma**tail < 0.001 after
    the last recorded visit; returns from visits near the cut-off would be too short and biased low."""
    rng = np.random.default_rng(seed)
    act = policy if callable(policy) else (lambda s: policy[s])
    tail = int(np.ceil(np.log(1e-3) / np.log(gamma))) if gamma < 1 else 200  # Extra steps so return is not truncated
    returns = defaultdict(list)
    starts = list(start_states)
    for _ in range(episodes):
        s = starts[rng.integers(len(starts))]
        traj = []
        for _ in range(record_steps + tail):
            s2, r = mdp.sample(s, act(s), rng)
            traj.append((s, r))
            s = s2
        G = 0.0
        for t in range(len(traj) - 1, -1, -1):
            s, r = traj[t]
            G = r + gamma * G  # Discounted return from time t onward
            if t < record_steps:
                returns[s].append(G)
    return {s: float(np.mean(v)) for s, v in returns.items()}


def td0_evaluation(mdp, policy, start_states, gamma=0.95, alpha=0.05, steps=50000, seed=0):
    """TD(0): V(s) <- V(s) + alpha [ r + gamma V(s') - V(s) ]. Learns from one step, no model."""
    rng = np.random.default_rng(seed)
    act = policy if callable(policy) else (lambda s: policy[s])
    V = defaultdict(float)
    starts = list(start_states)
    s = starts[0]
    for _ in range(steps):
        s2, r = mdp.sample(s, act(s), rng)
        V[s] += alpha * (r + gamma * V[s2] - V[s])  # One-step bootstrap toward r + gamma V(s')
        s = s2
    return dict(V)


def print_values(V, title="V"):
    """Print a value table V[s]."""
    print(title)
    for s in sorted(V, key=str):
        print(f"  {s!s:>8}: {V[s]:8.3f}")