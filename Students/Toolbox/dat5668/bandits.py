"""Module 2b — Multi-armed bandits (Session 4): one repeated choice, no state memory.

    arms = ["ASIN-HOME", "ASIN-ELEC", "ASIN-SPORT"]
    reward_fn = lambda arm, t, rng: ...            # what the environment pays for pulling `arm` on round t
    out = run_bandit(arms, reward_fn, epsilon=0.10, n_rounds=500)
    regret(out["cumulative"], best_mean=0.55)
Use a bandit when today's choice does NOT change tomorrow's situation. If it does (stock, balances), use an MDP.
Do not bandit unsafe one-shot decisions (medical denials, large wires, auto-refunds).
"""
from __future__ import annotations

import numpy as np

__all__ = ["epsilon_greedy", "ucb_select", "run_bandit", "regret", "compare_epsilons", "bernoulli_arms"]


def epsilon_greedy(values, epsilon: float, rng) -> int:
    """Explore with probability epsilon; else exploit (ties -> smallest index)."""
    if rng.random() < epsilon:
        return int(rng.integers(0, len(values)))  # Try a random arm — gather data on all options
    return int(np.argmax(values))  # Pick arm with highest sample mean so far


def ucb_select(values, counts, t: int, c: float = 2.0) -> int:
    """Upper confidence bound: try every arm once, then mean + c*sqrt(ln t / n)."""
    counts = np.asarray(counts, dtype=float)
    if np.any(counts == 0):
        return int(np.argmin(counts))  # Force one pull on any never-tried arm
    # UCB index balances average reward with uncertainty (wide confidence when n is small)
    return int(np.argmax(np.asarray(values) + c * np.sqrt(np.log(max(t, 1)) / counts)))


def run_bandit(arms, reward_fn, epsilon: float = 0.10, n_rounds: int = 500, seed: int = 7, method: str = "epsilon",
               ucb_c: float = 2.0):
    """Pull one arm per round; only the chosen arm is observed; sample-mean update.

    reward_fn(arm, t, rng) -> float. method = "epsilon" or "ucb".
    Returns {"values", "counts", "rewards", "cumulative", "choices"}.
    """
    rng = np.random.default_rng(seed)
    values, counts = np.zeros(len(arms)), np.zeros(len(arms))  # Running mean and pull count per arm
    rewards, choices = [], []
    for t in range(1, n_rounds + 1):
        i = ucb_select(values, counts, t, ucb_c) if method == "ucb" else epsilon_greedy(values, epsilon, rng)
        r = float(reward_fn(arms[i], t, rng))  # Environment pays only for the arm we pulled
        counts[i] += 1
        values[i] += (r - values[i]) / counts[i]          # Online update: new_mean = old + (r-old)/n
        rewards.append(r)
        choices.append(arms[i])
    return {"values": values, "counts": counts, "rewards": np.array(rewards),
            "cumulative": np.cumsum(rewards), "choices": choices, "arms": list(arms)}


def regret(cumulative, best_mean: float):
    """Oracle regret: what the best arm would have earned minus what we earned (evaluation only)."""
    cumulative = np.asarray(cumulative)
    # At round t, oracle earned t * best_mean; regret curve = gap to that ceiling
    return best_mean * np.arange(1, len(cumulative) + 1) - cumulative


def bernoulli_arms(rates: dict):
    """reward_fn for arms that pay 1 with a fixed probability: bernoulli_arms({"A": 0.2, "B": 0.55})."""
    return lambda arm, t, rng: float(rng.random() < rates[arm])  # 1 if "success", else 0


def compare_epsilons(arms, reward_fn, epsilons=(0.0, 0.05, 0.10, 0.30), n_rounds: int = 500, seeds=(1, 2, 3),
                     best_mean=None):
    """Average total reward (and final regret if best_mean is given) for several epsilons over seeds."""
    print(f"{'epsilon':>8} {'avg reward/round':>17} {'final regret':>13}")
    out = {}
    for eps in epsilons:
        runs = [run_bandit(arms, reward_fn, eps, n_rounds, seed=s) for s in seeds]  # Same arms, different RNG seeds
        avg = float(np.mean([r["cumulative"][-1] / n_rounds for r in runs]))
        reg = None if best_mean is None else float(np.mean([regret(r["cumulative"], best_mean)[-1] for r in runs]))
        out[eps] = (avg, reg)
        print(f"{eps:8.2f} {avg:17.3f} {'' if reg is None else f'{reg:13.1f}'}")
    return out