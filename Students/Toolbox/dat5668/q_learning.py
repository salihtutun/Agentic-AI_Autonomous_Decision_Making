"""Module 4b — Tabular Q-learning, Double Q, experience replay (Session 8).

Model-free: learns Q(s,a) from experience, no P(s'|s,a) needed. Works on any TabularMDP (dat5668.mdp)
or any step function.

    Q = train_q_table(mdp, start_states, alpha=0.3, gamma=0.7, epsilon=0.5, steps=20000)
    QA, QB = train_double_q_table(mdp, start_states, ...)          # QA picks, QB scores (and the reverse)
    greedy(Q)                                                    # policy table
Single-step pieces you can call in your own loop: q_update, double_q_update, epsilon_greedy_dict.
"""
from __future__ import annotations

import random
from collections import defaultdict, deque

import numpy as np

__all__ = ["epsilon_greedy_dict", "q_update", "double_q_update", "train_q_table", "train_double_q_table",
           "greedy", "sample_batch", "print_q_table"]


def epsilon_greedy_dict(q_row: dict, epsilon: float, rng) -> object:
    """ε-greedy on a dict {action: Q}."""
    if rng.random() < epsilon:
        keys = list(q_row)
        return keys[rng.integers(len(keys))]
    return max(q_row, key=q_row.get)  # Exploit: best estimated action at this state


def q_update(Q, s, a, r, s_next, alpha, gamma, done=False):
    """Q(s,a) <- Q(s,a) + alpha [ r + gamma max_a' Q(s',a') - Q(s,a) ]."""
    target = r if done else r + gamma * max(Q[s_next].values())  # No bootstrap after a true terminal step
    Q[s][a] += alpha * (target - Q[s][a])


def double_q_update(QA, QB, s, a, r, s_next, alpha, gamma, rng, done=False):
    """Coin flip: update one table; it picks a*, the OTHER table scores a* (removes max optimism)."""
    if rng.random() < 0.5:
        QA, QB = QB, QA  # Randomly choose which table gets the gradient this step
    a_star = max(QA[s_next], key=QA[s_next].get)  # Pick with table A (after possible swap)
    target = r if done else r + gamma * QB[s_next][a_star]  # Score a_star with table B
    QA[s][a] += alpha * (target - QA[s][a])


def _new_table(mdp):
    return {s: {a: 0.0 for a in mdp.actions} for s in mdp.states}


def train_q_table(mdp, start_states, alpha=0.3, gamma=0.7, epsilon=0.5, steps=20000, seed=0,
               replay_size=0, batch_size=32):
    """Tabular Q-learning. replay_size > 0 adds experience replay (learn from random past transitions)."""
    rng = np.random.default_rng(seed)
    Q = _new_table(mdp)
    buffer = deque(maxlen=replay_size) if replay_size else None
    starts = list(start_states)
    s = starts[0]
    for _ in range(steps):
        a = epsilon_greedy_dict(Q[s], epsilon, rng)
        s2, r = mdp.sample(s, a, rng)
        if buffer is None:
            q_update(Q, s, a, r, s2, alpha, gamma)  # Classic online Q-learning
        else:
            buffer.append((s, a, r, s2))
            for bs, ba, br, bs2 in sample_batch(buffer, batch_size, rng):
                q_update(Q, bs, ba, br, bs2, alpha, gamma)  # Decorelate updates via random replay
        s = s2
    return Q


def train_double_q_table(mdp, start_states, alpha=0.3, gamma=0.7, epsilon=0.5, steps=20000, seed=0):
    """Double Q-learning. Acts on the average of the two tables. Returns (QA, QB)."""
    rng = np.random.default_rng(seed)
    QA, QB = _new_table(mdp), _new_table(mdp)
    s = list(start_states)[0]
    for _ in range(steps):
        avg = {a: (QA[s][a] + QB[s][a]) / 2 for a in mdp.actions}  # Behavior uses both estimates
        a = epsilon_greedy_dict(avg, epsilon, rng)
        s2, r = mdp.sample(s, a, rng)
        double_q_update(QA, QB, s, a, r, s2, alpha, gamma, rng)
        s = s2
    return QA, QB


def greedy(Q, QB=None):
    """Policy table {s: best a}. With two tables, acts on their average."""
    if QB is not None:
        return {s: max(Q[s], key=lambda a: Q[s][a] + QB[s][a]) for s in Q}
    return {s: max(Q[s], key=Q[s].get) for s in Q}


def sample_batch(buffer, batch_size, rng=None):
    """Random past transitions (breaks day-to-day correlation). Works with deque or list."""
    k = min(len(buffer), batch_size)
    if k == 0:
        return []
    if rng is None:
        return random.sample(list(buffer), k)
    idx = rng.choice(len(buffer), size=k, replace=False)
    items = list(buffer)
    return [items[i] for i in idx]


def print_q_table(Q, title="Q"):
    """Print a Q-table with the best action per state."""
    actions = list(next(iter(Q.values())))
    print(f"{title:<10}" + "".join(f"{str(a):>10}" for a in actions) + "   best")
    for s, row in Q.items():
        print(f"{str(s):<10}" + "".join(f"{row[a]:10.3f}" for a in actions) + f"   {max(row, key=row.get)}")