"""Module 5 — Deep RL: DQN and Double DQN as one reusable pipeline (Sessions 9–10).

Works on ANY business problem that you express as a **desk** (features in → actions out).
The network never knows it is a store, a price desk, FX, staffing, or ads — only numbers.

Network view: state features IN (desk.observe_features) -> one Q-value per action OUT (desk.list_actions).
Generic workflow (any desk):
    check_desk(desk) → compare_policies / evaluate(baseline) → train_agent / solve_business → report
Example desks (StoreDesk, PricingDesk, ElectronicsDesk) are samples — subclass DeskTemplate for yours.
"""
from __future__ import annotations

import csv
import os
import time
from collections import defaultdict, deque

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # Quieter TensorFlow logs in notebooks
import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers  # noqa: E402

from .common import course_data  # noqa: E402  # Locates course CSV paths

__all__ = [
    "check_desk", "describe_desk", "evaluate", "measure_optimism",
    "build_q_network", "decide", "epsilon_by_step", "ReplayBuffer", "dqn_targets", "double_dqn_targets",
    "make_learner", "copy_target", "CONFIG", "train_agent", "greedy_policy", "train_table_agent",
    "run_ladder", "compare_configs", "compare_policies", "solve_business",
    "random_policy", "constant_policy", "rule_policy",
    "plot_training", "Scorecard", "max_bias_demo",
    "StoreDesk", "PricingDesk", "ElectronicsDesk", "DeskTemplate", "BusinessDesk",
    "base_stock_policy", "solve_store_q",
]

# =============================================================================
# Contract test + evaluation
# =============================================================================
def check_desk(desk, n_steps: int = 50, seed: int = 0) -> bool:
    """Test the desk contract. Run on every new desk before training.

    ISSUE this catches: broken desks (wrong shapes, NaN rewards, missing horizon) that waste a long train.
    """
    rng = np.random.default_rng(seed)                  # reproducible smoke test
    problems = []                                      # collect every failure; print all at once
    actions = desk.list_actions()                      # network OUTPUTS must be a non-empty list
    if not actions:
        problems.append("list_actions() is empty")
    # horizon = max steps per training episode (time limit), NOT the same as done=True
    if getattr(desk, "horizon", 0) < 1:
        problems.append("set desk.horizon = steps per episode (time limit)")
    state = desk.reset(rng)                            # start state of an episode
    x = desk.observe_features(state)                   # network INPUTS (length must = n_features)
    if np.asarray(x).shape != (desk.n_features,):
        problems.append(f"observe_features shape {np.asarray(x).shape} != ({desk.n_features},)")
    if not np.all(np.isfinite(x)):
        problems.append("observe_features returned NaN/inf")
    for t in range(1, n_steps + 1):
        out = desk.step(state, int(rng.integers(len(actions))), rng)  # random action smoke test
        if len(out) != 3:
            problems.append("step must return (next_state, reward, done)")
            break
        state, r, done = out
        if not np.isfinite(r):
            problems.append("reward is NaN/inf")
            break
        # Restart on true terminal OR horizon (continuing store vs season that truly ends)
        if done or t % max(getattr(desk, "horizon", 1), 1) == 0:
            state = desk.reset(rng)
    print(f"check_desk({getattr(desk, 'name', type(desk).__name__)}):",
          "PASS" if not problems else "FIX → " + "; ".join(problems))
    return not problems                                # True only if every contract check passed


def describe_desk(desk) -> dict:
    """Summarize ANY desk for a report: name, n_features, actions, horizon. Business-agnostic."""
    actions = list(desk.list_actions())
    info = {
        "name": getattr(desk, "name", type(desk).__name__),
        "n_features": int(getattr(desk, "n_features", -1)),
        "n_actions": len(actions),
        "actions": actions,
        "horizon": int(getattr(desk, "horizon", -1)),
        "class": type(desk).__name__,
    }
    print(f"Desk {info['name']}: {info['n_features']} features → {info['n_actions']} actions "
          f"{actions}; horizon={info['horizon']} (time limit, not always done=True)")
    return info


def evaluate(desk, policy, episodes: int = 300, seed: int = 2026) -> float:
    """Mean reward per step for policy(state)->action on ANY desk.

    Same seed ⇒ same randomness / log path for every policy (fair compare).
    For a store this is often "pay per day"; for pricing/FX/staffing it is still mean reward / step.
    """
    rng = np.random.default_rng(seed)  # Fixed seed → fair comparison across policies
    per_step = []
    for _ in range(episodes):
        state, total, n = desk.reset(rng), 0.0, 0
        for n in range(1, desk.horizon + 1):
            state, r, done = desk.step(state, policy(state), rng)
            total += r
            if done:
                break  # True business end (season, contract); continuing desks keep done=False
        per_step.append(total / desk.horizon)          # normalize by horizon so desks are comparable
    return float(np.mean(per_step))


# =============================================================================
# Agent pieces
# =============================================================================
def build_q_network(n_features: int, n_actions: int, hidden=(32, 32), seed: int = 0):
    """Keras Q-network: state features IN -> one Q-value per action OUT."""
    keras.utils.set_random_seed(seed)
    return keras.Sequential(
        [layers.Input((n_features,), name="features")]
        + [layers.Dense(h, activation="relu", name=f"hidden{i + 1}") for i, h in enumerate(hidden)]
        + [layers.Dense(n_actions, name="q_values")],  # One output neuron per discrete action
        name="q_network",
    )


def decide(q_values, epsilon: float, rng) -> int:
    """ε-greedy: explore with probability ε, else the action with the best Q."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q_values)))  # Random action index for exploration
    return int(np.argmax(q_values))  # Greedy action during exploitation


def epsilon_by_step(step: int, start: float = 1.0, end: float = 0.05, decay_steps: int = 3000) -> float:
    """Linear ε schedule: explore a lot early, little late."""
    return start + min(1.0, step / decay_steps) * (end - start)


class ReplayBuffer:
    """Experience replay: store (x, a, r, x', done); sample random mini-batches."""

    def __init__(self, capacity: int, seed: int = 0):
        self.data = deque(maxlen=capacity)  # Oldest transitions drop when full
        self.rng = np.random.default_rng(seed)

    def store(self, x, a, r, x_next, done):
        # done is the REAL terminal flag from step — not "episode cut for horizon"
        self.data.append((x, a, r, x_next, float(done)))

    def sample_batch(self, batch_size: int):
        idx = self.rng.integers(0, len(self.data), size=batch_size)  # Uniform random indices
        x, a, r, x_next, done = zip(*(self.data[i] for i in idx))
        return (np.stack(x).astype(np.float32), np.array(a, dtype=np.int32), np.array(r, dtype=np.float32),
                np.stack(x_next).astype(np.float32), np.array(done, dtype=np.float32))

    def __len__(self):
        return len(self.data)


def dqn_targets(rewards, next_q_target, dones, gamma):
    """DQN: the target net picks AND scores the next action."""
    # max over actions on target net — optimistic when Q estimates are noisy (max bias)
    return rewards + gamma * (1.0 - dones) * next_q_target.max(axis=1)


def double_dqn_targets(rewards, next_q_online, next_q_target, dones, gamma):
    """Double DQN: the online net picks the next action, the target net scores it."""
    best_next = next_q_online.argmax(axis=1)  # Pick with online (who is learning)
    score = next_q_target[np.arange(len(rewards)), best_next]  # Score with frozen target
    return rewards + gamma * (1.0 - dones) * score


def make_learner(online, lr: float):
    """learn(x, a, y): one gradient step that moves only Q(x, a_taken) toward y."""
    optimizer = keras.optimizers.Adam(learning_rate=lr)

    @tf.function  # Compiled graph for speed in the training loop
    def learn(x, actions, targets):
        with tf.GradientTape() as tape:
            q = online(x, training=True)
            q_taken = tf.gather(q, actions, batch_dims=1)  # Only the action we actually took
            loss = tf.reduce_mean(tf.square(targets - q_taken))  # TD target regression
        grads = tape.gradient(loss, online.trainable_variables)
        optimizer.apply_gradients(zip(grads, online.trainable_variables))
        return loss

    return learn


def copy_target(online, target):
    """Refresh the frozen grader."""
    target.set_weights(online.get_weights())  # Target net tracks online periodically, not every step


CONFIG = dict(
    mode="double",          # "dqn" or "double"
    gamma=0.9,              # discount: how much tomorrow counts
    lr=0.003,               # Adam learning rate (try 0.001 on your desk; measure with compare_configs)
    hidden=(32, 32),        # network width
    buffer_size=5000,       # replay memory
    batch_size=32,          # mini-batch
    warmup=200,             # fill memory before learning
    sync_every=200,         # copy online -> target every N steps
    steps=6000,             # total environment steps
    eps_start=1.0, eps_end=0.05, eps_decay_steps=3000,
    use_replay=True,        # ladder switch: random past transitions
    use_target=True,        # ladder switch: frozen answer key
    seed=1,
    probe_every=500,
)


def train_agent(desk, config=None, probe_states=None, verbose: bool = True, dqn_fn=None, double_fn=None):
    """The reusable pipeline: observe -> decide -> step -> store -> sample_batch -> targets -> learn -> copy_target.

    config overrides any CONFIG key. Returns a dict with q_fn, online, history, config, desk, secs.
    dqn_fn / double_fn: plug in YOUR own target functions (same signatures as dqn_targets / double_dqn_targets).
    """
    dqn_fn = dqn_fn or dqn_targets                     # default DQN target (or student's TODO 1)
    double_fn = double_fn or double_dqn_targets         # default Double DQN target (or student's TODO 2)
    cfg = dict(CONFIG)                                 # start from package defaults
    cfg.update(config or {})                           # notebook overrides (mode, steps, lr, …)
    rng = np.random.default_rng(cfg["seed"])           # reproducible acting + desk randomness
    n_actions = len(desk.list_actions())               # one Q head per legal action
    online = build_q_network(desk.n_features, n_actions, cfg["hidden"], seed=cfg["seed"])  # learning net
    target = build_q_network(desk.n_features, n_actions, cfg["hidden"], seed=cfg["seed"] + 1)  # frozen grader
    copy_target(online, target)                        # identical weights at step 0
    learn = make_learner(online, cfg["lr"])            # Adam update on taken-action Q only
    q_online = tf.function(lambda x: online(x, training=False))  # fast Q for acting / Double pick
    q_target = tf.function(lambda x: target(x, training=False))  # fast Q for scoring y
    buffer = ReplayBuffer(cfg["buffer_size"], seed=cfg["seed"])  # past (x,a,r,x',done) memory

    history = {"step": [], "probe_max_q": [], "loss": [], "episode_reward": []}
    state, ep_r, ep_len, losses, t0 = desk.reset(rng), 0.0, 0, [], time.time()
    for step in range(1, cfg["steps"] + 1):
        x = desk.observe_features(state)                                       # 1 OBSERVE — features in
        eps = epsilon_by_step(step, cfg["eps_start"], cfg["eps_end"], cfg["eps_decay_steps"])  # explore→exploit
        a = decide(q_online(x[None]).numpy()[0], eps, rng)                     # 2 DECIDE — ε-greedy action index
        next_state, r, done = desk.step(state, a, rng)                         # 3 ACT — business transition + reward
        buffer.store(x, a, r, desk.observe_features(next_state), done)        # 4 STORE — true done flag only
        ep_r, ep_len, state = ep_r + r, ep_len + 1, next_state
        # ISSUE: treating horizon as done=True wrongly zeros the future in y; we reset without forcing done
        if done or ep_len >= desk.horizon:                                     # true end OR time limit
            history["episode_reward"].append(ep_r / ep_len)
            state, ep_r, ep_len = desk.reset(rng), 0.0, 0

        if len(buffer) >= cfg["warmup"]:                                       # wait until memory has enough days
            if cfg["use_replay"]:                                              # 5 SAMPLE_BATCH
                bx, ba, br, bx_next, bdone = buffer.sample_batch(cfg["batch_size"])  # random past days
            else:
                # No replay: learn only from today's transition (correlated, forgets rare days)
                bx, ba = x[None], np.array([a], dtype=np.int32)
                br, bx_next = np.array([r], dtype=np.float32), buffer.data[-1][3][None]
                bdone = np.array([float(done)], dtype=np.float32)
            grader = q_target if cfg["use_target"] else q_online               # frozen key vs moving online
            next_q_target = grader(bx_next).numpy()                            # Q(s', ·) used to build y
            if cfg["mode"] == "double":                                        # 6 TARGETS
                y = double_fn(br, q_online(bx_next).numpy(), next_q_target, bdone, cfg["gamma"])  # pick≠score
            else:
                y = dqn_fn(br, next_q_target, bdone, cfg["gamma"])             # max on grader (can be optimistic)
            if y is None:
                raise RuntimeError("Your target function returned None — finish TODO 1 and 2 first.")
            losses.append(float(learn(bx, ba, y.astype(np.float32))))          # 7 LEARN — move Q(x,a) toward y

        if cfg["use_target"] and step % cfg["sync_every"] == 0:
            copy_target(online, target)                                        # 8 COPY_TARGET — refresh grader

        if probe_states is not None and step % cfg["probe_every"] == 0:
            qp = q_online(np.stack([desk.observe_features(s) for s in probe_states])).numpy()
            history["step"].append(step)
            history["probe_max_q"].append(qp.max(axis=1))                      # for overestimation plots
            history["loss"].append(float(np.mean(losses[-cfg["probe_every"]:])) if losses else np.nan)

    secs = time.time() - t0
    if verbose:
        print(f"{getattr(desk, 'name', 'desk')} | {cfg['mode']:>6} | replay={cfg['use_replay']} "
              f"target={cfg['use_target']} | seed {cfg['seed']} | {cfg['steps']} steps in {secs:.0f}s")
    return {"online": online, "q_fn": q_online, "history": history, "config": cfg, "desk": desk, "secs": secs}


def greedy_policy(agent):
    """Trained agent -> policy(state) -> action index (no exploration)."""
    desk, q_fn = agent["desk"], agent["q_fn"]
    return lambda state: int(np.argmax(q_fn(desk.observe_features(state)[None]).numpy()[0]))


def train_table_agent(desk, steps: int = 6000, seed: int = 1, alpha: float = 0.2, gamma: float = 0.9,
                      decimals: int = 2):
    """Session 8 Q-table on ANY desk (key = rounded feature vector). Ladder rung 1."""
    rng = np.random.default_rng(seed)
    n_actions = len(desk.list_actions())
    Q = defaultdict(lambda: np.zeros(n_actions))
    key = lambda s: tuple(np.round(desk.observe_features(s), decimals))  # noqa: E731
    state, n, t0 = desk.reset(rng), 0, time.time()
    for step in range(1, steps + 1):
        k = key(state)
        a = decide(Q[k], epsilon_by_step(step, decay_steps=steps // 2), rng)
        next_state, r, done = desk.step(state, a, rng)
        Q[k][a] += alpha * (r + gamma * (0.0 if done else Q[key(next_state)].max()) - Q[k][a])
        state, n = next_state, n + 1
        if done or n >= desk.horizon:
            state, n = desk.reset(rng), 0
    policy = lambda s: int(np.argmax(Q[key(s)]))  # noqa: E731
    return {"Q": Q, "key": key, "policy": policy, "secs": time.time() - t0}


def measure_optimism(agent, desk, episodes: int = 100, rollout: int = 100, seed: int = 99) -> float:
    """Q-estimate at start states minus the discounted return the greedy policy really earns.
    Works on any desk. Positive = the agent promises more than it delivers."""
    rng = np.random.default_rng(seed)
    gamma, policy = agent["config"]["gamma"], greedy_policy(agent)
    promised, delivered = [], []
    for _ in range(episodes):
        state = desk.reset(rng)
        promised.append(float(agent["q_fn"](desk.observe_features(state)[None]).numpy()[0].max()))
        total, disc = 0.0, 1.0
        for _ in range(rollout):
            state, r, done = desk.step(state, policy(state), rng)
            total += disc * r
            disc *= gamma
            if done:
                break
        delivered.append(total)
    return float(np.mean(promised) - np.mean(delivered))


# =============================================================================
# Workflow
# =============================================================================
def run_ladder(desk, baseline_policy, seed: int = 1, steps: int = 6000, baseline_name: str = "baseline",
               include_table: bool = True, config=None):
    """Rungs 1-5 (table, deep net, replay, target, Double DQN) on any desk. Prints a scorecard.
    Returns (rows, best_agent)."""
    extra = dict(config or {})
    rows = [(baseline_name, evaluate(desk, baseline_policy), None, 0.0)]
    if include_table:
        tab = train_table_agent(desk, steps, seed, gamma=extra.get("gamma", CONFIG["gamma"]))
        rows.append(("1 Q-table", evaluate(desk, tab["policy"]), None, tab["secs"]))
    rungs = [("2 + deep Q-network", dict(mode="dqn", use_replay=False, use_target=False)),
             ("3 + replay buffer", dict(mode="dqn", use_replay=True, use_target=False)),
             ("4 + target network (DQN)", dict(mode="dqn", use_replay=True, use_target=True)),
             ("5 + Double DQN", dict(mode="double", use_replay=True, use_target=True))]
    best = None
    for name, over in rungs:
        cfg = dict(extra, **over, steps=steps, eps_decay_steps=steps // 2, seed=seed)
        ag = train_agent(desk, cfg, verbose=False)
        pay = evaluate(desk, greedy_policy(ag))
        rows.append((name, pay, measure_optimism(ag, desk), ag["secs"]))
        if best is None or pay > best[1]:
            best = (ag, pay)
    print(f"LADDER on {getattr(desk, 'name', 'desk')} (seed {seed}, {steps} steps)")
    print(f"{'rung':<28} {'reward/step':>11} {'optimism':>9} {'secs':>5}")
    for name, pay, opt, secs in rows:
        print(f"{name:<28} {pay:11.3f} {'' if opt is None else f'{opt:+9.2f}':>9} {secs:5.0f}")
    return rows, best[0]


def compare_configs(desk, configs: dict, seeds=(1, 2), steps: int = 6000):
    """Tune ANY desk: configs = {"name": {CONFIG overrides}}. Mean reward/step + optimism over seeds."""
    print(f"{'setting':<30} {'reward/step':>11} {'± seeds':>8} {'optimism':>9}")
    out = {}
    for name, over in configs.items():
        pays, opts = [], []
        for sd in seeds:
            cfg = dict(dict(steps=steps, eps_decay_steps=steps // 2, seed=sd), **over)
            ag = train_agent(desk, cfg, verbose=False)
            pays.append(evaluate(desk, greedy_policy(ag)))
            opts.append(measure_optimism(ag, desk))
        out[name] = (float(np.mean(pays)), float(np.std(pays)), float(np.mean(opts)))
        print(f"{name:<30} {out[name][0]:11.3f} {out[name][1]:8.3f} {out[name][2]:+9.2f}")
    return out


def random_policy(desk, seed: int = 0):
    """Uniform random action on ANY desk (floor baseline)."""
    n = len(desk.list_actions())
    rng = np.random.default_rng(seed)
    return lambda state: int(rng.integers(n))


def constant_policy(action_index: int):
    """Always take the same action index (e.g. always 'list price', always 'Maintain')."""
    return lambda state: int(action_index)


def rule_policy(fn):
    """Wrap any business rule: fn(state) -> action_index. Works for manager rules on ANY desk."""
    return lambda state: int(fn(state))


def compare_policies(desk, policies: dict, episodes: int = 300, seed: int = 2026) -> dict:
    """Score named policies on the SAME randomness / log path. policies = {"name": policy_fn}.

    Use for ANY business: random floor, manager rule, trained agent, optimal (if you have one).
    """
    scores = {name: evaluate(desk, pol, episodes=episodes, seed=seed) for name, pol in policies.items()}
    print(f"Policies on {getattr(desk, 'name', type(desk).__name__)} (seed {seed})")
    for name, pay in scores.items():
        print(f"  {name:<28} {pay:8.3f}")
    return scores


def solve_business(desk, baseline_policy, config=None, episodes: int = 300, seed: int = 2026, verbose: bool = True):
    """One call for ANY business desk: check → baseline → Double DQN train → compare.

    Returns dict with desk info, baseline_pay, agent, agent_pay, gap, config.
    Example::
        desk = MyDesk()                         # your subclass of DeskTemplate
        out = solve_business(desk, my_manager_rule, {"steps": 4000, "lr": 0.001})
    """
    if not check_desk(desk):
        raise RuntimeError("Desk contract failed — fix check_desk messages before training.")
    info = describe_desk(desk)
    cfg = dict(mode="double", seed=1)
    cfg.update(config or {})
    baseline_pay = evaluate(desk, baseline_policy, episodes=episodes, seed=seed)
    agent = train_agent(desk, cfg, verbose=verbose)
    agent_pay = evaluate(desk, greedy_policy(agent), episodes=episodes, seed=seed)
    gap = agent_pay - baseline_pay
    if verbose:
        print(f"baseline {baseline_pay:.3f}  |  agent {agent_pay:.3f}  |  gap {gap:+.3f}")
    return {
        "desk": info,
        "baseline_pay": baseline_pay,
        "agent": agent,
        "agent_pay": agent_pay,
        "gap": gap,
        "config": agent["config"],
    }


class Scorecard:
    """One row per rung / setting. Same evaluation days for every row.

    card = Scorecard(desk, baselines={"manager rule": policy, ...}, true_value=None, probe_states=None)
    card.add_agent("4 + target network", agent, note="...")       # uses greedy_policy(agent)
    card.add_policy("1 Q-table", policy, secs=0.3, q_estimates=[...], note="...")
    card.show(); card.plot()

    true_value(state) -> V*(state) is optional (an answer key). With it, 'overest.' = mean max-Q minus V*
    on probe_states. Without it, 'overest.' = measure_optimism (promised Q minus return really earned).
    """

    def __init__(self, desk, baselines=None, true_value=None, probe_states=None):
        self.desk, self.true_value, self.probe_states = desk, true_value, probe_states
        self.baselines = {name: evaluate(desk, pol) for name, pol in (baselines or {}).items()}
        self.rows = []

    def _overest(self, max_q):
        v = np.array([self.true_value(s) for s in self.probe_states])
        return float(np.mean(np.asarray(max_q) - v))

    def add_agent(self, name, agent, note="", show=True):
        if self.true_value is not None and self.probe_states is not None:
            x = np.stack([self.desk.observe_features(s) for s in self.probe_states])
            over = self._overest(agent["q_fn"](x).numpy().max(axis=1))
        else:
            over = measure_optimism(agent, self.desk)
        return self.add_policy(name, greedy_policy(agent), agent.get("secs", 0.0), note=note, overest=over, show=show)

    def add_policy(self, name, policy, secs=0.0, note="", q_estimates=None, overest=None, show=True):
        if overest is None and q_estimates is not None and self.true_value is not None:
            overest = self._overest(q_estimates)
        self.rows.append({"rung": name, "pay": evaluate(self.desk, policy), "overest": overest, "secs": secs, "note": note})
        if show:
            self.show()
        return self.rows[-1]

    def show(self):
        print(f"{'row':<36} {'reward/step':>10} {'overest.':>9} {'secs':>5}  note")
        for name, pay in self.baselines.items():
            print(f"{'  [' + name + ']':<36} {pay:10.3f}")
        for r in self.rows:
            over = "" if r["overest"] is None else f"{r['overest']:+9.2f}"
            print(f"{r['rung']:<36} {r['pay']:10.3f} {over:>9} {r['secs']:5.0f}  {r['note']}")

    def plot(self, reference=None):
        import matplotlib.pyplot as plt
        names = [r["rung"].split(" ", 1)[0] for r in self.rows]
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.1))
        axes[0].bar(names, [r["pay"] for r in self.rows], color="#1F4E79")
        colors = ["#A51417", "black", "#2F5D50"]
        for (bname, pay), c in zip(self.baselines.items(), colors):
            axes[0].axhline(pay, ls="--", lw=1, color=c, label=bname)
        lo = min([r["pay"] for r in self.rows] + list(self.baselines.values()))
        hi = max([r["pay"] for r in self.rows] + list(self.baselines.values()))
        axes[0].set_ylim(lo - 0.05, hi + 0.05)
        axes[0].set_title("Reward per step (any desk)")
        axes[0].legend(fontsize=7)
        over = [max(-5.0, r["overest"]) if r["overest"] is not None else 0.0 for r in self.rows]
        axes[1].bar(names, over, color=["#A51417" if o > 0 else "#2F5D50" for o in over])
        axes[1].axhline(0, color="black", lw=1)
        axes[1].set_title("Overestimation (estimate − truth, clipped at −5)")
        fig.tight_layout()
        plt.show()


def max_bias_demo(n_suppliers=8, n_days=5, n_trials=5000, seed=10, plot=True):
    """Every supplier is truly worth 0. Pick + score with the same noisy averages vs pick with A, score with B."""
    # ISSUE: Taking max over noisy estimates inflates value (same root cause as DQN max bias).
    rng = np.random.default_rng(seed)
    single, double = [], []
    for _ in range(n_trials):
        est_a = rng.normal(0.0, 1.0, size=(n_suppliers, n_days)).mean(axis=1)  # Noisy score sheet A
        est_b = rng.normal(0.0, 1.0, size=(n_suppliers, n_days)).mean(axis=1)  # Independent score sheet B
        single.append(est_a.max())  # Pick best on A and trust that same noise (optimistic)
        double.append(est_b[np.argmax(est_a)])  # Pick on A, grade on B (honest expectation ~ 0)
    print(f"True value of every supplier:          +0.000")
    print(f"Single estimator  max(A)  reports:      {np.mean(single):+.3f}   <- optimistic")
    print(f"Double estimator  B[argmax(A)] reports: {np.mean(double):+.3f}   <- honest")
    if plot:
        try:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(6.5, 2.6))
            ax.hist(single, bins=60, alpha=0.6, label="max(A): pick + score same noise", color="#A51417")
            ax.hist(double, bins=60, alpha=0.6, label="B[argmax(A)]: pick with A, score with B", color="#1F4E79")
            ax.axvline(0.0, color="black", lw=1)
            ax.set_title("Reported value of the 'best' supplier (truth = 0)")
            ax.legend(fontsize=8)
            fig.tight_layout()
            plt.show()
        except ImportError:
            pass
    return float(np.mean(single)), float(np.mean(double))


def plot_training(agent, title: str = "Training"):
    """Episode reward per step during training (needs matplotlib)."""
    import matplotlib.pyplot as plt
    r = np.array(agent["history"]["episode_reward"])
    if len(r) == 0:
        print("No finished episodes to plot.")
        return
    w = max(1, len(r) // 20)
    smooth = np.convolve(r, np.ones(w) / w, mode="valid")
    fig, ax = plt.subplots(figsize=(6, 2.6))
    ax.plot(r, alpha=0.3, color="#1F4E79")
    ax.plot(np.arange(w - 1, len(r)), smooth, color="#1F4E79")
    ax.set_title(title)
    ax.set_xlabel("episode")
    ax.set_ylabel("reward / step")
    fig.tight_layout()
    plt.show()


# =============================================================================
# Example desks
# =============================================================================
# done vs horizon (students must state this in the project report):
#   horizon — max steps per *training* episode; when reached we reset for a new episode but done may stay False
#             (StoreDesk, ElectronicsDesk: the business keeps running).
#   done=True — the simulator says the business episode truly ended (PricingDesk: season over or sold out).
#             Bellman bootstrap uses (1-done): no future value after a real terminal.
# Desk flavors:
#   StoreDesk — live simulator, action changes stock, done always False (continuing inventory).
#   PricingDesk — season simulator, done True ends the season (finite horizon MDP).
#   ElectronicsDesk — replay of a CSV log; stepping only walks forward in history (action does not change the log).
def _load_daily_demand(product_line="Home and lifestyle"):
    daily = defaultdict(int)
    with course_data("supermarket-sales.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if (row.get("Product line") or "").strip() == product_line:
                daily[row["Date"]] += int(float(row["Quantity"]))
    levels, counts = np.unique(np.array(list(daily.values())), return_counts=True)
    return levels, counts / counts.sum()  # Empirical demand PMF from real invoices


class StoreDesk:
    """Session 10 store: 40-unit shelf, order 0/5/10/15/20, real invoice demand. done is never True."""
    name = "Store desk (40-unit shelf, real invoice demand)"

    def __init__(self, capacity=40, order_sizes=(0, 5, 10, 15, 20), margin=2.0, hold=0.1, stockout=1.0,
                 reward_scale=0.1, horizon=30, pay_noise=0.0, product_line="Home and lifestyle"):
        self.levels, self.p = _load_daily_demand(product_line)
        self.capacity, self.order_sizes = capacity, list(order_sizes)
        self.margin, self.hold, self.stockout = margin, hold, stockout
        self.reward_scale, self.horizon, self.pay_noise = reward_scale, horizon, pay_noise
        self.d_max = int(self.levels.max())
        self.n_features = 2  # stock level and yesterday's demand, both scaled 0–1

    def list_actions(self):
        return [f"order {q}" for q in self.order_sizes]

    def reset(self, rng):
        return {"stock": int(rng.integers(0, self.capacity + 1)), "last_demand": int(np.median(self.levels))}

    def observe_features(self, state):
        return np.array([state["stock"] / self.capacity, state["last_demand"] / self.d_max], dtype=np.float32)

    def reward(self, stock, action, demand):
        started = min(self.capacity, stock + self.order_sizes[action])
        sales = min(started, demand)
        pay = self.margin * sales - self.hold * (started - sales) - self.stockout * max(0, demand - started)
        return self.reward_scale * pay

    def next_state(self, state, action, demand):
        started = min(self.capacity, state["stock"] + self.order_sizes[action])
        return {"stock": started - min(started, demand), "last_demand": int(demand)}

    def step(self, state, action, rng):
        demand = int(rng.choice(self.levels, p=self.p))
        r = self.reward(state["stock"], action, demand)
        if self.pay_noise:
            r += self.pay_noise * rng.normal()
        # Continuing inventory: seasons do not "end" — only horizon cuts training episodes
        return self.next_state(state, action, demand), float(r), False


def base_stock_policy(desk, level):
    """Example manager rule for inventory-style desks with order_sizes + state['stock'].

    For other businesses use rule_policy(lambda s: ...) or constant_policy(i) instead.
    """
    return lambda s: int(np.argmin([abs(q - max(0, level - s["stock"])) for q in desk.order_sizes]))


def solve_store_q(desk, gamma=0.9, tol=1e-8):
    """Exact Q* for StoreDesk by value iteration (answer key). Shape (capacity+1, n_actions)."""
    C, A = desk.capacity, len(desk.order_sizes)
    R = np.array([[sum(p * desk.reward(s, a, d) for d, p in zip(desk.levels, desk.p)) for a in range(A)]
                  for s in range(C + 1)])
    nxt = [[[(desk.next_state({"stock": s, "last_demand": 0}, a, d)["stock"], p) for d, p in zip(desk.levels, desk.p)]
            for a in range(A)] for s in range(C + 1)]
    Q = np.zeros((C + 1, A))
    while True:
        V = Q.max(axis=1)
        Q_new = np.array([[R[s, a] + gamma * sum(p * V[s2] for s2, p in nxt[s][a]) for a in range(A)]
                          for s in range(C + 1)])
        if np.abs(Q_new - Q).max() < tol:
            return Q_new
        Q = Q_new


class PricingDesk:
    """Session 10 Practice 2: markdown pricing. 20-60 units, 20 days, price -20% / list / +20%.
    done=True when the season ends (a real end of the business)."""
    name = "Markdown pricing (20-60 units, 20 days)"

    def __init__(self, start_units=60, season_days=20, base_demand=2.0, elasticity=2.0,
                 clearance_cost=10.0, reward_scale=0.01, product_line="Home and lifestyle"):
        prices = []
        with course_data("supermarket-sales.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if (row.get("Product line") or "").strip() == product_line:
                    prices.append(float(row["Unit price"]))
        self.price = float(np.median(prices))
        self.multipliers = [0.8, 1.0, 1.2]
        self.start_units, self.season_days = start_units, season_days
        self.base_demand, self.elasticity = base_demand, elasticity
        self.clearance_cost, self.reward_scale = clearance_cost, reward_scale
        self.horizon, self.n_features = season_days, 2

    def list_actions(self):
        return ["20% off", "list", "+20%"]

    def reset(self, rng):
        return {"units": int(rng.integers(20, self.start_units + 1)), "days_left": self.season_days}

    def observe_features(self, state):
        return np.array([state["units"] / self.start_units, state["days_left"] / self.season_days], dtype=np.float32)

    def reward(self, price, sales, units_left, season_over):
        clearance = self.clearance_cost * units_left if season_over else 0.0
        return self.reward_scale * (price * sales - clearance)

    def step(self, state, action, rng):
        price = self.price * self.multipliers[action]
        sales = min(state["units"], int(rng.poisson(self.base_demand * self.multipliers[action] ** (-self.elasticity))))
        s_next = {"units": state["units"] - sales, "days_left": state["days_left"] - 1}
        done = s_next["days_left"] == 0 or s_next["units"] == 0  # True terminal: season or stockout
        return s_next, float(self.reward(price, sales, s_next["units"], done)), done


REWARDS_DATA = {
    ("Low", "Order"): 2, ("Low", "Maintain"): -1, ("Low", "Reduce"): -2,
    ("Medium", "Order"): 0, ("Medium", "Maintain"): 1, ("Medium", "Reduce"): 0,
    ("High", "Order"): -2, ("High", "Maintain"): -1, ("High", "Reduce"): 2,
}


class ElectronicsDesk:
    """Sessions 8-10 Electronics log (730 days). A historical log: the action does not change tomorrow's row."""
    name = "Electronics log (730 days)"

    def __init__(self, horizon=60):
        rows = []
        with course_data("inventory_dataset_full.csv").open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if (row.get("Product") or "").strip() == "Electronics":
                    rows.append({"Date": row["Date"], "inv": int(float(row["Current_Inventory"])),
                                 "demand": int(float(row["Demand"]))})
        rows.sort(key=lambda r: r["Date"])
        self.rows, self.horizon, self.n_features = rows, horizon, 2
        self.avg_demand = float(np.mean([r["demand"] for r in rows]))
        self.inv_scale = max(r["inv"] for r in rows)
        self.dem_scale = max(r["demand"] for r in rows)

    def list_actions(self):
        return ["Order", "Maintain", "Reduce"]

    def band(self, inv):
        ratio = inv / max(self.avg_demand, 1e-9)
        return "Low" if ratio < 0.5 else "Medium" if ratio <= 2.0 else "High"

    def reset(self, rng):
        return {"i": int(rng.integers(0, len(self.rows) - self.horizon - 1)), "day": 0}

    def observe_features(self, state):
        row = state.get("what_if") or self.rows[state["i"]]
        return np.array([row["inv"] / self.inv_scale, row["demand"] / self.dem_scale], dtype=np.float32)

    def step(self, state, action, rng):
        r = float(REWARDS_DATA[(self.band(self.rows[state["i"]]["inv"]), self.list_actions()[action])])
        # Next row is fixed history — your action does not change the log (important for project write-ups)
        return {"i": state["i"] + 1, "day": state["day"] + 1}, r, False


class DeskTemplate:
    """Copy this for ANY business problem, then run check_desk / solve_business.

    Map your domain onto the same contract (the pipeline never changes):

    | Business piece              | Desk method                         |
    | --------------------------- | ----------------------------------- |
    | What the agent may do       | list_actions() → network OUTPUTS    |
    | How an episode starts       | reset(rng)                          |
    | What the network sees       | observe_features(state) ~ scaled 0–1|
    | Money / KPI + penalty       | reward(...) inside step             |
    | Tomorrow (sim or next log)  | next_state / step                   |
    | Does the business truly end?| done=True only then (not horizon)   |

    Examples that already use this contract: StoreDesk, PricingDesk, ElectronicsDesk.
    Alias: BusinessDesk = DeskTemplate.
    """
    name = "My project desk"

    def __init__(self):
        self.n_features = 2          # TODO: how many numbers observe_features returns
        self.horizon = 30            # TODO: training episode length (time limit ≠ done)

    def list_actions(self):
        return ["action A", "action B"]                     # TODO: 3–7 legal moves (network outputs)

    def reset(self, rng):
        return {"t": 0, "level": float(rng.uniform())}      # TODO: your start state

    def observe_features(self, state):                      # TODO: network inputs, scaled ~0–1
        return np.array([state["level"], state["t"] / self.horizon], dtype=np.float32)

    def reward(self, state, action):                        # TODO: KPI + penalty for what you fear
        return 1.0 if (action == 0) == (state["level"] < 0.5) else -1.0

    def next_state(self, state, action, rng):               # TODO: simulator OR next row of a log
        return {"t": state["t"] + 1, "level": float(rng.uniform())}

    def step(self, state, action, rng):
        r = self.reward(state, action)
        s_next = self.next_state(state, action, rng)
        done = False                                        # TODO: True only if the business truly ends
        return s_next, float(r), done


# Friendly alias — same class, stresses "any business" not "store only"
BusinessDesk = DeskTemplate


if __name__ == "__main__":  # pragma: no cover
    store = StoreDesk()
    out = solve_business(store, base_stock_policy(store, 20), {"mode": "double", "steps": 1500})
    print("gap vs manager:", round(out["gap"], 3))