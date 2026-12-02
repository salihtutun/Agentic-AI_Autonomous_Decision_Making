# DAT 5668 — Agent framework (define → pipeline)

This page grows with the course. Every session **defines** a few named pieces, then **uses them in order** in a pipeline. Do not invent a new loop each week — **add** to this one.

## The loop (Session 1 — never changes)

| Step you say | RL name | Code name we reuse |
| --- | --- | --- |
| Observe | state $s$ | `observe(...)` → $s$ |
| Decide | policy | `decide(...)` / `policy(...)` → $a$ |
| Act | action $a$ | send $a$ into the environment |
| Feedback | reward $r$, next state $s'$ | `reward(...)`, `next_state(...)` / `transition(...)` |

```text
load_dataset
    → observe (get s)
    → decide / policy (get a)
    → environment step
    → reward r + next_state s'
    → (optional) learn / update Q
    → repeat
```

A chatbot that never sends $a$ and never takes $r$ is **not** an agent.

## What each session adds (one by one)

| Session | Family | You DEFINE | Pipeline focus |
| --- | --- | --- | --- |
| 1 | Both | tools, `decide` (LLM or local) | tool loop: observe ticket → decide → act → feedback |
| 2 | LLM | more tools, handoff | same loop on a refund desk |
| 3 | LLM | retrieve (RAG), reviewer | same loop + grounding |
| 4 | RL | `load_*`, `asin_reward`, `epsilon_greedy` (= decide), update | bandit day loop (no stock memory) |
| **5** | **RL** | **`load_dataset`, `observe`, `list_actions`, `decide`/`policy`, `next_state`/`transition`, `reward`, `run_day` / `run_episode`** | **MDP day loop (stock remembers)** |
| 6 | Both | memo: LLM design vs MDP design | choose family — do not invent a third loop |
| **7–8** | **RL** | **Session 5 pieces + `learn` / Q update; Session 8 ADD: `sample_batch` (replay), Double Q (`QA` picks / `QB` scores)** | **same MDP day loop + learn $Q$ from buffer** |
| **9** | **RL** | **same pieces; ADD: `observe_features`, Keras/`forward` Q, `copy_target` (frozen grader)** | **same loop — table Q → neural Q (single Q again; Double Q set aside)** |
| **10** | **RL** | **KEEP Session 9 pieces; ADD `dqn_targets` / `double_dqn_targets` (online picks / target scores); `train_agent(mode)` on Session 5's shelf (order changes tomorrow)** | **same loop + scorecard (pay and honesty) vs manager rule + deploy call** |
| 11–12 | Hybrid | exception LLM + frequent RL | same loop, two decide paths |
| 13 | Project | your pieces | your pipeline on the scorecard |

## Student rule (say it out loud)

1. **Define** each function with a clear name from the table.  
2. **Wire** them in pipeline order — do not hide the loop inside one mystery cell.  
3. **Add** new ideas in later sessions; do not rename the loop.

## Session 5 checklist (MDP pieces)

- [ ] `load_dataset` — real demand probabilities  
- [ ] `observe` — state = stock on hand  
- [ ] `list_actions` — legal orders  
- [ ] `decide` / `policy` — pick order $a$  
- [ ] `next_state` / `transition` — get $s'$  
- [ ] `reward` — get $r$  
- [ ] `run_day` then `run_episode` — pipeline uses them **one by one**

## Session 8–9 Q-agent draft (keep this forever)

These named pieces are the **reusable Q framework**. Any new desk (new CSV, new actions) should reuse these names.

| Piece | What it does |
| --- | --- |
| `load_dataset` | Load chronological days (Electronics CSV, …) |
| `observe(row)` | Map a day → state label (Low / Med / High) |
| `list_actions()` | Legal actions (Order / Maintain / Reduce) |
| `decide(state, Q, ε)` | ε-greedy on Q scores |
| `reward(state, action)` | Rule or business reward |
| `next_state(i)` | Tomorrow’s state from the log |
| `learn(...)` | TD step: $Q \leftarrow Q + \alpha(r + \gamma \max Q' - Q)$ |
| **ADD** `sample_batch` + replay buffer | Learn from past days, not only “today→tomorrow” |
| **ADD** Double Q (`QA` / `QB`) — Session 8 | One table picks the next action; the other scores it (fixes overestimation) |

Session 9 sets Double Q aside and reruns the **single-Q + replay** draft below, so the frozen target network is the only new idea that night.

```text
PIPELINE (Q + replay draft used in Session 9):
  for each day:
      s  = observe(row)
      a  = decide(s, Q_table[s], epsilon)
      r  = reward(s, a)
      s' = next_state(...)
      buffer.append((s, a, r, s'))
      for batch in sample_batch(buffer):
          learn_q(...)   # single Q-table TD update
```

## Session 9 checklist (ADD deep Q — do not rename the loop)

Keep every draft name. Only **add** how Q is stored and how the Bellman bootstrap stays frozen. **Single Q tonight** — Session 8's Double Q is set aside; the frozen target is the neural version of its "separate grader" idea.

| Piece | Q + replay draft | Session 9 ADD |
| --- | --- | --- |
| `observe` | band label | keep label **and** `observe_features` → vector $x$ |
| `decide` | ε-greedy on Q-row | **same** ε-greedy on `forward(x)` |
| `reward` / `next_state` | rule + next day | **unchanged** |
| `sample_batch` / replay | tuple of labels | tuple of **feature vectors** |
| Q storage | `Q_table[s][a]` | Keras **online** net + frozen **target** net |
| Bellman bootstrap | $\max Q(s')$ from same table | `target.forward` while online learns |

```text
PIPELINE (Session 9 — same order):
  for each day:
      x  = observe_features(row)      # ADD
      a  = decide(x, online.forward, epsilon)   # same decide idea
      r  = reward(s, a)
      x' = observe_features(next_row)
      buffer.append((x, a, r, x'))
      for batch in sample_batch(buffer):
          learn_keras(...)            # online learns; target grades Bellman
      occasionally: copy_target()     # ADD refresh frozen grader
```

**Reuse rule:** new problem → redefine `observe`, `list_actions`, `reward`, features. Keep `decide` → `reward` → `next_state` → `sample_batch` → `learn` order.

## Session 10 checklist (ADD Double DQN — keep every Session 9 piece)

**ADD one idea:** Double DQN. Session 9's target lets the target net both **pick** and **score** $a'$ → the `max` over noisy Q is optimistic. Double DQN: **online picks, target scores** (same two networks, one extra forward pass).

$$y = r + \gamma (1-	ext{done})\, Q_{	ext{target}}ig(x', rg\max_{a'} Q_{	ext{online}}(x', a')ig)$$

**DEFINE the business pieces** — rewrite these for every new problem:

| Piece | What it does (store in Session 10) |
| --- | --- |
| `load_dataset()` | real demand levels + probabilities |
| `list_actions()` | legal actions (order 0 / 5 / 10 / 15 / 20) |
| `observe_features(state)` | numbers the network sees, scaled ~0–1 |
| `reward(stock, a, demand)` | business pay for one step |
| `next_state(state, a, demand)` | tomorrow's state (leftover stock) |
| `reset(rng)`, `step(state, a, rng)` | start an episode; one day → `(next_state, reward, done)` |
| `HORIZON` | steps per training episode — a **time limit**, not `done` |

**KEEP the Session 9 pieces (copy unchanged):** `KerasQ` (`forward`, `copy_from`, `learn`), `decide` (ε-greedy), `ReplayBuffer` (`store`, `sample_batch`), plus **ADD** `dqn_targets` and `double_dqn_targets`.

```text
PIPELINE (Session 10 — train_agent(mode), same order as Session 9):
  for each step:
      x  = observe_features(state)
      a  = decide(online.forward(x), epsilon)
      state', r, done = step(state, a)
      buffer.store(x, a, r, x', done)
      batch = buffer.sample_batch(32)
      y = dqn_targets(...)  or  double_dqn_targets(...)   # ADD — the only switch
      online.learn(batch, y)
      every N steps: target.copy_from(online)
```

**EVALUATE:** baselines first (random + the manager's rule) on the same days; train `"dqn"` and `"double"`; scorecard = pay per step **and** how much the agent over-believes its Q-values; more than one seed; deploy call with a human override.

**New business → change the business pieces only** (Session 10 practice: a missed customer costs 3.0 → edit `reward`, re-run the same `train_agent`). Improve **one lever at a time** (seed, steps, learning rate, sync) and keep a scorecard row each time.
