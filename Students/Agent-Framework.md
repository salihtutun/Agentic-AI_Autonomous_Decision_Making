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
| **7–8** | **RL** | **Session 5 pieces + `learn` / Q update; Session 8 ADD: `sample_batch` (replay)** | **same MDP day loop + learn $Q$ from buffer** |
| **9** | **RL** | **same pieces; ADD: `observe_features`, Keras/`forward` Q, `copy_target` (frozen grader)** | **same loop — table Q → neural Q (no Double Q yet)** |
| **10** | **RL** | **ADD Double Q / Double DQN** (and richer train / base-stock compare) | **same loop + safer grader split** |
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

Keep every draft name. Only **add** how Q is stored and how the Bellman bootstrap stays frozen. **No Double Q tonight.**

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

## Session 10 (preview)

- ADD **Double Q** / Double DQN (online picks next action; target scores it).  
- Richer features / longer train; compare to base-stock.
