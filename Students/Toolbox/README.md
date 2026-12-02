# `dat5668` — the DAT 5668 Agentic AI course toolkit (Modules 1–7)

One Python package with everything we built in class. For your final project: write your **business problem**, then **call** the toolkit. You never retype the course code.

## Install and load (first cell of every project notebook)

```python
# Colab
!pip install -q "git+https://github.com/salihtutun/Agentic-AI_Autonomous_Decision_Making.git#subdirectory=Students/Toolbox"
from dat5668 import *
toolbox()                      # every function, grouped by course module
toolbox("deep_rl")             # one module
show_source(train_agent)       # read any function
```

Locally: add `Students/Toolbox` to `sys.path` (the Session 10 notebook does this for you), or run `pip install -e Students/Toolbox` once. Needs `numpy`; Module 5 needs `tensorflow` (preinstalled in Colab); plots need `matplotlib`.

## What is inside

| Module | Import | Use it for | Key calls |
| --- | --- | --- | --- |
| **M1** Agent loop + tool-using LLM agent (S1–2) | `dat5668.agent_loop` | an agent that calls tools, then acts | `ToolBox`, `run_tool_agent`, `gemini_decider` + `with_fallback`, `run_queue`, `refund_desk_example` |
| **M2** RAG + handoff (S3) | `dat5668.rag` | answer from documents with a citation, or escalate | `split_text`, `make_chunks`, `retrieve`, `answer`, `run_handoff`, `grounding_rate` |
| **M2** Bandits (S4) | `dat5668.bandits` | one repeated choice, no memory | `run_bandit`, `epsilon_greedy`, `ucb_select`, `regret`, `compare_epsilons` |
| **M3** MDP + go/no-go (S5–6) | `dat5668.mdp` | a small process where today's action changes tomorrow | `TabularMDP`, `inventory_mdp`, `expected_reward`, `run_episode`, `go_no_go_template`, `review_memo` |
| **M4** Bellman / DP / MC / TD (S7) | `dat5668.dp_td` | solve or evaluate a small MDP | `value_iteration`, `policy_iteration`, `policy_evaluation`, `monte_carlo_evaluation`, `td0_evaluation` |
| **M4** Q-learning (S8) | `dat5668.q_learning` | learn Q from experience (table) | `train_q_table`, `train_double_q_table`, `q_update`, `double_q_update`, `greedy` |
| **M5** Deep RL (S9–10) | `dat5668.deep_rl` | DQN / Double DQN on **any** desk | `check_desk`, `evaluate`, `train_agent`, `run_ladder`, `compare_configs`, `Scorecard`, `measure_optimism`, `DeskTemplate` |
| **M6** Hybrid + governance (S11–12) | `dat5668.hybrid` | RL releases the frequent action, LLM proposes exceptions, a controller decides | `run_hybrid`, `keyword_planner`, `simple_controller`, `pilot_scorecard`, `recommend`, `governance_note` |
| **M7** Project (S13) | `dat5668.project` | the checklist, report, APIs, KPIs | `project_card`, `ready`, `report_skeleton`, `get_json`, `FREE_APIS`, `max_drawdown`, `summarize_runs` |

## Pick your path

| Your project looks like… | Family | Modules to call |
| --- | --- | --- |
| documents, tickets, emails → a cited action | LLM | `agent_loop` + `rag` (+ `hybrid.governance_note`) |
| one repeated choice among options (which offer, which slot) | RL (bandit) | `bandits` |
| a repeated numeric decision where today changes tomorrow | RL | `mdp` / `dp_td` (small) or `deep_rl` (large / continuous) |
| both: numbers every day + documents for exceptions | hybrid | `deep_rl` + `hybrid` + `agent_loop` |

Every project ends with `project.ready(card)` and a baseline on the same scorecard.

## The RL workflow on any business problem (Module 5)

The pipeline is **business-agnostic**. Store / pricing / Electronics desks are **examples**. Your project subclasses `DeskTemplate` (alias `BusinessDesk`) and calls the same functions.

**State features in → one Q-value per action out.**

| Piece | Returns |
| --- | --- |
| `list_actions()` | action names (network outputs) |
| `reset(rng)` | start state |
| `observe_features(state)` | `np.float32` array, scaled ~0–1 (network inputs) |
| `step(state, action, rng)` | `(next_state, reward, done)` — `done=True` only if the business truly ends |
| `horizon`, `n_features` | steps per training episode (a time limit), number of features |

```python
class MyDesk(DeskTemplate):   # or BusinessDesk — FX, staffing, ads, refunds, …
    ...                       # fill list_actions / reset / observe_features / reward / next_state

desk = MyDesk()
describe_desk(desk)
compare_policies(desk, {                    # ANY named rules on the same seed
    "random": random_policy(desk),
    "manager": my_manager_rule,             # rule_policy(lambda s: ...) or constant_policy(i)
})
out = solve_business(desk, my_manager_rule, {"mode": "double", "lr": 0.001, "steps": 8000})
# or step-by-step: check_desk → train_agent → evaluate(greedy_policy(agent))
compare_configs(desk, {"default": {}, "lr 0.001": {"lr": 0.001}}, seeds=(1, 2, 3))
```

### The improvement ladder — why each rung

| Rung | ADD | Why |
| --- | --- | --- |
| 1 | Q-table | starting point |
| 2 | Deep Q-network | a table cannot fill (or handle continuous features) → generalize across nearby states |
| 3 | Replay buffer | consecutive steps are correlated; rare days get forgotten; reuse data |
| 4 | Target network (DQN) | the TD answer key moves while we learn |
| 5 | Double DQN | `max` over noisy Q is optimistic → online picks, target scores |
| 6 | Tune one lever | `lr`, `eps_decay_steps`, `sync_every`, `steps`, `hidden`, `gamma` — one at a time, ≥ 2 seeds |

## Reading the source

The toolkit is plain Python under `Students/Toolbox/dat5668/`. Each file maps to one course module (`agent_loop.py`, `rag.py`, `bandits.py`, `mdp.py`, `dp_td.py`, `q_learning.py`, `deep_rl.py`, `hybrid.py`, `project.py`). Lines are annotated for study — start with **`deep_rl.py`** for the desk contract, the eight-step `train_agent` pipeline, max bias, and `done` vs `horizon`.

In a notebook after import:

```python
from dat5668 import show_source
show_source(train_agent)     # print full function body
show_source(StoreDesk)       # print a desk class
help(dat5668.deep_rl)        # module docstring + symbols
```

Do not retype course code into your project; call the toolkit and read the source when you need to understand a step.

## Report checklist

Business problem and data named · family and loop · ≥ 2 approaches · a baseline on the same evaluation days · ≥ 2 seeds (`summarize_runs`) · which rungs helped and why · `done` vs time limit stated · log limits stated (a historical log does not respond to your action) · governance note (checkpoint, audit, privacy, buy vs build) · results explained in your own words.
