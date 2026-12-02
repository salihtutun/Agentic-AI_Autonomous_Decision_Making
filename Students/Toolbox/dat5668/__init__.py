"""dat5668 — the DAT 5668 Agentic AI course toolkit (Modules 1–7).

Install in Colab (once per runtime):
    !pip install -q "git+https://github.com/salihtutun/Agentic-AI_Autonomous_Decision_Making.git#subdirectory=Students/Toolbox"
    from dat5668 import *
    toolbox()                       # every function, grouped by course module

Modules:
    agent_loop  (M1)  tool-using LLM agent, Gemini decide with a local fallback, the queue loop
    rag         (M2)  retrieve, cite-or-escalate, researcher -> analyst -> reviewer handoff, grounding
    bandits     (M2)  epsilon-greedy, UCB, regret
    mdp         (M3)  TabularMDP, inventory MDP, run_day / run_episode, go/no-go memo
    dp_td       (M4)  Bellman, value / policy iteration, Monte Carlo, TD(0)
    q_learning  (M4)  tabular Q, Double Q, replay
    deep_rl     (M5)  DQN / Double DQN pipeline on any desk, improvement ladder, scorecard
    hybrid      (M6)  executor + LLM planner + controller, pilot scorecard, recommend, governance note
    project     (M7)  project card, ready(), report skeleton, public APIs, drawdown, multi-seed summary
"""
from __future__ import annotations

__version__ = "2026.12.02.1"  # teaching comments across toolkit modules  # Toolkit release date string for your notebook citations

# Import submodules so dat5668.agent_loop etc. work after "from dat5668 import *"
from . import agent_loop, bandits, dp_td, hybrid, mdp, project, q_learning, rag  # noqa: F401
# Re-export each module's public names into the top-level dat5668 namespace
from .agent_loop import *  # noqa: F401,F403
from .bandits import *  # noqa: F401,F403
from .common import *  # noqa: F401,F403
from .dp_td import *  # noqa: F401,F403
from .hybrid import *  # noqa: F401,F403
from .mdp import *  # noqa: F401,F403
from .project import *  # noqa: F401,F403
from .q_learning import *  # noqa: F401,F403
from .rag import *  # noqa: F401,F403

try:  # Module 5 needs TensorFlow (preinstalled in Colab; optional locally)
    from . import deep_rl  # noqa: F401
    from .deep_rl import *  # noqa: F401,F403
    _DEEP_RL_ERROR = None
except ImportError as _err:  # pragma: no cover
    deep_rl = None  # Laptop without TF: everything else still imports
    _DEEP_RL_ERROR = _err

import sys as _sys

# Human-readable titles for toolbox() — matches course session order
_MODULE_TITLES = [
    ("M1  agent_loop — the loop + tool-using LLM agent (Sessions 1–2)", "agent_loop"),
    ("M2  rag — retrieval, grounding, handoff (Session 3)", "rag"),
    ("M2  bandits — one repeated choice, no memory (Session 4)", "bandits"),
    ("M3  mdp — states, actions, transitions, go/no-go memo (Sessions 5–6)", "mdp"),
    ("M4  dp_td — Bellman, DP, Monte Carlo, TD (Session 7)", "dp_td"),
    ("M4  q_learning — Q-table, Double Q, replay (Session 8)", "q_learning"),
    ("M5  deep_rl — DQN / Double DQN pipeline on any desk (Sessions 9–10)", "deep_rl"),
    ("M6  hybrid — executor + LLM planner + controller, scorecard, governance (Sessions 11–12)", "hybrid"),
    ("M7  project — card, ready(), report, APIs, KPIs (Session 13)", "project"),
]


def toolbox(module: str | None = None):
    """Print every function in the course toolkit, grouped by course module. toolbox("deep_rl") for one module."""
    for title, short in _MODULE_TITLES:
        if module and module != short:
            continue  # Filter to one module when student passes e.g. toolbox("rag")
        mod = _sys.modules.get(f"{__name__}.{short}")  # Loaded submodule object
        print(title)
        if mod is None:
            print(f"   (needs TensorFlow: {_DEEP_RL_ERROR})\n")
            continue
        for name in mod.__all__:  # Each module declares its public API in __all__
            obj = getattr(mod, name)
            if isinstance(obj, (dict, list)):
                doc = f"{type(obj).__name__} constant"
            else:
                doc = ((obj.__doc__ or "").strip().splitlines() or [""])[0]  # First line of docstring
            print(f"   {name:<24} {doc[:100]}")
        print()
    print("Read any function: show_source(train_agent)  ·  Docs per module: help(dat5668.rag)")