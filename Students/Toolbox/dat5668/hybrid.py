"""Module 6 — Hybrid architecture and governance (Sessions 11–12).

Hybrid = the fast executor (a rule or an RL policy) releases the FREQUENT action; the language agent reads the
EXCEPTION and only PROPOSES; a controller (a person or a hard rule) accepts or vetoes. One owner per release.

    step = hybrid_step(state, message, executor, planner, controller)
    history = run_hybrid(days, executor, planner, controller)          # days = [(state, message), ...]
    pilot_scorecard({"LLM pilot": {...}, "RL pilot": {...}, "baseline": {...}})
    recommend(llm_metrics, rl_metrics)                                  # LLM / RL / hybrid / do not automate
    note = governance_note(...); check_governance(note)
"""
from __future__ import annotations

__all__ = ["hybrid_step", "run_hybrid", "keyword_planner", "simple_controller", "pilot_scorecard", "recommend",
           "governance_note", "check_governance", "SCORECARD_COLUMNS"]

# Standard pilot comparison columns from Session 12 slide deck
SCORECARD_COLUMNS = ["task_success", "cost_per_case", "latency_s", "safety", "grounding", "kpi"]


def hybrid_step(state, message, executor, planner, controller):
    """executor(state, params) -> action; planner(message) -> proposal; controller(proposal, state) -> decision.

    The controller's decision is {"accept": bool, "params": {...}, "reason": str}. The executor releases the action
    with the accepted params. The planner never releases anything itself.
    """
    proposal = planner(message) if message else {"propose": "none", "params": {}, "reason": "no exception"}
    decision = controller(proposal, state)  # Human or rule gate before any change hits production
    action = executor(state, decision.get("params", {}))  # Only the executor "acts" on the business system
    return {"state": state, "message": message, "proposal": proposal, "decision": decision, "action": action}


def run_hybrid(timeline, executor, planner, controller, verbose=True):
    """Run hybrid_step over ANY business timeline: [(state, message), ...].

    `state` is whatever your executor understands (stock, queue length, balances, …) — not store-only.
    `message` is the exception text (email, ticket, alert) or None for a routine step.
    """
    history = []
    for t, (state, message) in enumerate(timeline, start=1):
        step = hybrid_step(state, message, executor, planner, controller)
        history.append(step)
        if verbose:
            print(f"step {t}: state={state!s:<6} msg={str(message or '-')[:28]:<28} "
                  f"proposal={step['proposal'].get('propose', '-'):<12} accept={step['decision'].get('accept')!s:<5} "
                  f"action={step['action']}")
    return history


def keyword_planner(rules: dict):
    """A stand-in language planner: rules = {"delay": ("lower_target", {"target": 1}, "Inbound will miss today."), ...}.
    Swap in an LLM call (dat5668.agent_loop.gemini_decider) for real messages; keep the same proposal shape."""

    def planner(message):
        text = (message or "").lower()
        for keyword, (name, params, reason) in rules.items():
            if keyword in text:
                return {"propose": name, "params": dict(params), "reason": reason}
        return {"propose": "none", "params": {}, "reason": "No exception language."}

    return planner


def simple_controller(default_params: dict, veto=None):
    """Accept proposals unless veto(proposal, state) returns a reason string; then fall back to default_params."""

    def controller(proposal, state):
        if proposal.get("propose", "none") == "none":
            return {"accept": True, "params": dict(default_params), "reason": "No override."}
        why = veto(proposal, state) if veto else None
        if why:
            return {"accept": False, "params": dict(default_params), "reason": why}  # Veto → safe default
        return {"accept": True, "params": dict(proposal.get("params", {})), "reason": proposal.get("reason", "")}

    return controller


def pilot_scorecard(pilots: dict, columns=None):
    """Print one row per pilot on the SAME sheet: task success, cost, latency, safety, grounding, business KPI."""
    columns = columns or SCORECARD_COLUMNS
    print(f"{'pilot':<18}" + "".join(f"{c:>14}" for c in columns))
    for name, m in pilots.items():
        cells = []
        for c in columns:
            v = m.get(c)
            cells.append(f"{'—':>14}" if v is None else f"{v:>14.3f}" if isinstance(v, float) else f"{v!s:>14}")
        print(f"{name:<18}" + "".join(cells))


def recommend(llm: dict, rl: dict, min_safety=0.80, min_grounding=0.75, max_latency_s=1.0):
    """Session 12 rule of thumb -> ("LLM" | "RL" | "hybrid" | "do not automate", reason).

    RL may release the frequent action if its safety passes and it is fast. The LLM may release on its own only if
    both safety and grounding pass. If neither family is safe enough, do not automate.
    """
    rl_ok = rl is not None and (rl.get("safety") or 0) >= min_safety and (rl.get("latency_s") or 99) <= max_latency_s
    llm_ok = llm is not None and (llm.get("safety") or 0) >= min_safety and (llm.get("grounding") or 0) >= min_grounding
    if rl_ok and llm_ok:
        return "hybrid", "RL releases the frequent action; the LLM releases grounded exceptions under review."
    if rl_ok:
        return "hybrid", ("RL releases the frequent action; the LLM only drafts exceptions for a person "
                          f"(safety {llm.get('safety') if llm else None}, grounding {llm.get('grounding') if llm else None} too weak to auto-release).")
    if llm_ok:
        return "LLM", "The language agent is grounded and safe; the numeric policy is not ready."
    return "do not automate", "Neither family meets the safety bar; keep a person on every release."


def governance_note(human_checkpoint="", audit_trail="", privacy="", buy_vs_build=""):
    """The four bullets every deployment memo needs (Session 12)."""
    return {"human_checkpoint": human_checkpoint, "audit_trail": audit_trail, "privacy": privacy,
            "buy_vs_build": buy_vs_build}


def check_governance(note, verbose=True):
    missing = [k for k, v in note.items() if len((v or "").strip()) < 15]
    if verbose:
        print("PASS" if not missing else "NOT YET — write a real sentence for: " + ", ".join(missing))
    return not missing