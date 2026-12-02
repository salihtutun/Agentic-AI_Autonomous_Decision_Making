"""Module 1 — The agent loop and the tool-using (LLM-based) agent (Sessions 1–2).

observe (state s) -> decide (policy) -> act (action a) -> feedback (reward r, next state s').
A chatbot that only writes text never sends `a` into an environment and never takes `r`: it is not an agent.

Generic pieces:
    tools = ToolBox(); tools.register("lookup_order", "Read the order record.", lookup_order)
    result = run_tool_agent(case, tools, decide=my_decide)            # LLM-style: call tools, then finish
    decide = with_fallback(gemini_decider(...), my_local_decide)       # optional live Gemini in the decide step
    ledger = run_queue(queue, agent=..., reward_fn=...)                # the loop over a morning of cases
Course example: refund_desk_example()
"""
from __future__ import annotations

import json  # Gemini requests and responses are JSON
import os  # Read API keys from environment (never hard-code in notebooks)
import urllib.request  # HTTP call to Google Gemini without extra packages

__all__ = ["ToolBox", "run_tool_agent", "gemini_decider", "with_fallback", "run_queue", "refund_desk_example"]


class ToolBox:
    """A registry of tools the agent may call. The amount, the rule, the record: always from a tool, never invented."""

    def __init__(self):
        self.tools = {}  # name -> {description, fn}

    def register(self, name, description, fn):
        """Add a tool. fn(case, **args) -> result."""
        self.tools[name] = {"description": description, "fn": fn}
        return self  # Fluent style: chain .register() calls

    def schema(self):
        """{name: description} — what a language model is allowed to call (plus 'finish')."""
        out = {name: t["description"] for name, t in self.tools.items()}
        # "finish" is the special tool meaning: stop calling tools and return final action + reason
        out["finish"] = "Stop and return the final action and a one-sentence reason from the tool results."
        return out

    def run(self, name, case, **args):
        if name not in self.tools:
            raise ValueError(f"Unknown tool {name!r}. Allowed: {list(self.tools)}")
        return self.tools[name]["fn"](case, **args)  # Delegate to the student's Python function


def run_tool_agent(case, tools: ToolBox, decide, max_steps: int = 6, verbose: bool = False):
    """LLM-style agent loop on one case.

    decide(case, memory, schema) -> {"tool": name, "args": {...}}  or  {"tool": "finish", "action": ..., "reason": ...}
    memory is the list of {"tool", "args", "result"} so far. Exceeding the step budget escalates.
    """
    memory = []  # Audit trail of tool calls for this case
    for _ in range(max_steps):
        decision = decide(case, memory, tools.schema())  # Policy / LLM picks next tool or finish
        if decision is None:
            return {"action": "escalate", "reason": "decide step returned nothing", "steps": memory}
        if decision["tool"] == "finish":
            out = {"action": decision.get("action"), "reason": decision.get("reason", ""), "steps": memory,
                   "source": getattr(decide, "source", getattr(decide, "__name__", "decide"))}
            if verbose:
                print("finish →", out["action"], "|", out["reason"])
            return out
        args = decision.get("args", {})
        result = tools.run(decision["tool"], case, **args)  # Act: run the chosen tool in the environment
        memory.append({"tool": decision["tool"], "args": args, "result": result})  # Observe tool output
        if verbose:
            print("tool", decision["tool"], args, "→", result)
    # Step budget exhausted — safe default is human escalation, not a random guess
    return {"action": "escalate", "reason": "Agent exceeded its step budget.", "steps": memory, "source": "budget"}


def gemini_decider(instruction: str, allowed_actions, model: str | None = None, timeout: int = 12):
    """Return a decide(case, memory, schema) that asks Google Gemini (free tier) for the next tool call.

    Needs GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment / Colab secrets. Returns None on any problem,
    so wrap it with with_fallback(...) and the class never waits on a key. Never put a key in a notebook.
    """
    allowed_actions = list(allowed_actions)  # Copy so caller's list is not mutated

    def decide(case, memory, schema):
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            return None  # Signals with_fallback to use the local rule instead
        name = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        prompt = {
            "instruction": instruction + " Reply with JSON only: {\"tool\": <name from schema>, \"args\": {}, "
                           "\"action\": <one of allowed_actions, only if tool is finish>, \"reason\": <one sentence>}. "
                           "Do not invent numbers. Do not name a tool that is not in the schema.",
            "allowed_actions": allowed_actions, "schema": schema, "case": case, "memory": memory,
        }
        body = json.dumps({"contents": [{"role": "user", "parts": [{"text": json.dumps(prompt, default=str)}]}],
                           "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}}).encode()
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{name}:generateContent"
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode())
            decision = json.loads(payload["candidates"][0]["content"]["parts"][0]["text"])
        except Exception:
            return None  # Network, parse, or API errors → fall back locally
        if not isinstance(decision, dict) or decision.get("tool") not in schema:
            return None  # Hallucinated tool name is rejected
        if decision["tool"] == "finish" and decision.get("action") not in allowed_actions:
            return None  # Final action must be from the business-approved list
        decision.setdefault("args", {})
        return decision

    decide.source = "gemini"  # Tag for logging which decider actually ran
    return decide


def with_fallback(primary, fallback):
    """decide that tries `primary` (e.g. Gemini) and falls back to `fallback` (a local rule) when it returns None."""

    def decide(case, memory, schema):
        out = primary(case, memory, schema) if primary is not None else None
        if out is not None:
            decide.source = getattr(primary, "source", "primary")
            return out
        decide.source = getattr(fallback, "source", "local stand-in")
        return fallback(case, memory, schema)  # Deterministic classroom demo when API is off

    decide.source = "?"
    return decide


def run_queue(queue, agent, reward_fn, apply_fn=None, verbose: bool = True):
    """The loop over a morning of cases: s = next case, a = agent(s), r = reward_fn(s, a), s' = the next case.

    agent(case) -> dict with at least "action". reward_fn(case, decision) -> float.
    apply_fn(case, decision) optional: change the environment (status, ledger) so a revisit is not the same s.
    Returns {"total_reward", "history"}.
    """
    history, total = [], 0.0
    for i, case in enumerate(queue):
        decision = agent(case)  # One full tool-agent episode per ticket
        r = float(reward_fn(case, decision))  # Business KPI: did we refund correctly?
        if apply_fn is not None:
            apply_fn(case, decision)  # Optional: mark ticket resolved so state changes
        total += r
        nxt = queue[i + 1] if i + 1 < len(queue) else "(queue empty)"
        history.append({"s": case, "a": decision.get("action"), "r": r, "s_next": nxt})
        if verbose:
            cid = case.get("id", i) if isinstance(case, dict) else case
            print(f"s={cid!s:<8} a={decision.get('action')!s:<10} r={r:+.1f}")
    if verbose:
        print("total reward", total)
    return {"total_reward": total, "history": history}


def refund_desk_example():
    """Session 1 refund desk as a ready example: (tickets, tools, local_decide, reward_fn)."""
    tickets = [
        {"id": "A", "text": "Item arrived cracked", "order_age_days": 12, "order_total": 80},
        {"id": "B", "text": "Changed my mind", "order_age_days": 10, "order_total": 40},
        {"id": "C", "text": "Screen is cracked", "order_age_days": 45, "order_total": 200},
    ]
    policy = {"damaged": {"max_age_days": 30, "outcome": "refund"},
              "changed mind": {"max_age_days": 0, "outcome": "refuse"}}

    def lookup_policy(case):
        text = case["text"].lower()
        if "crack" in text:
            return policy["damaged"]
        if "changed my mind" in text:
            return policy["changed mind"]
        return None  # No matching rule → escalate path in local_decide

    tools = ToolBox()
    tools.register("lookup_policy", "Read the refund rule for this ticket text.", lookup_policy)
    tools.register("lookup_amount", "Read the order total from the system of record.", lambda case: case["order_total"])

    def local_decide(case, memory, schema):
        called = [m["tool"] for m in memory]
        if "lookup_policy" not in called:
            return {"tool": "lookup_policy"}  # Always read policy before deciding
        if "lookup_amount" not in called:
            return {"tool": "lookup_amount"}
        rule = next(m["result"] for m in memory if m["tool"] == "lookup_policy")
        if rule is None:
            return {"tool": "finish", "action": "escalate", "reason": "No policy tool matched the ticket."}
        if case["order_age_days"] <= rule["max_age_days"] and rule["outcome"] == "refund":
            return {"tool": "finish", "action": "refund", "reason": f"Policy allows a refund within {rule['max_age_days']} days."}
        return {"tool": "finish", "action": "refuse", "reason": "Policy tool does not allow this refund."}

    local_decide.source = "local stand-in"

    def reward_fn(case, decision):
        rule = lookup_policy(case)
        allowed = rule is not None and rule["outcome"] == "refund" and case["order_age_days"] <= rule["max_age_days"]
        if decision["action"] == "refund":
            return 0.0 if allowed else -float(case["order_total"])     # leakage: wrongful refund costs order value
        return 0.0 if not allowed else -1.0                              # refused a refund policy allows

    return tickets, tools, local_decide, reward_fn