"""Module 7 — The final project: from a business idea to an evaluated agent (Session 13).

    card = project_card()                      # fill: problem, data, family, loop, baseline, metrics, governance
    ready(card)                                # the checklist before you present
    print(report_skeleton(card))               # Markdown skeleton for Report-Template.md
    rows = get_json("https://api.frankfurter.app/latest?from=USD")   # a free public API as a tool (no key)
    max_drawdown(wealth_path(returns))         # finance KPIs for portfolio-style desks
Rules: a prediction-only notebook is not the project; a fitted ML model may be a TOOL inside the loop;
evaluate against a baseline over more than one seed; explain results in your own words.
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np

__all__ = ["project_card", "ready", "report_skeleton", "get_json", "post_json", "wealth_path", "max_drawdown",
           "summarize_runs", "FREE_APIS"]

# Starter URLs for live-data projects (tools inside the loop, not the agent itself)
FREE_APIS = {
    "Frankfurter (FX rates)": "https://api.frankfurter.app/latest?from=USD",
    "Open-Meteo (weather)": "https://api.open-meteo.com/v1/forecast?latitude=38.63&longitude=-90.2&daily=temperature_2m_max",
    "Nager.Date (holidays)": "https://date.nager.at/api/v3/PublicHolidays/2026/US",
    "Treasury Fiscal Data": "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v2/accounting/od/avg_interest_rates",
    "Catalog of more": "https://github.com/public-apis/public-apis",
}


def project_card():
    """Empty project card (same fields as the Session 13 checklist)."""
    return {
        "problem": "",                       # the business decision, in one sentence
        "data": "",                          # simulated / public / live API (name it; synthetic = less credit)
        "family": "",                        # "LLM", "RL", or "hybrid"
        "loop": {"state": "", "action": "", "reward": "", "next_state": "", "human_checkpoint": ""},
        "approaches": [],                    # e.g. ["base-stock rule", "Double DQN", "LLM exception planner"]
        "baseline": "",                      # the rule a manager would use
        "metrics": {"task_success": None, "cost": None, "latency": None, "safety": None, "kpi": None},
        "governance": {"checkpoint": "", "audit": "", "privacy": "", "buy_vs_build": ""},
    }


def ready(project, verbose=True):
    """True when the loop, a baseline, metrics, and governance are filled (Session 13)."""
    missing = []
    if not project.get("problem"):
        missing.append("business problem")
    if not project.get("data"):
        missing.append("data (public, API, or simulated)")
    if project.get("family") not in {"LLM", "RL", "hybrid"}:
        missing.append("family (LLM / RL / hybrid)")
    if any(not str(v).strip() for v in project.get("loop", {}).values()):
        missing.append("agent loop")
    if not project.get("baseline"):
        missing.append("baseline")
    if any(v is None for v in project.get("metrics", {}).values()):
        missing.append("metrics")
    if any(not str(v).strip() for v in project.get("governance", {}).values()):
        missing.append("governance")
    if len(project.get("approaches", [])) < 2:
        missing.append("at least two distinct approaches (more approaches = more credit)")
    if verbose:
        print("Checklist complete. Practice the 7 minutes out loud." if not missing
              else "Still missing: " + ", ".join(missing))
    return not missing


def report_skeleton(project):
    """A Markdown skeleton that follows Report-Template.md, pre-filled from the card."""
    loop = project.get("loop", {})
    gov = project.get("governance", {})
    metrics = project.get("metrics", {})
    lines = [
        "# Project report", "",
        "## 1. Business problem", project.get("problem", "") or "_one sentence_", "",
        "## 2. Data", project.get("data", "") or "_dataset / API and why it fits_", "",
        f"## 3. Agent family: {project.get('family', '')}", "",
        "## 4. The loop",
        f"- **State (features in):** {loop.get('state', '')}",
        f"- **Actions (outputs):** {loop.get('action', '')}",
        f"- **Reward:** {loop.get('reward', '')}",
        f"- **Next state from:** {loop.get('next_state', '')}",
        f"- **Human checkpoint:** {loop.get('human_checkpoint', '')}", "",
        "## 5. Approaches compared", *[f"- {a}" for a in project.get("approaches", [])], "",
        f"## 6. Baseline: {project.get('baseline', '')}", "",
        "## 7. Evaluation (same days / seeds for every row)", "| metric | value |", "| --- | --- |",
        *[f"| {k} | {v} |" for k, v in metrics.items()], "",
        "_Explain the results in your own words: what improved, what did not, and why._", "",
        "## 8. Governance",
        *[f"- **{k}:** {v}" for k, v in gov.items()], "",
        "## 9. Deploy call", "_deploy / shadow mode / do not deploy — and the override_",
    ]
    return "\n".join(lines)


def get_json(url, timeout=15, headers=None):
    """GET a public API and parse JSON (a tool inside your loop — not the agent)."""
    req = urllib.request.Request(url, headers={"User-Agent": "dat5668-course-toolkit", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def post_json(url, payload, timeout=15, headers=None):
    """POST JSON to an API and parse the JSON reply."""
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json",
                                                          "User-Agent": "dat5668-course-toolkit", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wealth_path(returns, start=1.0):
    """Cumulative wealth from simple period returns."""
    return start * np.cumprod(1.0 + np.asarray(returns, dtype=float))  # Compounded portfolio value


def max_drawdown(wealth):
    """Largest peak-to-trough fall (negative number, e.g. -0.0561)."""
    w = np.asarray(wealth, dtype=float)
    peaks = np.maximum.accumulate(w)  # Running maximum wealth seen so far
    return float(np.min(w / peaks - 1.0))  # Worst relative drop from any prior peak


def summarize_runs(results: dict):
    """results = {"approach": [score_seed1, score_seed2, ...]} -> mean ± std table (report more than one seed)."""
    print(f"{'approach':<28} {'mean':>8} {'± std':>8} {'n':>3}")
    out = {}
    for name, vals in results.items():
        vals = np.asarray(vals, dtype=float)
        out[name] = (float(vals.mean()), float(vals.std()), len(vals))
        print(f"{name:<28} {out[name][0]:8.3f} {out[name][1]:8.3f} {out[name][2]:3d}")
    return out