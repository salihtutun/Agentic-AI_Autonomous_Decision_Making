# LLM-Decide-Template.py -- the LLM decide step of Session-11-12-Bike.ipynb in one file.
# Same names and same behaviour as the notebook (TODO 1-3, STOP 6-7): observe_text,
# SYSTEM_PROMPT, gemini_reply, local_reply, advice_text, parse_action, guardrail,
# llm_decide, llm_policy.  For YOUR project, change the parts marked  <-- YOURS.
# No key?  local_reply (a plain rule) answers instead and the source says "stand-in".
# The key is read from the environment (GEMINI_API_KEY or GOOGLE_API_KEY). Never paste it here.
import hashlib, json, os, re, time, urllib.error, urllib.request
from pathlib import Path

import numpy as np

# ---- 1. YOUR project facts ------------------------------------------------------------
ACTIONS = ["REMOVE", "KEEP", "ADD"]      # <-- YOURS: legal actions; KEEP = do nothing
CAP, MOVE, TRUCK_COST = 42, 10, 15.0     # <-- YOURS: docks, bikes per truck, $ per visit
FLOOR_BIKES, FLOOR_DOCKS = 5, 5          # <-- YOURS: the guardrail's limits
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")

# ---- 2. observe_text: numbers -> words (TODO 1) --------------------------------------
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def observe_text(row, bikes):            # <-- YOURS: row = this hour's features, known NOW
    sky = "raining" if row["rain"] > 0.1 else "dry"
    return (
        f"Station X, {DAYS[int(row['dow'])]} {int(row['hour']):02d}:00. "
        f"Bikes now: {bikes} of {CAP} docks ({bikes / CAP:.0%} full).\n"
        f"- Last hour: {int(row['dep_prev'])} rentals, {int(row['arr_prev'])} returns.\n"
        f"- Typical for this hour (same weekday, last 3 weeks): "
        f"{row['dep_typ']:.0f} rentals, {row['arr_typ']:.0f} returns.\n"
        f"- Typical net change (returns minus rentals) in the next two hours: "
        f"{row['net_typ_1']:+.0f}, then {row['net_typ_2']:+.0f}.\n"
        f"- Weather: {row['temp']:.0f} C, {sky}.\n"
        f"A truck visit moves {MOVE} bikes and costs ${TRUCK_COST:.0f}. "
        f"Choose ADD, REMOVE or KEEP for the next hour.")


# ---- 3. the system prompt: who the LLM is and what it must return -------------------
SYSTEM_PROMPT = (                                                       # <-- YOURS
    "You are the dispatch brain of a bike-share operator. "             # role
    "Each message is a briefing about one anonymous station. "
    "Your goal: keep the station neither empty nor full over the next hours, "   # goal
    "so riders can both rent a bike and return one, "
    "while paying for as few truck visits as possible. "
    'Reply with JSON only: {"action": "ADD" | "REMOVE" | "KEEP", '      # format
    '"reason": "one short sentence using only the numbers given"}. '
    "ADD = a truck brings bikes before the next hour. "                 # meanings
    "REMOVE = a truck takes bikes away. KEEP = do nothing. "
    "An empty station turns renters away and a full station turns returns away; "  # costs
    "both cost us money, and so does every truck visit. "
    "Think ahead: use the typical flows of the coming hours, not only the last hour. "
    "Use only the numbers in the briefing. "                            # limits
    "Do not guess the place, the date, or the future.")

# ---- 4. gemini_reply: words -> words (cached, retried, None on failure) -------------
LLM_CACHE_FILE = Path("llm_cache.json")  # <-- YOURS: one cache file per project
LLM_CACHE = json.loads(LLM_CACHE_FILE.read_text()) if LLM_CACHE_FILE.exists() else {}
LLM_STATS = {"gemini": 0, "stand-in": 0, "cached": 0, "invalid": 0}   # honesty counters
LLM_LATENCY = []                         # seconds per real API call (scorecard row)


def gemini_reply(text, retries=5):
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        return None                                       # no key -> stand-in
    fp = hashlib.sha1((GEMINI_MODEL + "\n" + SYSTEM_PROMPT + "\n" + text).encode()).hexdigest()
    if fp in LLM_CACHE:                                   # same briefing, no new bill
        LLM_STATS["cached"] += 1
        LLM_LATENCY.append(LLM_CACHE[fp]["latency"])
        return LLM_CACHE[fp]["reply"]
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
    }).encode()
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           f"{GEMINI_MODEL}:generateContent")
    for attempt in range(retries):
        request = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json", "x-goog-api-key": key})
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode())
            seconds = time.perf_counter() - t0
            reply = payload["candidates"][0]["content"]["parts"][0]["text"]
            LLM_CACHE[fp] = {"reply": reply, "latency": seconds}
            LLM_CACHE_FILE.write_text(json.dumps(LLM_CACHE))
            LLM_LATENCY.append(seconds)
            return reply
        except urllib.error.HTTPError as err:
            if err.code in (429, 503) and attempt < retries - 1:
                time.sleep(6 * (attempt + 1))             # busy -> wait, then retry
                continue
            return None
        except Exception:
            return None
    return None


# ---- 5. local_reply: the stand-in when there is no key (a plain rule, not an LLM) ----
def local_reply(row, bikes, advice=None):                 # <-- YOURS: your plain rule
    ahead = bikes + (row["arr_typ"] - row["dep_typ"]) + row["net_typ_1"]   # stock in ~2 h
    if ahead < 0.2 * CAP:
        action, why = "ADD", f"Typical flows leave about {ahead:.0f} of {CAP} bikes in two hours."
    elif ahead > 0.8 * CAP:
        action, why = "REMOVE", f"Typical flows leave about {ahead:.0f} of {CAP} bikes in two hours."
    elif advice is not None:
        action = ACTIONS[int(np.argmax(advice))]
        why = f"Stock looks fine ({bikes} bikes now), so I follow the advisor's preferred action."
    else:
        action, why = "KEEP", f"Stock looks fine ({bikes} bikes now)."
    return json.dumps({"action": action, "reason": why})


# ---- 6. advice_text: the Double DQN (or any model) as a TOOL RESULT in the prompt ----
def advice_text(q):                                       # q = 3 scores, one per action
    best = ACTIONS[int(np.argmax(q))]
    return (f"\nAdvisor tool (a Double DQN trained only on past months): "
            f"Q-values REMOVE {q[0]:+.2f}, KEEP {q[1]:+.2f}, ADD {q[2]:+.2f} "
            f"-> it prefers {best}. The advisor can be wrong; you decide.")


# ---- 7. parse_action: words -> one legal action (TODO 2) ----------------------------
def parse_action(reply):
    try:
        text = reply.strip() if isinstance(reply, str) else ""
        text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
        data = json.loads(text)
        action = str(data.get("action", "")).strip().upper()
        if action in ACTIONS:                             # only legal actions pass
            return action, str(data.get("reason", ""))[:200]
    except Exception:
        pass
    return "KEEP", "invalid reply \u2192 safe default"    # never dispatch on junk


# ---- 8. guardrail: a hard rule between the brain and the truck (TODO 3) -------------
def guardrail(action, row, bikes):                        # <-- YOURS: your limits
    if action == "REMOVE" and bikes - MOVE < FLOOR_BIKES:
        return "KEEP", (f"guard: removing {MOVE} would leave {max(bikes - MOVE, 0)} bikes "
                        f"(floor {FLOOR_BIKES})")
    if action == "ADD" and (CAP - bikes) - MOVE < FLOOR_DOCKS:
        return "KEEP", (f"guard: adding {MOVE} would leave {max(CAP - bikes - MOVE, 0)} "
                        f"free docks (floor {FLOOR_DOCKS})")
    return action, ""                                     # KEEP is never blocked


# ---- 9. llm_decide: briefing -> Gemini (or stand-in) -> parse_action ----------------
def llm_decide(row, bikes, advice=None):
    text = observe_text(row, bikes)
    if text is None:
        raise RuntimeError("observe_text returned None \u2014 finish TODO 1 first.")
    if advice is not None:
        text += advice_text(advice)                       # hybrid: the advisor's view
    reply = gemini_reply(text)
    if reply is not None:
        source = GEMINI_MODEL
        LLM_STATS["gemini"] += 1
    else:
        reply, source = local_reply(row, bikes, advice), "stand-in"
        LLM_STATS["stand-in"] += 1
    action, reason = parse_action(reply)
    if reason.startswith("invalid reply"):
        LLM_STATS["invalid"] += 1                         # count junk, never hide it
    return action, reason, source, text


# ---- 10. llm_policy: one policy per agent, same slot as every baseline --------------
def llm_policy(df, Q, use_advice, use_guard, audit):
    # policy(t, bikes) -> action index. use_advice: Q-values in the prompt.
    # use_guard: ENFORCE the guardrail (HYBRID); otherwise only log what it would block.
    def policy(t, bikes):
        row = df.iloc[t]
        advice = Q[t, bikes] if use_advice else None
        action, reason, source, text = llm_decide(row, bikes, advice)
        guarded, block_reason = guardrail(action, row, bikes)
        final = guarded if use_guard else action
        audit.append({"time": df.index[t].strftime("%a %H:%M"), "bikes": bikes,
                      "advisor": ACTIONS[int(np.argmax(Q[t, bikes]))],
                      "brain": action, "final": final, "would block": guarded != action,
                      "block reason": block_reason, "source": source,
                      "reason": reason, "briefing": text})
        return ACTIONS.index(final)
    return policy


# ---- 11. CHECKs: run this file to test the pieces (no key needed) -------------------
if __name__ == "__main__":
    # The Tue 17:00 hour of the bike run (Sep 2026, values rounded as in the slides).
    row = {"dow": 1, "hour": 17, "dep_prev": 18, "arr_prev": 3, "dep_typ": 44,
           "arr_typ": 12, "net_typ_1": -32, "net_typ_2": -9, "temp": 25, "rain": 1.0}
    q = np.array([6.24, 9.80, 13.06])                     # the advisor's Q-values at 12 bikes
    print(observe_text(row, 12) + advice_text(q))
    print(llm_decide(row, 12, q)[:3])
    cases = [('{"action": "ADD", "reason": "evening rush is coming"}', "ADD"),
             ('{"action": "remove", "reason": "x"}', "REMOVE"),
             ('```json\n{"action": "REMOVE", "reason": "fenced"}\n```', "REMOVE"),
             ('{"action": "KEEP"}', "KEEP"), ("I think we should ADD bikes!", "KEEP"),
             ('{"action": "TELEPORT", "reason": "magic"}', "KEEP"),
             ('{"action": "ADD"', "KEEP"), (None, "KEEP")]
    print("CHECK parse_action:",
          "PASS" if all(parse_action(r)[0] == w for r, w in cases) else "NOT YET")
    tests = [(("REMOVE", None, 30), "REMOVE"), (("REMOVE", None, 12), "KEEP"),
             (("REMOVE", None, 15), "REMOVE"), (("ADD", None, 10), "ADD"),
             (("ADD", None, 30), "KEEP"), (("ADD", None, 27), "ADD"),
             (("KEEP", None, 0), "KEEP"), (("KEEP", None, CAP), "KEEP")]
    print("CHECK guardrail:",
          "PASS" if all(guardrail(*a)[0] == w for a, w in tests) else "NOT YET")
    print("counters:", LLM_STATS)
