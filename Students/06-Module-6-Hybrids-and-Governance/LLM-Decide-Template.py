# LLM-Decide-Template.py -- the LLM decide step for ANY project (bike example inside).
# Same pieces as Session-11-12-Bike.ipynb: observe_text, prompt, call_llm,
# parse_action, guardrail, llm_decide.  Change the parts marked  <-- YOURS.
# No key?  It runs with a transparent stand-in rule and says so (source column).
# The key is read from the environment (GEMINI_API_KEY). Never paste it here.
import os, json, re, time, hashlib, urllib.request, urllib.error

# ---- 1. YOUR project facts ------------------------------------------------
ACTIONS = ["REMOVE", "KEEP", "ADD"]     # <-- YOURS: legal actions, exact spelling
SAFE = "KEEP"                           # <-- YOURS: the do-nothing default
CAP, MOVE, FLOOR = 42, 10, 5            # <-- YOURS: constants of your problem

# ---- 2. observe_text: state -> words --------------------------------------
def observe_text(s):                    # s = facts known NOW (a dict)
    return (
        f"Station X, {s['weekday']} {s['hour']:02d}:00. "
        f"Bikes now: {s['bikes']} of {CAP} docks.\n"
        f"- Typical net change next two hours: "
        f"{s['net1']:+.0f}, then {s['net2']:+.0f}.\n"
        f"A truck moves {MOVE} bikes. "
        f"Choose {', '.join(ACTIONS)}.")

# ---- 2b. the system prompt: who the LLM is and what it must return ---------
SYSTEM_PROMPT = (
    "You are the dispatch brain of a bike-share operator. "         # role
    "Goal: keep the station neither empty nor full, "               # goal
    "with as few truck visits as possible. "
    'Reply with JSON only: {"action": "ADD" | "REMOVE" | "KEEP", '  # format
    '"reason": "one short sentence using only the numbers given"}. '
    "ADD = a truck brings bikes. REMOVE = a truck takes bikes. "    # meanings
    "KEEP = do nothing. Empty and full both cost money. "           # costs
    "Use only the numbers in the briefing.")                        # limit

# ---- 3. call_llm: words -> words (cached, retries, None on failure) --------
CACHE = {}                                          # same briefing, no new bill
def call_llm(text, model="gemini-3.5-flash-lite", retries=3):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None                                 # no key -> stand-in
    fp = hashlib.sha1((model + SYSTEM_PROMPT + text).encode()).hexdigest()
    if fp in CACHE:
        return CACHE[fp]
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": text}]}],
        "generationConfig": {"temperature": 0,
                             "responseMimeType": "application/json"}}).encode()
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           f"{model}:generateContent")
    for k in range(retries):
        req = urllib.request.Request(url, data=body, headers={
            "Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                payload = json.loads(r.read().decode())
            reply = payload["candidates"][0]["content"]["parts"][0]["text"]
            CACHE[fp] = reply
            return reply
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):                # busy -> wait, then retry
                time.sleep(6 * (k + 1))
                continue
            return None
        except Exception:
            return None
    return None

def stand_in(s):                                    # <-- YOURS: a plain rule
    ahead = max(0, s["bikes"] + s["net1"])          # stock in about 1-2 hours
    a = "ADD" if ahead < 0.2 * CAP else "REMOVE" if ahead > 0.8 * CAP else SAFE
    return json.dumps({"action": a, "reason": f"about {ahead:.0f} bikes soon"})

# ---- 4. parse_action: words -> one legal action ---------------------------
def parse_action(reply):
    try:
        t = reply.strip() if isinstance(reply, str) else ""
        t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.MULTILINE).strip()
        d = json.loads(t)
        a = str(d.get("action", "")).strip().upper()
        if a in ACTIONS:                            # only legal actions pass
            return a, str(d.get("reason", ""))[:200]
    except Exception:
        pass
    return SAFE, "invalid reply -> safe default"    # never act on junk

# ---- 5. guardrail: a hard rule between the brain and the action ------------
def guardrail(a, s):                                # <-- YOURS: your limits
    if a == "REMOVE" and s["bikes"] - MOVE < FLOOR:
        return SAFE, f"guard: would leave {max(s['bikes'] - MOVE, 0)} bikes"
    if a == "ADD" and (CAP - s["bikes"]) - MOVE < FLOOR:
        return SAFE, "guard: would leave too few free docks"
    return a, ""                                    # SAFE is never blocked

# ---- 6. llm_decide: the glue -- one call, one decision ---------------------
def llm_decide(s):
    text = observe_text(s)
    reply, source = call_llm(text), "gemini"
    if reply is None:
        reply, source = stand_in(s), "stand-in"
    proposed, reason = parse_action(reply)
    final, blocked = guardrail(proposed, s)
    return {"action": final, "proposed": proposed, "reason": reason,
            "blocked": blocked, "source": source, "briefing": text}

# ---- 7. CHECKs: run this file to test the pieces ---------------------------
if __name__ == "__main__":
    s = {"weekday": "Tuesday", "hour": 17, "bikes": 12, "net1": -32, "net2": -9}
    out = llm_decide(s)
    print(out["briefing"])
    print({k: v for k, v in out.items() if k != "briefing"})
    cases = [('{"action": "ADD", "reason": "x"}', "ADD"),
             ('{"action": "remove"}', "REMOVE"),
             ('```json\n{"action": "REMOVE"}\n```', "REMOVE"),
             ('{"action": "KEEP"}', "KEEP"),
             ("I think ADD!", "KEEP"), ('{"action": "TELEPORT"}', "KEEP"),
             ('{"action": "ADD"', "KEEP"), (None, "KEEP")]
    print("CHECK parse_action:",
          "PASS" if all(parse_action(r)[0] == w for r, w in cases) else "NOT YET")
    g = [(("REMOVE", {"bikes": 12}), "KEEP"), (("REMOVE", {"bikes": 15}), "REMOVE"),
         (("ADD", {"bikes": 30}), "KEEP"), (("ADD", {"bikes": 27}), "ADD"),
         (("KEEP", {"bikes": 0}), "KEEP")]
    print("CHECK guardrail:",
          "PASS" if all(guardrail(*a)[0] == w for a, w in g) else "NOT YET")
