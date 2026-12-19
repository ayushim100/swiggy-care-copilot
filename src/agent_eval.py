"""Part E: run the scripted 12-turn session, the 8 single-message scenarios and the invalid-input cases.

Run from the repository root:  python -m src.agent_eval
Prints the transcript and tables used in docs/agent_report.md (also saved to models/agent_output.md).
"""
import json
import os
import re

import pandas as pd

from src.agent import run_agent
from src.memory import Memory

SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", {"delay": 104, "inr": 100, "policy": "P01"}),
    ("Order ORD000047 arrived late", {"delay": 58, "inr": 50, "policy": "P01"}),
    ("ORD000009 reached after a long wait", {"delay": 30, "inr": 50, "policy": "P01"}),
    ("ORD000001 was a bit late", {"delay": 29, "inr": 0}),
    ("ORD000002 was fine, just checking the status", {"delay": 8, "inr": 0}),
    ("ORD999999 never reached me", {"tools": ["get_order_details"], "refuse": True}),
    ("Where is ORD00026?", {"tools": [], "refuse": True}),
    ("How long does a card refund take?", {"tools": ["search_policy"], "policy": "P02"}),
]
INVALID = ["Where is ORD00026?", "   ", "ORD999999 never reached me"]


def compensation_obs(res):
    for t in res["trace"]:
        if t["action"] == "check_delay_compensation":
            return t["observation"]
    return None


def check_scenario(res, exp):
    comp = compensation_obs(res)
    ok = True
    if "delay" in exp:
        ok &= comp is not None and comp["delay_min"] == exp["delay"] and comp["compensation_inr"] == exp["inr"]
        ok &= f"delay of {exp['delay']} minutes" in res["answer"]
    if "policy" in exp:
        ok &= res["answer"].endswith(f"[{exp['policy']}]")
    if "tools" in exp:
        ok &= res["tools_called"] == exp["tools"]
    if exp.get("refuse"):
        ok &= res["answer"].startswith("Sorry")
    return ok


def main():
    lines = []

    def out(*p):
        s = " ".join(str(x) for x in p)
        print(s)
        lines.append(s)

    # ---------------- scripted session
    mem = Memory()
    out("## Scripted 12-turn session (one Memory)")
    rows = []
    for i, msg in enumerate(SESSION, 1):
        r = run_agent(msg, mem)
        m = r["memory"]
        memory_used = [t["action"] for t in r["trace"] if t["action"] in ("read_key_facts", "recall_vector_memory")]
        out(f"\n### Turn {i}\n- User: {msg}\n- Category: {r['input']['category']} ({r['input']['confidence']})"
            f"\n- Thought: {r['trace'][0]['thought']}"
            f"\n- Tools called: {', '.join(r['tools_called']) or 'none'}"
            f"\n- Memory components used: {', '.join(memory_used) or 'none'}"
            f"\n- Buffer view: {m['buffer_tokens']} tokens (limit 150); older turns dropped from view: "
            f"{'yes (' + str(m['dropped_turns']) + ' turns)' if m['dropped_turns'] else 'no'}"
            f"\n- Recalled turns: " + ("; ".join(f"turn {x['turn']} (score {x['score']}): {x['text']}" for x in m["recalled"]) or "none")
            + f"\n- Key facts after turn: {json.dumps(m['key_facts'])}"
            f"\n- Answer: {r['answer']}")
        rows.append({"turn": i, "tools": ", ".join(r["tools_called"]) or "none",
                     "memory": ", ".join(memory_used) or "-", "buffer tokens": m["buffer_tokens"],
                     "dropped": m["dropped_turns"], "answer tag": (re.findall(r"\[(\w+)\]$", r["answer"]) or ["-"])[0]})
    out("\n" + pd.DataFrame(rows).to_markdown(index=False))
    out(f"\nbuffer holds {len(mem.buffer)} entries in total; vector memory holds {len(mem.vectors)} user turns")

    # ---------------- scenarios
    out("\n## Scenario evaluation (fresh Memory each)")
    srows = []
    for i, (msg, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        comp = compensation_obs(r)
        srows.append({"#": i, "message": msg, "tools called": ", ".join(r["tools_called"]) or "none",
                      "delay (min)": comp["delay_min"] if comp else "-",
                      "compensation (INR)": comp["compensation_inr"] if comp else "-",
                      "answer": r["answer"], "matches expected": check_scenario(r, exp)})
    out(pd.DataFrame(srows).to_markdown(index=False))

    # ---------------- invalid inputs with traces
    out("\n## Invalid-input cases (full trace)")
    for msg in INVALID:
        r = run_agent(msg, Memory())
        out(f"\n- Message: {msg!r}\n- Tools called: {r['tools_called'] or 'none'}\n- Answer: {r['answer']}")
        out("- Trace:\n```json\n" + json.dumps(r["trace"], indent=1, default=str) + "\n```")

    # ---------------- one full trace of a normal turn
    r = run_agent("ORD000266 was delivered so late, what do I get?", Memory())
    out("\n## Example full trace (scenario 1)\n```json\n" + json.dumps(r["trace"], indent=1, default=str) + "\n```")
    with open(os.path.join("models", "agent_output.md"), "w", encoding="utf-8") as f:
        f.write("# Output of `python -m src.agent_eval`\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
