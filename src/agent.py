"""Part E: the care agent (Perceive -> Reason -> Act -> Observe) with tools and memory.

run_agent(message, session) returns {'answer', 'trace', ...}; every trace entry has the keys
thought, action, action_input and observation.

Rule table (documented in docs/agent_report.md; first matching validation rule wins, then routing rules):
  V1  message empty or whitespace only                     -> polite refusal, no tool
  V2  an order ID is present but malformed (not ORD+6 digits) -> polite refusal, no tool
  M1  memory question ("remind me", "my name", "what did I ask", "earlier", ...)
        -> answer from memory: key facts (name/order) and/or vector recall; no tool
  O1  a well-formed order ID is in the message
        -> get_order_details; if it returns an error -> polite refusal, no further tool
        -> else check_delay_compensation and predict_refund_risk (regardless of the ticket class)
  O2  no order ID in the message, it is about lateness or compensation (lateness words, or class late_delivery with
      confidence >= 0.5), and memory holds a last order ID
        -> same as O1 with the remembered order ID
  P1  no order tool ran (and not M1/G1) -> search_policy (the class label / question picks this path)
  P2  an order tool ran, the message is a question and its class is not late_delivery -> also search_policy
  G1  greeting or self-introduction (hi / hello / I am / my name is), at most 12 words, no question, no order ID and
      no lateness words -> greet using the key facts, no tool (checked before P1)
"""
import re

from src.llm import MIN_SCORE, NO_POLICY, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import TOOLS, is_valid_order_id

ORDER_TOKEN_RE = re.compile(r"\bORD\d+\b", re.IGNORECASE)
LATENESS_RE = re.compile(r"\b(late|later|delay|delayed|compensation|compensate|wait|waiting|credit)\b", re.I)
MEMORY_RE = re.compile(r"\b(remind me|my name|who am i|what did i (ask|say|tell)|earlier|which order (did )?i)\b", re.I)
NAME_Q_RE = re.compile(r"\b(my name|who am i)\b", re.I)
ORDER_Q_RE = re.compile(r"\bwhich order\b", re.I)
GREETING_RE = re.compile(r"^\s*(hi|hello|hey|good (morning|afternoon|evening))\b|\b(i am|i'm|my name is)\s+[A-Z]", re.I)
MIN_CLASS_CONFIDENCE = 0.5       # the ticket class counts as "about lateness" only at or above this confidence
QUESTION_RE = re.compile(r"\?|^\s*(what|how|when|where|why|who|which|can|could|is|are|do|does|will|should)\b", re.I)


def _step(trace, thought, action, action_input, observation):
    trace.append({"thought": thought, "action": action, "action_input": action_input, "observation": observation})
    return observation


def perceive(message):
    """Build the input dictionary: raw text, any order-ID-like token, and the ticket category."""
    text = "" if message is None else str(message)
    m = ORDER_TOKEN_RE.search(text)
    category, confidence = classify_ticket(text) if text.strip() else (None, 0.0)
    return {"text": text, "order_id": m.group(0).upper() if m else None, "category": category,
            "confidence": round(confidence, 4)}


def compensation_chunk(comp, details):
    delay, inr = comp["delay_min"], comp["compensation_inr"]
    head = (f"Order {comp['order_id']} was delivered with a delay of {delay} minutes (promised {comp['promised_eta_min']} "
            f"minutes, actual {comp['actual_delivery_min']} minutes).")
    if inr > 0:
        limit = 60 if inr == 100 else 30
        tail = (f" Under policy P01 a delay of {limit} minutes or more earns a wallet credit of INR {inr}, "
                f"added automatically within 24 hours.")
    elif delay > 0:
        tail = " This is below the 30-minute limit of policy P01, so the compensation is INR 0."
    else:
        tail = " It was not late, so policy P01 compensation is INR 0."
    return {"tag": "P01", "text": head + tail}


def run_agent(message, session=None):
    """Handle one customer message. `session` is a Memory (a new one is created when None)."""
    memory = session if session is not None else Memory()
    trace, tools_called = [], []
    inp = perceive(message)
    text = inp["text"]

    def refuse(reply, thought):
        if not trace:
            _step(trace, thought, "refuse", {"text": text}, "no tool called")
        if text.strip():
            memory.add_user_turn(text)
        memory.add_ai_turn(reply)
        return {"answer": reply, "trace": trace, "input": inp, "tools_called": tools_called,
                "memory": {"buffer_tokens": 0, "dropped_turns": 0, "recalled": [], "key_facts": dict(memory.key_facts)}}

    # ---------------- Reason: validate before acting
    if not text.strip():
        return refuse("Sorry, your message looks empty. Please type your question or your order ID and I will help.",
                      "V1: the message is empty, so there is nothing to act on.")
    if inp["order_id"] and not is_valid_order_id(inp["order_id"]):
        oid = inp["order_id"]
        return refuse(f"Sorry, {oid} is not a valid order ID. Order IDs are ORD followed by six digits, for example "
                      f"ORD000266. Please check it and send it again.",
                      f"V2: {oid} is not ORD followed by exactly six digits, so no tool may be called.")

    # memory: recall past turns and take the buffer view before storing this turn
    recalled = memory.recall(text, k=2)
    view, view_tokens, dropped = memory.history_for_prompt()
    remembered_order = memory.get_fact("last_order_id", None)
    memory.add_user_turn(text)

    is_memory_q = bool(MEMORY_RE.search(text))
    is_question = bool(QUESTION_RE.search(text))
    lateness_words = bool(LATENESS_RE.search(text))
    about_lateness = lateness_words or (inp["category"] == "late_delivery" and inp["confidence"] >= MIN_CLASS_CONFIDENCE)
    order_id = inp["order_id"]
    order_source = "message"
    if not order_id and not is_memory_q and about_lateness and remembered_order:
        order_id, order_source = remembered_order, "memory"
    is_greeting = (bool(GREETING_RE.search(text)) and not is_question and not order_id and not lateness_words
                   and len(text.split()) <= 12)

    chunks = []
    # ---------------- M1: memory questions
    if is_memory_q:
        facts = []
        if ORDER_Q_RE.search(text):
            facts.append(f"you complained about order {memory.get_fact('last_order_id', 'none on record')}")
        if NAME_Q_RE.search(text):
            facts.append(f"your name is {memory.get_fact('name', 'not known yet')}")
        if facts:
            obs = {"key_facts": dict(memory.key_facts)}
            _step(trace, "M1: memory question about stored facts, so I read the key facts dictionary.",
                  "read_key_facts", {"keys": ["last_order_id", "name"]}, obs)
            chunks.append({"tag": "MEMORY", "text": "From our conversation: " + " and ".join(facts) + "."})
        else:
            best = recalled[0] if recalled else None
            _step(trace, "M1: memory question about an earlier message, so I search the vector memory of past turns.",
                  "recall_vector_memory", {"query": text, "k": 2}, {"recalled": recalled})
            if best:
                chunks.append({"tag": "MEMORY", "text": f"Earlier, in turn {best['turn']}, you asked: \"{best['text']}\" "
                                                       f"(recalled with similarity {best['score']:.4f})."})
    # ---------------- O1 / O2: order tools
    elif order_id:
        rule = "O1" if order_source == "message" else "O2"
        why = (f"{rule}: the message contains the well-formed order ID {order_id}" if rule == "O1" else
               f"{rule}: no order ID in the message, but it is about lateness or compensation and memory holds {order_id}")
        if rule == "O2":
            _step(trace, "O2: the message has no order ID, so I take the last order ID from the key facts.",
                  "read_key_facts", {"keys": ["last_order_id"]}, {"last_order_id": order_id})
        details = _step(trace, why + ", so I look the order up first.", "get_order_details", {"order_id": order_id},
                        TOOLS["get_order_details"](order_id))
        tools_called.append("get_order_details")
        if "error" in details:
            reply = (f"Sorry, I could not find order {order_id} in our records. Please check the order ID "
                     f"and send it again, and I will look into it right away.")
            memory.add_ai_turn(reply)
            return {"answer": reply, "trace": trace, "input": inp, "tools_called": tools_called,
                    "memory": {"buffer_tokens": view_tokens, "dropped_turns": dropped, "recalled": recalled,
                               "key_facts": dict(memory.key_facts)}}
        comp = _step(trace, "The order exists, so I apply policy P01 to its delay.", "check_delay_compensation",
                     {"order_id": order_id}, TOOLS["check_delay_compensation"](order_id))
        risk = _step(trace, "A valid order ID is available, so I also score its refund risk with model v2.",
                     "predict_refund_risk", {"order_id": order_id}, TOOLS["predict_refund_risk"](order_id))
        tools_called += ["check_delay_compensation", "predict_refund_risk"]
        if is_question and inp["category"] != "late_delivery" and not about_lateness:
            pol = _step(trace, "P2: the message also asks a non-delay policy question, so I search the handbook.",
                        "search_policy", {"query": text}, TOOLS["search_policy"](text))
            tools_called.append("search_policy")
            if pol["results"] and pol["results"][0]["score"] >= MIN_SCORE:
                chunks += [{"tag": r["chunk_id"], "text": r["text"]} for r in pol["results"]]
        comp_chunk = compensation_chunk(comp, details)
        chunks = [comp_chunk] + chunks if not chunks else chunks + [comp_chunk]
        chunks.append({"tag": "TOOL", "text": f"refund risk {risk['risk_probability']} "
                                              f"(threshold {risk['risk_threshold']}, high risk: {risk['is_high_risk']}); "
                                              f"order details: {details}"})
    # ---------------- G1: greeting
    elif is_greeting:
        name, city = memory.get_fact("name", None), memory.get_fact("city", None)
        _step(trace, "G1: a greeting or self-introduction with no question, so no tool is needed; I note the key facts.",
              "read_key_facts", {"keys": ["name", "city"]}, {"key_facts": dict(memory.key_facts)})
        who = f" {name}" + (f" from {city}" if city else "") if name else ""
        chunks.append({"tag": "MEMORY", "text": f"Hello{who}, welcome to Swiggy Care. How can I help you with your order today?"})
    # ---------------- P1: policy question
    else:
        pol = _step(trace, f"P1: no order tool applies and the message (class {inp['category']}) needs a policy answer, "
                           f"so I search the handbook.", "search_policy", {"query": text}, TOOLS["search_policy"](text))
        tools_called.append("search_policy")
        if pol.get("results") and pol["results"][0]["score"] >= MIN_SCORE:
            chunks += [{"tag": r["chunk_id"], "text": r["text"]} for r in pol["results"]]

    # ---------------- Observe: prompt with key facts, buffer view and recalled turns -> mock LLM
    history = ("Key facts: " + memory.key_facts_text() + "\nRecent turns (buffer view):\n" +
               "\n".join(f"{t['role']}: {t['text']}" for t in view) +
               "\nRecalled turns: " + "; ".join(f"turn {r['turn']} ({r['score']:.4f}): {r['text']}" for r in recalled))
    prompt = build_prompt(text, chunks, history)
    reply = mock_llm(prompt)
    _step(trace, "I have the observations, so I build the prompt and ask the mock LLM for the grounded answer.",
          "mock_llm", {"context_tags": [c["tag"] for c in chunks] or ["INSUFFICIENT"]}, reply)
    memory.add_ai_turn(reply)
    return {"answer": reply, "trace": trace, "input": inp, "tools_called": tools_called, "prompt": prompt,
            "memory": {"buffer_tokens": view_tokens, "dropped_turns": dropped, "recalled": recalled,
                       "key_facts": dict(memory.key_facts)}}


__all__ = ["run_agent", "perceive", "Memory", "NO_POLICY"]
