# Care agent report (Part E)

Everything below comes from `python -m src.agent_eval` (full output, including JSON traces, in `models/agent_output.md`).
Code: `src/tools.py` (four tools), `src/memory.py` (`Memory`), `src/agent.py` (`run_agent`).

## 1. Tools (`src/tools.py`)

| tool | what it does | returns |
|---|---|---|
| `get_order_details(order_id)` | Looks the order up in `data/processed/orders_clean.csv` | `order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level`, or `{"error": ...}` if the ID is not `ORD` + exactly six digits or is not found |
| `check_delay_compensation(order_id)` | Applies P01 exactly: delay ≥ 60 min → INR 100, delay ≥ 30 min → INR 50, otherwise INR 0 | `order_id, promised_eta_min, actual_delivery_min, delay_min, compensation_inr, policy_id="P01"`, or the error |
| `predict_refund_risk(order_id)` | Builds the order's features with the Part A functions (`build_features` via `predict_one`), loads `models/model_v2.pkl` | `order_id, risk_probability, risk_threshold (0.2), is_high_risk` (probability ≥ `RISK_THRESHOLD`), or the error |
| `search_policy(query)` | Calls Part D `retrieve(query, k=3)` | `query, results=[{chunk_id, text, score}] × 3` (descending score) |

Malformed and missing IDs return an `error` key; no tool raises on bad input.

## 2. The agent loop (`run_agent(message, session)`)

1. **Perceive** – input dictionary: raw `text`, the first order-ID-like token (`ORD\d+`, upper-cased) and the ticket
   `category` / `confidence` from `classify_ticket` (Part C, MiniLM + MLP).
2. **Reason** – validate first (rules V1, V2), then choose tools with the rule table below; the reason is recorded as the
   `thought` of each trace entry.
3. **Act** – call the chosen tools.
4. **Observe** – tool results become Context chunks for `build_prompt` (Part D) and `mock_llm` writes the answer. For memory
   questions the key facts or the recalled turn are the first Context chunk, tagged `[MEMORY]`. Every prompt also carries a
   History section with the key facts, the buffer view and the recalled turns.

Every trace entry has the keys `thought`, `action`, `action_input`, `observation`. `run_agent` returns `answer`, `trace`, `input`,
`tools_called`, `prompt` and memory information.

### Rule table (matches `src/agent.py`, checked in this order)

| rule | condition | action (tools in order) | first Context chunk |
|---|---|---|---|
| V1 | message empty or whitespace only | polite refusal, **no tool** | – |
| V2 | an `ORD…` token is present but is not `ORD` + exactly six digits | polite refusal, **no tool** | – |
| M1 | memory question (`remind me`, `my name`, `who am I`, `what did I ask/say`, `earlier`, `which order I`) | no tool; read key facts (name / last order) **or** vector-memory recall for "what did I ask" | `[MEMORY]` |
| O1 | a well-formed order ID is in the message (**any class**) | `get_order_details`; if it returns an error → polite refusal, nothing else; otherwise `check_delay_compensation`, `predict_refund_risk` | `[P01]` compensation result |
| O2 | no order ID in the message, but the message is about lateness or compensation (words such as late, delay, compensation, wait, credit, or class `late_delivery` with confidence ≥ 0.5) and memory holds a last order ID | same as O1 with the remembered order ID | `[P01]` |
| P2 | O1/O2 ran, the message is a question, its class is not `late_delivery` and it has no lateness words | additionally `search_policy` | policy chunk first, compensation result after it |
| G1 | greeting or self-introduction (hi / hello / I am / my name is), ≤ 12 words, no question, no order ID, no lateness words | no tool; greet using the key facts | `[MEMORY]` |
| P1 | anything else (a policy question, or a complaint without an order ID; the class label decides that it is a policy path) | `search_policy` | top policy chunk if its score ≥ `MIN_SCORE` (0.20), otherwise `[INSUFFICIENT]` → "No policy found for this question." |

The class label never blocks the order tools: any well-formed order ID triggers `get_order_details` and
`check_delay_compensation` (scenario 5 is classified as a status check, yet still gets both).

## 3. Validation behaviour (polite refusals)

| case | message | tools called | answer |
|---|---|---|---|
| Malformed ID (V2) | `Where is ORD00026?` | none | Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Please check it and send it again. |
| Empty message (V1) | `'   '` (spaces only) | none | Sorry, your message looks empty. Please type your question or your order ID and I will help. |
| Unknown ID (O1) | `ORD999999 never reached me` | `get_order_details` once → `{"error": "order ORD999999 not found"}` | Sorry, I could not find order ORD999999 in our records. Please check the order ID and send it again, and I will look into it right away. |

Traces (from `models/agent_output.md`):

```json
[{"thought": "V2: ORD00026 is not ORD followed by exactly six digits, so no tool may be called.",
  "action": "refuse", "action_input": {"text": "Where is ORD00026?"}, "observation": "no tool called"}]
[{"thought": "V1: the message is empty, so there is nothing to act on.",
  "action": "refuse", "action_input": {"text": "   "}, "observation": "no tool called"}]
[{"thought": "O1: the message contains the well-formed order ID ORD999999, so I look the order up first.",
  "action": "get_order_details", "action_input": {"order_id": "ORD999999"},
  "observation": {"error": "order ORD999999 not found"}}]
```

## 4. Memory (`src/memory.py`)

- **Conversation buffer** – `Memory.buffer`, a list of `{"role": "user" | "AI", "text": ...}` holding every turn (24 entries after
  the 12-turn session; nothing is ever deleted).
- **Key facts** – `Memory.key_facts`, updated on every user turn: `name` (after "I am " / "I'm " / "My name is "), `city`
  (after "from "), `last_order_id` (last well-formed order ID mentioned). Every read uses `.get(key, default)` (`Memory.get_fact`).
- **Vector memory** – `Memory.vectors`: each user turn embedded with `all-MiniLM-L6-v2` and stored with its turn number.
  `recall(query, k=2)` returns the two most similar past turns by `cosine_sim` (recall runs before the current turn is stored).
- **Context-window guard** – `MAX_CONTEXT_TOKENS = 150` (tokens ≈ whitespace-separated words). `history_for_prompt()` returns the
  most recent buffer turns that fit within 150 tokens; older turns drop out of this view only (they stay in the buffer, the key
  facts and the vector memory).

## 5. Scripted 12-turn session (one `Memory`)

Summary (buffer tokens = size of the buffer view put into that turn's prompt, before the turn itself; dropped = older buffer
entries left out of the view):

|   turn | tools called                                                     | memory component read |   buffer view tokens |   entries dropped from view | answer tag   |
|-------:|:-----------------------------------------------------------------|:---------------------|----------------:|----------:|:-------------|
|      1 | none                                                             | key facts            |               0 |         0 | MEMORY       |
|      2 | get_order_details, check_delay_compensation, predict_refund_risk | -                    |              26 |         0 | P01          |
|      3 | get_order_details, check_delay_compensation, predict_refund_risk | key facts (last_order_id) |              73 |         0 | P01          |
|      4 | search_policy                                                    | -                    |             121 |         0 | P02          |
|      5 | search_policy                                                    | -                    |             150 |         2 | P08          |
|      6 | search_policy                                                    | -                    |             140 |         4 | P09          |
|      7 | search_policy                                                    | -                    |             136 |         6 | P11          |
|      8 | search_policy                                                    | -                    |             121 |         8 | P10          |
|      9 | search_policy                                                    | -                    |             127 |        10 | P07          |
|     10 | search_policy                                                    | -                    |             137 |        12 | P06          |
|     11 | none                                                             | key facts            |             140 |        14 | MEMORY       |
|     12 | none                                                             | vector memory recall |             125 |        16 | MEMORY       |

The buffer view never exceeds 150 tokens; older turns start dropping out of it at turn 5, and by turn 11 fourteen entries
(turns 1 to 7, user and AI) are outside the view.

**Required memory checks:**

- **Turn 3** ("Will I get any compensation for it?") has no order ID. Rule O2 uses the **key facts** (`last_order_id = ORD000266`,
  stored at turn 2) and calls `get_order_details` and `check_delay_compensation`: the answer states a delay of **104 minutes** and
  **INR 100** under **P01**.
- **Turn 11** is answered from the **key facts dictionary** (`last_order_id`, `name`): "you complained about order **ORD000266** and
  your name is **Aarav**". The buffer view at that point no longer contains turns 1 and 2 (14 entries dropped), so the answer could
  not have come from the buffer.
- **Turn 12** is answered from **vector memory recall**: the best match is **turn 6** ("How do I change my registered mobile
  number?") with cosine similarity **0.5552** (second: turn 11, 0.3059).

### Full transcript

#### Turn 1
- User: Hi, I am Aarav from Pune.
- Category: late_delivery (0.3455)
- Thought: G1: a greeting or self-introduction with no question, so no tool is needed; I note the key facts.
- Tools called: none
- Memory components used: read_key_facts
- Buffer view: 0 tokens (limit 150); older turns dropped from view: no
- Recalled turns: none
- Key facts after turn: {"name": "Aarav", "city": "Pune"}
- Answer: Hello Aarav from Pune, welcome to Swiggy Care. How can I help you with your order today? [MEMORY]

#### Turn 2
- User: My order ORD000266 was very late.
- Category: late_delivery (0.9634)
- Thought: O1: the message contains the well-formed order ID ORD000266, so I look the order up first.
- Tools called: get_order_details, check_delay_compensation, predict_refund_risk
- Memory components used: none
- Buffer view: 26 tokens (limit 150); older turns dropped from view: no
- Recalled turns: turn 1 (score 0.1524): Hi, I am Aarav from Pune.
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]

#### Turn 3
- User: Will I get any compensation for it?
- Category: refund_status (0.654)
- Thought: O2: the message has no order ID, so I take the last order ID from the key facts.
- Tools called: get_order_details, check_delay_compensation, predict_refund_risk
- Memory components used: read_key_facts
- Buffer view: 73 tokens (limit 150); older turns dropped from view: no
- Recalled turns: turn 2 (score 0.1132): My order ORD000266 was very late.; turn 1 (score 0.0451): Hi, I am Aarav from Pune.
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]

#### Turn 4
- User: Also what is the refund timeline for UPI?
- Category: refund_status (0.9023)
- Thought: P1: no order tool applies and the message (class refund_status) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 121 tokens (limit 150); older turns dropped from view: no
- Recalled turns: turn 2 (score 0.2707): My order ORD000266 was very late.; turn 3 (score 0.2178): Will I get any compensation for it?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

#### Turn 5
- User: Can I use two promo codes next time?
- Category: app_or_account (0.6669)
- Thought: P1: no order tool applies and the message (class app_or_account) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 150 tokens (limit 150); older turns dropped from view: yes (2 turns)
- Recalled turns: turn 2 (score 0.2399): My order ORD000266 was very late.; turn 3 (score 0.1533): Will I get any compensation for it?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]

#### Turn 6
- User: How do I change my registered mobile number?
- Category: app_or_account (0.9814)
- Thought: P1: no order tool applies and the message (class app_or_account) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 140 tokens (limit 150); older turns dropped from view: yes (4 turns)
- Recalled turns: turn 5 (score 0.2203): Can I use two promo codes next time?; turn 2 (score 0.1347): My order ORD000266 was very late.
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]

#### Turn 7
- User: Do Gold members get free delivery?
- Category: wrong_or_missing_item (0.355)
- Thought: P1: no order tool applies and the message (class wrong_or_missing_item) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 136 tokens (limit 150); older turns dropped from view: yes (6 turns)
- Recalled turns: turn 2 (score 0.1921): My order ORD000266 was very late.; turn 3 (score 0.1879): Will I get any compensation for it?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]

#### Turn 8
- User: The app freezes on the cart page.
- Category: app_or_account (0.9839)
- Thought: P1: no order tool applies and the message (class app_or_account) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 121 tokens (limit 150); older turns dropped from view: yes (8 turns)
- Recalled turns: turn 2 (score 0.1882): My order ORD000266 was very late.; turn 7 (score 0.1296): Do Gold members get free delivery?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]

#### Turn 9
- User: What is the cancellation fee after the restaurant accepts?
- Category: refund_status (0.6325)
- Thought: P1: no order tool applies and the message (class refund_status) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 127 tokens (limit 150); older turns dropped from view: yes (10 turns)
- Recalled turns: turn 4 (score 0.3241): Also what is the refund timeline for UPI?; turn 7 (score 0.3065): Do Gold members get free delivery?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]

#### Turn 10
- User: Is Cash on Delivery allowed for a 2500 rupee order?
- Category: payment_failure (0.8794)
- Thought: P1: no order tool applies and the message (class payment_failure) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 137 tokens (limit 150); older turns dropped from view: yes (12 turns)
- Recalled turns: turn 7 (score 0.42): Do Gold members get free delivery?; turn 9 (score 0.2303): What is the cancellation fee after the restaurant accepts?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]

#### Turn 11
- User: Remind me which order I complained about and what is my name?
- Category: wrong_or_missing_item (0.8081)
- Thought: M1: memory question about stored facts, so I read the key facts dictionary.
- Tools called: none
- Memory components used: read_key_facts
- Buffer view: 140 tokens (limit 150); older turns dropped from view: yes (14 turns)
- Recalled turns: turn 2 (score 0.4922): My order ORD000266 was very late.; turn 3 (score 0.188): Will I get any compensation for it?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: From our conversation: you complained about order ORD000266 and your name is Aarav. [MEMORY]

#### Turn 12
- User: What did I ask earlier about changing my number?
- Category: app_or_account (0.6809)
- Thought: M1: memory question about an earlier message, so I search the vector memory of past turns.
- Tools called: none
- Memory components used: recall_vector_memory
- Buffer view: 125 tokens (limit 150); older turns dropped from view: yes (16 turns)
- Recalled turns: turn 6 (score 0.5552): How do I change my registered mobile number?; turn 11 (score 0.3059): Remind me which order I complained about and what is my name?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Earlier, in turn 6, you asked: "How do I change my registered mobile number?" (recalled with similarity 0.5552). [MEMORY]

## 6. Scenario evaluation (fresh `Memory` for each)

| # | message | expected | tools called | delay (min) | compensation (INR) | cited | matches |
|--:|:---|:---|:---|--:|--:|:---|:---|
| 1 | ORD000266 was delivered so late, what do I get? | delay 104, INR 100, P01 | get_order_details, check_delay_compensation, predict_refund_risk | 104 | 100 | P01 | ✓ |
| 2 | Order ORD000047 arrived late | delay 58, INR 50, P01 | get_order_details, check_delay_compensation, predict_refund_risk | 58 | 50 | P01 | ✓ |
| 3 | ORD000009 reached after a long wait | delay 30, INR 50, P01 | get_order_details, check_delay_compensation, predict_refund_risk | 30 | 50 | P01 | ✓ |
| 4 | ORD000001 was a bit late | delay 29, INR 0 | get_order_details, check_delay_compensation, predict_refund_risk | 29 | 0 | P01 | ✓ |
| 5 | ORD000002 was fine, just checking the status | delay 8, INR 0 | get_order_details, check_delay_compensation, predict_refund_risk | 8 | 0 | P01 | ✓ |
| 6 | ORD999999 never reached me | only get_order_details, then polite refusal | get_order_details | – | – | – | ✓ |
| 7 | Where is ORD00026? | malformed, no tool | none | – | – | – | ✓ |
| 8 | How long does a card refund take? | search_policy, P02 | search_policy | – | – | P02 | ✓ |

**8 of 8 match**, including the boundary cases 30 minutes (INR 50) and 29 minutes (INR 0). The answers (verbatim) are:

1. Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]
2. Order ORD000047 was delivered with a delay of 58 minutes (promised 41 minutes, actual 99 minutes). Under policy P01 a delay of 30 minutes or more earns a wallet credit of INR 50, added automatically within 24 hours. [P01]
3. Order ORD000009 was delivered with a delay of 30 minutes (promised 37 minutes, actual 67 minutes). Under policy P01 a delay of 30 minutes or more earns a wallet credit of INR 50, added automatically within 24 hours. [P01]
4. Order ORD000001 was delivered with a delay of 29 minutes (promised 31 minutes, actual 60 minutes). This is below the 30-minute limit of policy P01, so the compensation is INR 0. [P01]
5. Order ORD000002 was delivered with a delay of 8 minutes (promised 29 minutes, actual 37 minutes). This is below the 30-minute limit of policy P01, so the compensation is INR 0. [P01]
6. Sorry, I could not find order ORD999999 in our records. Please check the order ID and send it again, and I will look into it right away.
7. Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Please check it and send it again.
8. Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

## 7. Single agent or several

I built one agent because the job is small and tightly linked: one customer message needs at most four cheap, deterministic tools,
the routing rules fit in one table, and all steps share the same memory (the order ID from turn 2 is needed by the compensation
check in turn 3). Splitting it would add hand-offs, duplicated memory and more places for the conversation state to get out of
sync, with no gain in accuracy or speed. I would split it into several agents if the tools grew into separate domains with their
own permissions and owners, if some steps needed a long-running or human-approval workflow, or if traffic needed the parts to
scale independently. Then I would use: (1) a **Triage agent** that classifies the message, validates IDs and owns the conversation
memory; it hands the category, the order ID and the key facts to (2) an **Order agent** (order lookup, P01 compensation, refund-risk
score), which returns the order facts and amounts, and (3) a **Policy agent** (retrieval and grounded answers), which returns the cited
policy text; finally (4) a **Response agent** combines those results into one answer and sends high-risk refunds (P12) to a human queue.
