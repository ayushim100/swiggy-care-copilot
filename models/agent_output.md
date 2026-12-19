# Output of `python -m src.agent_eval`

## Scripted 12-turn session (one Memory)

### Turn 1
- User: Hi, I am Aarav from Pune.
- Category: late_delivery (0.3455)
- Thought: G1: a greeting or self-introduction with no question, so no tool is needed; I note the key facts.
- Tools called: none
- Memory components used: read_key_facts
- Buffer view: 0 tokens (limit 150); older turns dropped from view: no
- Recalled turns: none
- Key facts after turn: {"name": "Aarav", "city": "Pune"}
- Answer: Hello Aarav from Pune, welcome to Swiggy Care. How can I help you with your order today? [MEMORY]

### Turn 2
- User: My order ORD000266 was very late.
- Category: late_delivery (0.9634)
- Thought: O1: the message contains the well-formed order ID ORD000266, so I look the order up first.
- Tools called: get_order_details, check_delay_compensation, predict_refund_risk
- Memory components used: none
- Buffer view: 26 tokens (limit 150); older turns dropped from view: no
- Recalled turns: turn 1 (score 0.1524): Hi, I am Aarav from Pune.
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]

### Turn 3
- User: Will I get any compensation for it?
- Category: refund_status (0.654)
- Thought: O2: the message has no order ID, so I take the last order ID from the key facts.
- Tools called: get_order_details, check_delay_compensation, predict_refund_risk
- Memory components used: read_key_facts
- Buffer view: 73 tokens (limit 150); older turns dropped from view: no
- Recalled turns: turn 2 (score 0.1132): My order ORD000266 was very late.; turn 1 (score 0.0451): Hi, I am Aarav from Pune.
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]

### Turn 4
- User: Also what is the refund timeline for UPI?
- Category: refund_status (0.9023)
- Thought: P1: no order tool applies and the message (class refund_status) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 121 tokens (limit 150); older turns dropped from view: no
- Recalled turns: turn 2 (score 0.2707): My order ORD000266 was very late.; turn 3 (score 0.2178): Will I get any compensation for it?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]

### Turn 5
- User: Can I use two promo codes next time?
- Category: app_or_account (0.6669)
- Thought: P1: no order tool applies and the message (class app_or_account) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 150 tokens (limit 150); older turns dropped from view: yes (2 turns)
- Recalled turns: turn 2 (score 0.2399): My order ORD000266 was very late.; turn 3 (score 0.1533): Will I get any compensation for it?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]

### Turn 6
- User: How do I change my registered mobile number?
- Category: app_or_account (0.9814)
- Thought: P1: no order tool applies and the message (class app_or_account) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 140 tokens (limit 150); older turns dropped from view: yes (4 turns)
- Recalled turns: turn 5 (score 0.2203): Can I use two promo codes next time?; turn 2 (score 0.1347): My order ORD000266 was very late.
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]

### Turn 7
- User: Do Gold members get free delivery?
- Category: wrong_or_missing_item (0.355)
- Thought: P1: no order tool applies and the message (class wrong_or_missing_item) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 136 tokens (limit 150); older turns dropped from view: yes (6 turns)
- Recalled turns: turn 2 (score 0.1921): My order ORD000266 was very late.; turn 3 (score 0.1879): Will I get any compensation for it?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]

### Turn 8
- User: The app freezes on the cart page.
- Category: app_or_account (0.9839)
- Thought: P1: no order tool applies and the message (class app_or_account) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 121 tokens (limit 150); older turns dropped from view: yes (8 turns)
- Recalled turns: turn 2 (score 0.1882): My order ORD000266 was very late.; turn 7 (score 0.1296): Do Gold members get free delivery?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]

### Turn 9
- User: What is the cancellation fee after the restaurant accepts?
- Category: refund_status (0.6325)
- Thought: P1: no order tool applies and the message (class refund_status) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 127 tokens (limit 150); older turns dropped from view: yes (10 turns)
- Recalled turns: turn 4 (score 0.3241): Also what is the refund timeline for UPI?; turn 7 (score 0.3065): Do Gold members get free delivery?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]

### Turn 10
- User: Is Cash on Delivery allowed for a 2500 rupee order?
- Category: payment_failure (0.8794)
- Thought: P1: no order tool applies and the message (class payment_failure) needs a policy answer, so I search the handbook.
- Tools called: search_policy
- Memory components used: none
- Buffer view: 137 tokens (limit 150); older turns dropped from view: yes (12 turns)
- Recalled turns: turn 7 (score 0.42): Do Gold members get free delivery?; turn 9 (score 0.2303): What is the cancellation fee after the restaurant accepts?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]

### Turn 11
- User: Remind me which order I complained about and what is my name?
- Category: wrong_or_missing_item (0.8081)
- Thought: M1: memory question about stored facts, so I read the key facts dictionary.
- Tools called: none
- Memory components used: read_key_facts
- Buffer view: 140 tokens (limit 150); older turns dropped from view: yes (14 turns)
- Recalled turns: turn 2 (score 0.4922): My order ORD000266 was very late.; turn 3 (score 0.188): Will I get any compensation for it?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: From our conversation: you complained about order ORD000266 and your name is Aarav. [MEMORY]

### Turn 12
- User: What did I ask earlier about changing my number?
- Category: app_or_account (0.6809)
- Thought: M1: memory question about an earlier message, so I search the vector memory of past turns.
- Tools called: none
- Memory components used: recall_vector_memory
- Buffer view: 125 tokens (limit 150); older turns dropped from view: yes (16 turns)
- Recalled turns: turn 6 (score 0.5552): How do I change my registered mobile number?; turn 11 (score 0.3059): Remind me which order I complained about and what is my name?
- Key facts after turn: {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}
- Answer: Earlier, in turn 6, you asked: "How do I change my registered mobile number?" (recalled with similarity 0.5552). [MEMORY]

|   turn | tools                                                            | memory               |   buffer tokens |   dropped | answer tag   |
|-------:|:-----------------------------------------------------------------|:---------------------|----------------:|----------:|:-------------|
|      1 | none                                                             | read_key_facts       |               0 |         0 | MEMORY       |
|      2 | get_order_details, check_delay_compensation, predict_refund_risk | -                    |              26 |         0 | P01          |
|      3 | get_order_details, check_delay_compensation, predict_refund_risk | read_key_facts       |              73 |         0 | P01          |
|      4 | search_policy                                                    | -                    |             121 |         0 | P02          |
|      5 | search_policy                                                    | -                    |             150 |         2 | P08          |
|      6 | search_policy                                                    | -                    |             140 |         4 | P09          |
|      7 | search_policy                                                    | -                    |             136 |         6 | P11          |
|      8 | search_policy                                                    | -                    |             121 |         8 | P10          |
|      9 | search_policy                                                    | -                    |             127 |        10 | P07          |
|     10 | search_policy                                                    | -                    |             137 |        12 | P06          |
|     11 | none                                                             | read_key_facts       |             140 |        14 | MEMORY       |
|     12 | none                                                             | recall_vector_memory |             125 |        16 | MEMORY       |

buffer holds 24 entries in total; vector memory holds 12 user turns

## Scenario evaluation (fresh Memory each)
|   # | message                                         | tools called                                                     | delay (min)   | compensation (INR)   | answer                                                                                                                                                                                                                                                           | matches expected   |
|----:|:------------------------------------------------|:-----------------------------------------------------------------|:--------------|:---------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-------------------|
|   1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk | 104           | 100                  | Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]                                 | True               |
|   2 | Order ORD000047 arrived late                    | get_order_details, check_delay_compensation, predict_refund_risk | 58            | 50                   | Order ORD000047 was delivered with a delay of 58 minutes (promised 41 minutes, actual 99 minutes). Under policy P01 a delay of 30 minutes or more earns a wallet credit of INR 50, added automatically within 24 hours. [P01]                                    | True               |
|   3 | ORD000009 reached after a long wait             | get_order_details, check_delay_compensation, predict_refund_risk | 30            | 50                   | Order ORD000009 was delivered with a delay of 30 minutes (promised 37 minutes, actual 67 minutes). Under policy P01 a delay of 30 minutes or more earns a wallet credit of INR 50, added automatically within 24 hours. [P01]                                    | True               |
|   4 | ORD000001 was a bit late                        | get_order_details, check_delay_compensation, predict_refund_risk | 29            | 0                    | Order ORD000001 was delivered with a delay of 29 minutes (promised 31 minutes, actual 60 minutes). This is below the 30-minute limit of policy P01, so the compensation is INR 0. [P01]                                                                          | True               |
|   5 | ORD000002 was fine, just checking the status    | get_order_details, check_delay_compensation, predict_refund_risk | 8             | 0                    | Order ORD000002 was delivered with a delay of 8 minutes (promised 29 minutes, actual 37 minutes). This is below the 30-minute limit of policy P01, so the compensation is INR 0. [P01]                                                                           | True               |
|   6 | ORD999999 never reached me                      | get_order_details                                                | -             | -                    | Sorry, I could not find order ORD999999 in our records. Please check the order ID and send it again, and I will look into it right away.                                                                                                                         | True               |
|   7 | Where is ORD00026?                              | none                                                             | -             | -                    | Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Please check it and send it again.                                                                                                                     | True               |
|   8 | How long does a card refund take?               | search_policy                                                    | -             | -                    | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | True               |

## Invalid-input cases (full trace)

- Message: 'Where is ORD00026?'
- Tools called: none
- Answer: Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Please check it and send it again.
- Trace:
```json
[
 {
  "thought": "V2: ORD00026 is not ORD followed by exactly six digits, so no tool may be called.",
  "action": "refuse",
  "action_input": {
   "text": "Where is ORD00026?"
  },
  "observation": "no tool called"
 }
]
```

- Message: '   '
- Tools called: none
- Answer: Sorry, your message looks empty. Please type your question or your order ID and I will help.
- Trace:
```json
[
 {
  "thought": "V1: the message is empty, so there is nothing to act on.",
  "action": "refuse",
  "action_input": {
   "text": "   "
  },
  "observation": "no tool called"
 }
]
```

- Message: 'ORD999999 never reached me'
- Tools called: ['get_order_details']
- Answer: Sorry, I could not find order ORD999999 in our records. Please check the order ID and send it again, and I will look into it right away.
- Trace:
```json
[
 {
  "thought": "O1: the message contains the well-formed order ID ORD999999, so I look the order up first.",
  "action": "get_order_details",
  "action_input": {
   "order_id": "ORD999999"
  },
  "observation": {
   "error": "order ORD999999 not found"
  }
 }
]
```

## Example full trace (scenario 1)
```json
[
 {
  "thought": "O1: the message contains the well-formed order ID ORD000266, so I look the order up first.",
  "action": "get_order_details",
  "action_input": {
   "order_id": "ORD000266"
  },
  "observation": {
   "order_id": "ORD000266",
   "city": "Bengaluru",
   "payment_mode": "UPI",
   "promised_eta_min": 30,
   "actual_delivery_min": 134,
   "delay_min": 104,
   "order_value_inr": 406,
   "membership_level": "Gold"
  }
 },
 {
  "thought": "The order exists, so I apply policy P01 to its delay.",
  "action": "check_delay_compensation",
  "action_input": {
   "order_id": "ORD000266"
  },
  "observation": {
   "order_id": "ORD000266",
   "promised_eta_min": 30,
   "actual_delivery_min": 134,
   "delay_min": 104,
   "compensation_inr": 100,
   "policy_id": "P01"
  }
 },
 {
  "thought": "A valid order ID is available, so I also score its refund risk with model v2.",
  "action": "predict_refund_risk",
  "action_input": {
   "order_id": "ORD000266"
  },
  "observation": {
   "order_id": "ORD000266",
   "risk_probability": 0.8384,
   "risk_threshold": 0.2,
   "is_high_risk": true
  }
 },
 {
  "thought": "I have the observations, so I build the prompt and ask the mock LLM for the grounded answer.",
  "action": "mock_llm",
  "action_input": {
   "context_tags": [
    "P01",
    "TOOL"
   ]
  },
  "observation": "Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]"
 }
]
```
