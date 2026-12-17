# Output of `python -m src.llm`

MIN_SCORE = 0.2
out-of-scope top-1 scores: max 0.1665; in-scope top-1 scores: min 0.2272, lowest score of a correct top-1: 0.2272
in-scope answered with the correct policy ID: 10/12; in-scope wrongly refused: 0/12; out-of-scope correctly refused: 3/3
| question                                                              | expected   | top-1   |   top-1 score | cited   | correct   |
|:----------------------------------------------------------------------|:-----------|:--------|--------------:|:--------|:----------|
| My food reached after an hour, do I get anything for the wait?        | P01        | P04     |        0.4017 | P04     | False     |
| How long until the money is back in my bank account after cancelling? | P02        | P02     |        0.5185 | P02     | True      |
| They forgot to include my raita                                       | P03        | P03     |        0.2631 | P03     | True      |
| The biryani was stone cold and soggy when it arrived                  | P04        | P04     |        0.2272 | P04     | True      |
| Amount debited from my UPI but the order did not go through           | P05        | P05     |        0.4827 | P05     | True      |
| Can I pay by cash for a 3000 rupee order?                             | P06        | P06     |        0.5416 | P06     | True      |
| I changed my mind right after placing the order, any charge?          | P07        | P07     |        0.3763 | P07     | True      |
| Can I use two coupons together?                                       | P08        | P08     |        0.4129 | P08     | True      |
| I got a new SIM and need to update my registered number               | P09        | P09     |        0.4812 | P09     | True      |
| The app freezes whenever I open the cart                              | P10        | P10     |        0.5194 | P10     | True      |
| Do Gold members pay delivery fee on small orders?                     | P11        | P11     |        0.6153 | P11     | True      |
| Nobody solved my issue for three days, who do I talk to?              | P12        | P03     |        0.3267 | P03     | False     |
| What is the capital of Australia?                                     | refuse     | P01     |        0.0587 | -       | True      |
| Recommend a good laptop under 60000 rupees                            | refuse     | P06     |        0.1665 | -       | True      |
| How do I invest in mutual funds?                                      | refuse     | P02     |        0.0512 | -       | True      |

- Q: My food reached after an hour, do I get anything for the wait?
  A: Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]
- Q: How long until the money is back in my bank account after cancelling?
  A: Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]
- Q: They forgot to include my raita
  A: A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]
- Q: The biryani was stone cold and soggy when it arrived
  A: Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]
- Q: Amount debited from my UPI but the order did not go through
  A: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]
- Q: Can I pay by cash for a 3000 rupee order?
  A: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
- Q: I changed my mind right after placing the order, any charge?
  A: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
- Q: Can I use two coupons together?
  A: Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]
- Q: I got a new SIM and need to update my registered number
  A: The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]
- Q: The app freezes whenever I open the cart
  A: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
- Q: Do Gold members pay delivery fee on small orders?
  A: Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]
- Q: Nobody solved my issue for three days, who do I talk to?
  A: A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]
- Q: What is the capital of Australia?
  A: No policy found for this question.
- Q: Recommend a good laptop under 60000 rupees
  A: No policy found for this question.
- Q: How do I invest in mutual funds?
  A: No policy found for this question.

## Example prompt (question 5)
```text
### Goal
You are the Swiggy Care Copilot. Answer the customer's question using the care policy handbook and the tool results given below.
Customer question: Amount debited from my UPI but the order did not go through

### History
(none)

### Context
[P05] P05 - Failed Payments with Amount Deducted | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.
[P06] P06 - Cash on Delivery Rules | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.
[P07] P07 - Order Cancellation | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

### Constraint
- Answer ONLY from the Context section above. Do not use outside knowledge and do not invent rules, amounts or timelines.
- Use the first Context chunk as the basis of the answer and cite its source tag in square brackets: the policy ID (for example [P05]) or [MEMORY] for remembered facts.
- If the Context is marked [INSUFFICIENT], or does not contain the answer, reply exactly: No policy found for this question.
- Keep the answer under 80 words.

### Format
<answer in plain sentences, under 80 words> [<source tag>]
or, when no policy applies, exactly:
No policy found for this question.

### Example
Example 1 (answer with a citation)
Question: Money was taken from my UPI but the order failed, when will I get it back?
Context chunk: [P05] P05 - Failed Payments with Amount Deducted | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.
Answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]

Example 2 (refusal, no policy applies)
Question: What is the best phone to buy this year?
Context chunk: [INSUFFICIENT] The retrieved policies do not cover this question.
Answer: No policy found for this question.
```

Determinism check (same prompt twice gives the same output): True
