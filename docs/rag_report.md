# Policy retrieval and grounded answers report (Part D)

Numbers come from `python -m src.rag` (chunking, embeddings, retrieval evaluation; full output in `models/rag_output.md`)
and `python -m src.llm` (prompt, mock LLM, hallucination check; full output in `models/llm_output.md`).
Embedding model: `all-MiniLM-L6-v2` (384 dimensions), run locally on CPU. No LLM API is called anywhere.

## 1. Chunking (`src/rag.py`)

| chunker | function | chunks |
|---|---|--:|
| Section (one chunk per `## Pxx` section, chunk ID = policy ID, text starts with `Pxx - Title`) | `section_chunker` | **12** (P01 to P12) |
| Fixed-size (consecutive 200-character slices of the whole 2,976-character handbook) | `fixed_size_chunker` | **15** (F00 to F14) |

11 of the 15 fixed-size chunks start or end in the middle of a word. Three real examples (exact text, `\n` = line break):

1. **F01** ends mid-word: `' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'`
2. **F02** starts and ends mid-word: `'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'`
3. **F03** starts mid-word: `'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery'`

What this does to meaning: F01 begins with "more after the promised ETA", so the first half of the rule ("60 minutes or ...")
is lost and the 100 INR credit has no condition attached; it also glues the end of P01 to the start of P02, so one chunk mixes
two policies. F02 loses its source: it never says it is policy P02, and the key qualifier "not when the order was placed" is cut
to "pl". F03 starts with the orphan "aced." and its P03 rule stops before "whichever the customer prefers". A model that
answered from one of these chunks could quote a rule without its condition or cite the wrong policy.

## 2. Embeddings and cosine similarity

Both chunk sets are embedded with `all-MiniLM-L6-v2`; the code asserts 384 columns. Matrix shapes: section (12, 384),
fixed-size (15, 384).

`cosine_sim(a, b) = dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)))` is written by hand. `check_cosine` compares it with
`sklearn.metrics.pairwise.cosine_similarity` on **40 random pairs** of chunk vectors and asserts every difference is below 1e-6.
**Largest absolute difference: 5.551e-16.**

## 3. Store and retrieval

- Section store: `data/processed/policy_store.json`, a plain JSON list where every entry has `chunk_id`, `text` (original
  chunk text) and `vector` (384 floats). The fixed-size chunks are stored the same way in `data/processed/policy_store_fixed.json`.
- `retrieve(query, k=3, store=None)` embeds the query with the same model, scores every chunk with `cosine_sim`, and returns the
  top k as `{chunk_id, text, score}` sorted by descending score. No vector database is used.

## 4. Retrieval evaluation (12 labelled in-scope questions)

Correctness: section chunks count when the chunk ID equals the correct policy; fixed-size chunks count when the chunk overlaps
the character span of the correct policy section. The keyword baseline scores a section chunk by the number of distinct query
words it contains (lowercased with `clean_text`, stop words removed, no stemming); ties keep handbook order.

| method               | hit@1          | hit@3          |
|:---------------------|:---------------|:---------------|
| Semantic, section chunks   | 10/12 (83.3 %) | 11/12 (91.7 %) |
| Semantic, fixed 200-char chunks | 10/12 (83.3 %) | 11/12 (91.7 %) |
| Keyword baseline, section chunks    | 5/12 (41.7 %)  | 8/12 (66.7 %)  |

Every question with the top-1 result of each method (score in brackets; for fixed chunks, the policies the chunk overlaps):

|   # | question | correct | semantic section top-1 | semantic section top-3 | semantic fixed top-1 | semantic fixed top-3 | keyword top-1 | keyword top-3 |
|----:|:---|:---|:---|:---|:---|:---|:---|:---|
|   1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.402) ✗ | P04,P03,P01 ✓ | F04→P03/P04 (0.410) ✗ | F04,F00,F08 ✓ | P04 (2) ✗ | P04,P01,P02 ✓ |
|   2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.518) ✓ | P02,P05,P07 ✓ | F02→P02 (0.482) ✓ | F02,F06,F08 ✓ | P05 (1) ✗ | P05,P09,P01 ✗ |
|   3 | They forgot to include my raita | P03 | P03 (0.263) ✓ | P03,P11,P04 ✓ | F03→P02/P03 (0.274) ✓ | F03,F12,F13 ✓ | P01 (0) ✗ | P01,P02,P03 ✓ |
|   4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.227) ✓ | P04,P03,P10 ✓ | F04→P03/P04 (0.249) ✓ | F04,F02,F03 ✓ | P04 (1) ✓ | P04,P01,P02 ✓ |
|   5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.483) ✓ | P05,P06,P07 ✓ | F05→P04/P05 (0.471) ✓ | F05,F06,F07 ✓ | P02 (2) ✗ | P02,P01,P05 ✓ |
|   6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.542) ✓ | P06,P08,P05 ✓ | F07→P06/P07 (0.499) ✓ | F07,F00,F05 ✓ | P01 (1) ✗ | P01,P02,P05 ✗ |
|   7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.376) ✓ | P07,P08,P03 ✓ | F08→P07 (0.478) ✓ | F08,F05,F14 ✓ | P07 (3) ✓ | P07,P01,P02 ✓ |
|   8 | Can I use two coupons together? | P08 | P08 (0.413) ✓ | P08,P06,P07 ✓ | F09→P07/P08 (0.380) ✓ | F09,F08,F07 ✓ | P01 (0) ✗ | P01,P02,P03 ✗ |
|   9 | I got a new SIM and need to update my registered number | P09 | P09 (0.481) ✓ | P09,P10,P08 ✓ | F10→P08/P09 (0.365) ✓ | F10,F11,F12 ✓ | P09 (2) ✓ | P09,P10,P01 ✓ |
|  10 | The app freezes whenever I open the cart | P10 | P10 (0.519) ✓ | P10,P04,P06 ✓ | F12→P10/P11 (0.411) ✓ | F12,F11,F03 ✓ | P10 (1) ✓ | P10,P01,P02 ✓ |
|  11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.615) ✓ | P11,P06,P07 ✓ | F07→P06/P07 (0.484) ✗ | F07,F00,F08 ✗ | P11 (4) ✓ | P11,P06,P01 ✓ |
|  12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.327) ✗ | P03,P10,P05 ✗ | F14→P12 (0.304) ✓ | F14,F12,F03 ✓ | P02 (1) ✗ | P02,P11,P01 ✗ |

**Questions where the keyword baseline fails and semantic retrieval (section chunks) succeeds**, with the vocabulary gap:

- Q2: "cancelling" and "money back" vs the policy's "refunds" and "original payment method" (no shared word but "money", which matches P05).
- Q3: "forgot to include my raita" vs "missing or incorrect item" (zero words in common; the 0-score tie falls back to P01).
- Q5: "debited" vs "deducted", while "UPI" pulls the keyword search to the UPI refund timeline in P02.
- Q6: "pay", "rupee", "order" vs "paid", "INR", "orders" (no stemming); "cash" alone ties with "order" in P01, which comes first.
- Q8: "coupons" vs "promo code" (zero words in common).

**Questions where semantic retrieval fails, with a likely reason:**

- Q1 (section and fixed, top-1 P04): "My food reached after an hour" is phrased like a food-quality complaint ("food", "arrived",
  and P04's "within 1 hour of delivery"), while P01 talks about "60 minutes after the promised ETA" and "wallet credit", so the
  short question is closer to P04. P01 is still third, so hit@3 succeeds.
- Q12 (section, all top-3 wrong): "Nobody solved my issue for three days, who do I talk to?" shares no meaning cue with P12's
  "unresolved for 48 hours ... escalated to a senior care executive"; the model does not equate "three days" with "48 hours"
  or "who do I talk to" with "escalation", and "issue ... reported" pulls it toward P03. The fixed chunker happens to win here
  because F14 contains only the end of P12 without the distracting P11 text.
- Q11 (fixed chunks only, all top-3 wrong): the P11 text is split across F12 and F13, which also contain P10 and P12 text, so no
  single 200-character chunk is about Gold membership; F07 ("orders above 2000 INR ... delivery") wins instead.

## 5. Prompt and mock LLM (`src/llm.py`, `prompts/system_prompt.md`)

`build_prompt(query, chunks, history)` returns one string with the labelled sections **Goal** (role plus the customer question),
**History** (key facts, buffer view and recalled turns from Part E, or "(none)"), **Context** (each chunk on one line, prefixed with
its source tag: `[P05]` for a policy, `[MEMORY]` for memory, or `[INSUFFICIENT]` when the context is not sufficient), and the
static part read from `prompts/system_prompt.md`: **Constraint** (answer only from the context, cite the policy ID, say so plainly
when the context does not contain the answer, under 80 words), **Format** and **Example** (one cited answer, one refusal).
The full prompt for question 5 is printed in `models/llm_output.md`.

`mock_llm(prompt)` is deterministic plain Python: it finds the Context section, returns exactly `No policy found for this question.`
if the first line is tagged `[INSUFFICIENT]`, and otherwise builds the answer only from the first context chunk (title removed, whole
sentences kept under 80 words) and appends that chunk's source tag in square brackets, for example `... within 48 hours. [P05]`.
Calling it twice on the same prompt gives the same output (checked in code), and it has no network access.

`answer(query)` = `retrieve(query, k=3)` → sufficient if top-1 score ≥ `MIN_SCORE` → `build_prompt` → `mock_llm`.

## 6. Hallucination check

**`MIN_SCORE = 0.20`.** Evidence: the three out-of-scope questions have top-1 scores of 0.0587, 0.1665 and 0.0512 (maximum 0.1665,
the laptop question, which weakly matches P06 because of "rupees"), and the lowest in-scope top-1 score is 0.2272 (question 4).
0.20 sits inside that gap, with a margin on both sides, so one threshold refuses all three out-of-scope questions without refusing
any in-scope one.

| # | question | expected | top-1 | top-1 score | cited | correct |
|--:|:---|:---|:---|--:|:---|:---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.4017 | P04 | ✗ |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5185 | P02 | ✓ |
| 3 | They forgot to include my raita | P03 | P03 | 0.2631 | P03 | ✓ |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2272 | P04 | ✓ |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | 0.4827 | P05 | ✓ |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5416 | P06 | ✓ |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | 0.3763 | P07 | ✓ |
| 8 | Can I use two coupons together? | P08 | P08 | 0.4129 | P08 | ✓ |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | 0.4812 | P09 | ✓ |
| 10 | The app freezes whenever I open the cart | P10 | P10 | 0.5194 | P10 | ✓ |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6153 | P11 | ✓ |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3267 | P03 | ✗ |
| 13 | What is the capital of Australia? | refuse | P01 | 0.0587 | refused | ✓ |
| 14 | Recommend a good laptop under 60000 rupees | refuse | P06 | 0.1665 | refused | ✓ |
| 15 | How do I invest in mutual funds? | refuse | P02 | 0.0512 | refused | ✓ |

- In-scope questions answered with the correct policy ID: **10 of 12**. The two wrong ones (Q1, Q12) are retrieval misses, not
  hallucinations: the answer is quoted word for word from the policy that was retrieved and cites it, so a reviewer can see the
  mismatch immediately.
- In-scope questions wrongly refused by `MIN_SCORE`: **0 of 12**.
- Out-of-scope questions correctly refused with exactly `No policy found for this question.`: **3 of 3**.

All 15 answers are listed in `models/llm_output.md`; for example Q8 → "Only one promo code can be applied to an order. Expired or
minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]".

## 7. RAG versus fine-tuning

The care handbook is a set of rules that the business changes often: the 30-minute and 60-minute delay limits, the 50 and
100 INR credits, the 2000 INR cash cap or the refund timelines can all be edited next month. With retrieval, a change is applied by
editing `policies.md` and rebuilding the 12-entry store (a few seconds); the next answer quotes the new rule, word for word, with its
policy ID. A fine-tuned model would have to be retrained on new examples for every change, and until then it would keep repeating the
old numbers from its weights, with no citation to show where an answer came from. Retrieval also makes refusal easy (a low similarity
score means "no policy applies"), whereas a fine-tuned model tends to produce a confident answer anyway.
A trained model is the better tool for **predicting refund risk from order features (Part B)**, and likewise for routing tickets
(Part C): these are pattern-recognition tasks over thousands of labelled examples (delay, rating, wording), there is no document
that states the answer, and the patterns are stable, so a learned model generalises where looking up text cannot.
