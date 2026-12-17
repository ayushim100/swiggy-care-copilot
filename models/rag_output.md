# Output of `python -m src.rag`

## 1. Chunking
handbook characters: 2976; section chunks: 12; fixed-size (200 chars) chunks: 15
fixed chunks that start or end inside a word: 11 of 15
F01 (starts mid-word: False, ends mid-word: True): ' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'
F02 (starts mid-word: True, ends mid-word: True): 'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'
F03 (starts mid-word: True, ends mid-word: False): 'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery'

## 2. Embeddings: section matrix (12, 384) fixed matrix (15, 384)
cosine_sim vs sklearn cosine_similarity on 40 pairs: largest absolute difference = 5.551e-16

## 3-4. Retrieval evaluation (12 in-scope questions)
| method               | hit@1          | hit@3          |
|:---------------------|:---------------|:---------------|
| semantic (section)   | 10/12 (83.3 %) | 11/12 (91.7 %) |
| semantic (fixed 200) | 10/12 (83.3 %) | 11/12 (91.7 %) |
| keyword (section)    | 5/12 (41.7 %)  | 8/12 (66.7 %)  |

|   # | question                                                              | correct   | semantic section top-1   | semantic fixed top-1   | semantic section top-3   | semantic fixed top-3   | keyword top-1   | keyword top-3   | query words                                |
|----:|:----------------------------------------------------------------------|:----------|:-------------------------|:-----------------------|:-------------------------|:-----------------------|:----------------|:----------------|:-------------------------------------------|
|   1 | My food reached after an hour, do I get anything for the wait?        | P01       | P04 (0.402) ✗            | F04→P03/P04 (0.410) ✗  | P04,P03,P01 ✓            | F04,F00,F08 ✓          | P04 (2) ✗       | P04,P01,P02 ✓   | food hour reached wait                     |
|   2 | How long until the money is back in my bank account after cancelling? | P02       | P02 (0.518) ✓            | F02→P02 (0.482) ✓      | P02,P05,P07 ✓            | F02,F06,F08 ✓          | P05 (1) ✗       | P05,P09,P01 ✗   | account bank cancelling long money         |
|   3 | They forgot to include my raita                                       | P03       | P03 (0.263) ✓            | F03→P02/P03 (0.274) ✓  | P03,P11,P04 ✓            | F03,F12,F13 ✓          | P01 (0) ✗       | P01,P02,P03 ✓   | forgot include raita                       |
|   4 | The biryani was stone cold and soggy when it arrived                  | P04       | P04 (0.227) ✓            | F04→P03/P04 (0.249) ✓  | P04,P03,P10 ✓            | F04,F02,F03 ✓          | P04 (1) ✓       | P04,P01,P02 ✓   | arrived biryani cold soggy stone           |
|   5 | Amount debited from my UPI but the order did not go through           | P05       | P05 (0.483) ✓            | F05→P04/P05 (0.471) ✓  | P05,P06,P07 ✓            | F05,F06,F07 ✓          | P02 (2) ✗       | P02,P01,P05 ✓   | debited did order upi                      |
|   6 | Can I pay by cash for a 3000 rupee order?                             | P06       | P06 (0.542) ✓            | F07→P06/P07 (0.499) ✓  | P06,P08,P05 ✓            | F07,F00,F05 ✓          | P01 (1) ✗       | P01,P02,P05 ✗   | cash order pay rupee                       |
|   7 | I changed my mind right after placing the order, any charge?          | P07       | P07 (0.376) ✓            | F08→P07 (0.478) ✓      | P07,P08,P03 ✓            | F08,F05,F14 ✓          | P07 (3) ✓       | P07,P01,P02 ✓   | changed charge mind order placing right    |
|   8 | Can I use two coupons together?                                       | P08       | P08 (0.413) ✓            | F09→P07/P08 (0.380) ✓  | P08,P06,P07 ✓            | F09,F08,F07 ✓          | P01 (0) ✗       | P01,P02,P03 ✗   | coupons use                                |
|   9 | I got a new SIM and need to update my registered number               | P09       | P09 (0.481) ✓            | F10→P08/P09 (0.365) ✓  | P09,P10,P08 ✓            | F10,F11,F12 ✓          | P09 (2) ✓       | P09,P10,P01 ✓   | got need new number registered sim update  |
|  10 | The app freezes whenever I open the cart                              | P10       | P10 (0.519) ✓            | F12→P10/P11 (0.411) ✓  | P10,P04,P06 ✓            | F12,F11,F03 ✓          | P10 (1) ✓       | P10,P01,P02 ✓   | app cart freezes open                      |
|  11 | Do Gold members pay delivery fee on small orders?                     | P11       | P11 (0.615) ✓            | F07→P06/P07 (0.484) ✗  | P11,P06,P07 ✓            | F07,F00,F08 ✗          | P11 (4) ✓       | P11,P06,P01 ✓   | delivery fee gold members orders pay small |
|  12 | Nobody solved my issue for three days, who do I talk to?              | P12       | P03 (0.327) ✗            | F14→P12 (0.304) ✓      | P03,P10,P05 ✗            | F14,F12,F03 ✓          | P02 (1) ✗       | P02,P11,P01 ✗   | days issue solved talk                     |

fixed chunk -> overlapping policies: {"F00": ["P01"], "F01": ["P01", "P02"], "F02": ["P02"], "F03": ["P02", "P03"], "F04": ["P03", "P04"], "F05": ["P04", "P05"], "F06": ["P05", "P06"], "F07": ["P06", "P07"], "F08": ["P07"], "F09": ["P07", "P08"], "F10": ["P08", "P09"], "F11": ["P09", "P10"], "F12": ["P10", "P11"], "F13": ["P11", "P12"], "F14": ["P12"]}
