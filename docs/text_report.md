# Ticket text report (Part C)

All numbers come from `python -m src.text` (full output saved verbatim in `models/text_output.md`), run on
`data/raw/tickets.csv` (900 tickets).

## 1. Text cleaning (`src/text.py`)

`clean_text(s)` works in this order: lowercase → remove web addresses (`https?://\S+|www\.\S+`) → remove order references
(`order #ORD000123`, and bare `ORD000123`) → remove user mentions (`@\w+`) → remove hashtags (`#\w+`) → remove every
character that is not a letter or space (punctuation and digits) → split into word tokens.
Order references are removed before hashtags so that `order #ORD000755` disappears as a whole instead of leaving the word "order".

`preprocess(s)` = `clean_text(s)`, then remove scikit-learn's English stop-word list, then **Porter stemming** (NLTK).

Check over all 900 tickets (True would mean something is still present after `clean_text`):
`{'web address': False, 'mention': False, 'hashtag': False, 'order reference': False, 'punctuation/digit': False}`.

Five original tickets and their cleaned forms:

| ticket_id   | original | clean_text | preprocess |
|:------------|:---|:---|:---|
| T0545       | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |
| T0161       | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| T0439       | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent | card charg app say payment pend urgent |
| T0261       | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| T0390       | MONEY GOT DEBITED FROM MY ACCOUNT BUT THE ORDER WAS NOT CONFIRMED, ALSO FOOD QUALITY WAS TERRIBLE, KINDLY RESOLVE | money got debited from my account but the order was not confirmed also food quality was terrible kindly resolve | money got debit account order confirm food qualiti terribl kindli resolv |

**Stemming vs lemmatization.** Words from this corpus where the two techniques differ (WordNet lemmatizer shown with its
default noun part of speech, which is what it uses without a part-of-speech tagger, and as a verb):

| word       | Porter stem   | lemma (verb)   | lemma (noun, default)   |
|:-----------|:--------------|:---------------|:------------------------|
| delayed    | delay         | delay          | delayed                 |
| charged    | charg         | charge         | charged                 |
| freezing   | freez         | freeze         | freezing                |
| cancelled  | cancel        | cancel         | cancelled               |
| quality    | qualiti       | quality        | quality                 |

Three clear examples: **delayed** (stem `delay`, default lemma `delayed`), **charged** (stem `charg`, lemma `charged`/`charge`)
and **freezing** (stem `freez`, lemma `freezing`/`freeze`).
**Chosen: stemming (Porter).** For routing we only need words with the same meaning to share one feature; stemming always merges
`delay/delayed/delaying` and `cancel/cancelled` without needing a part-of-speech tagger, while the lemmatizer leaves
`delayed` and `charged` untouched unless it is told they are verbs. Stems such as `charg` are not readable words, but the
classifier never shows them to anyone, and stemming needs no extra downloaded dictionary at run time.

## 2. Bag of Words and TF-IDF

Built over all 900 preprocessed tickets.

| matrix | vocabulary size | shape | zero cells |
|---|--:|---|--:|
| Bag of Words (`CountVectorizer`) | 170 | (900, 170) | 96.13 % |
| TF-IDF (`TfidfVectorizer`) | 170 | (900, 170) | 96.13 % |

Both matrices have the same non-zero pattern, so the zero share is identical; only the values differ.

**`tfidf_manual(corpus, doc_index, term)`**: tf = (count of term in the document) / (total terms in the document);
idf = ln(total documents / documents containing the term); returns tf × idf.

Worked example, ticket index 7 (**T0353**), term **refund**:

- Original: "money got debited from my account but the order was not confirmed, also how many more days will the refund take to reflect, thanks"
- Preprocessed tokens (10): `money, got, debit, account, order, confirm, day, refund, reflect, thank`
- tf = 1 / 10 = **0.100000**
- Documents = 900; documents containing `refund` = 129; idf = ln(900 / 129) = ln(6.976744) = **1.942582**
- tf × idf = 0.100000 × 1.942582 = **0.194258**; `tfidf_manual(prep, 7, "refund")` returns **0.194258** (same to six decimals)

Five highest-scoring terms of this ticket under `tfidf_manual`:

| term    |   tfidf_manual |
|:--------|---------------:|
| confirm |       0.36669  |
| debit   |       0.36669  |
| reflect |       0.36669  |
| day     |       0.316481 |
| account |       0.261274 |

`refund` (0.194258) ranks below these because it appears in 129 tickets, so its idf is lower than that of rarer words.

## 3. Class balance

| category              |   tickets |
|:----------------------|----------:|
| app_or_account        |       150 |
| food_quality          |       150 |
| late_delivery         |       150 |
| payment_failure       |       150 |
| refund_status         |       150 |
| wrong_or_missing_item |       150 |

The classes are perfectly balanced, so macro-F1 and accuracy tell a similar story.

## 4. Classifier 1: TF-IDF + logistic regression

Split: 80 / 20, `random_state=42`, stratified on category → 720 train, 180 test (30 per class). The TF-IDF vectoriser
(tokenizer = `preprocess`, unigrams and bigrams, sublinear tf) is fitted on the training tickets only, inside a scikit-learn
`Pipeline` with `LogisticRegression(alpha=0.1, i.e. C = 10)`. Saved to `models/ticket_tfidf_v1.pkl`.

|                       |   precision |   recall |   F1 |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9333 |   0.9333 |     0.9333 |        30 |
| food_quality          |      1      |   0.9667 |     0.9831 |        30 |
| late_delivery         |      0.9355 |   0.9667 |     0.9508 |        30 |
| payment_failure       |      0.9375 |   1      |     0.9677 |        30 |
| refund_status         |      0.9643 |   0.9    |     0.931  |        30 |
| wrong_or_missing_item |      0.9667 |   0.9667 |     0.9667 |        30 |
| macro avg             |      0.9562 |   0.9556 |     0.9554 |       180 |

**Macro-F1: 0.9554** (target ≥ 0.85 met).

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|:---|---:|---:|---:|---:|---:|---:|
| app_or_account        | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality          | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery         | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure       | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status         | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

Every row sums to 30, the true count of each class in the test set.

## 5. Classifier 2: sentence embeddings + PyTorch network

- Input: lightly cleaned tickets (`clean_text` joined back into a string; no stop-word removal, no stemming), encoded with
  `all-MiniLM-L6-v2`. The code asserts that the embedding matrix has 384 columns; its shape is (900, 384).
- Network: `Linear(384, 128) → ReLU → Dropout(0.3) → Linear(128, 6)` (two `nn.Linear` layers with a ReLU between them).
- Loss: `nn.CrossEntropyLoss` on the raw logits and integer class indices (0 to 5, categories in alphabetical order).
- Optimiser: **Adam, learning rate 0.001**, weight decay 0.0001; 200 epochs, full batch; `torch.manual_seed(42)`.
- Loop per epoch, in this order: `optimizer.zero_grad()` → `logits = net(X)` → `loss = loss_fn(logits, y)` →
  `loss.backward()` → `optimizer.step()`.
- **Regularization: dropout (0.3)** plus a small weight decay. With only 720 training tickets and 384 inputs, the network
  can memorise the training set quickly; dropout makes it rely on many hidden units instead of a few, and weight decay
  keeps the weights small.
- Evaluation: `net.eval()` inside `torch.no_grad()`, so dropout is off and no gradients or updates happen.
  Saved to `models/ticket_mlp_v1.pt`.

Loss recorded every 10 epochs (test loss and accuracies are measured in evaluation mode without updates, for monitoring only):

|   epoch |   train loss |   test loss |   train accuracy |   test accuracy |
|--------:|-------------:|------------:|-----------------:|----------------:|
|      10 |       1.6916 |      1.6781 |           0.7708 |          0.7833 |
|      20 |       1.5242 |      1.5049 |           0.8847 |          0.8944 |
|      30 |       1.3018 |      1.2771 |           0.9042 |          0.9167 |
|      40 |       1.0498 |      1.0151 |           0.9236 |          0.9333 |
|      50 |       0.7937 |      0.7604 |           0.9292 |          0.9444 |
|      60 |       0.5861 |      0.5507 |           0.9389 |          0.95   |
|      70 |       0.4283 |      0.4009 |           0.9403 |          0.95   |
|      80 |       0.3355 |      0.3022 |           0.9431 |          0.95   |
|      90 |       0.2653 |      0.2381 |           0.9556 |          0.9611 |
|     100 |       0.2189 |      0.1956 |           0.9625 |          0.9611 |
|     110 |       0.1934 |      0.1664 |           0.9625 |          0.9611 |
|     120 |       0.1671 |      0.1451 |           0.9667 |          0.9667 |
|     130 |       0.1457 |      0.1291 |           0.9708 |          0.9667 |
|     140 |       0.1363 |      0.1172 |           0.975  |          0.9722 |
|     150 |       0.1261 |      0.1079 |           0.9778 |          0.9722 |
|     160 |       0.0961 |      0.1001 |           0.9778 |          0.9778 |
|     170 |       0.0961 |      0.0943 |           0.9806 |          0.9778 |
|     180 |       0.0874 |      0.0889 |           0.9861 |          0.9778 |
|     190 |       0.0781 |      0.0846 |           0.9889 |          0.9778 |
|     200 |       0.0752 |      0.0812 |           0.9958 |          0.9778 |

Test-set results:

|                       |   precision |   recall |   F1 |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9375 |   1      |     0.9677 |        30 |
| food_quality          |      1      |   0.9667 |     0.9831 |        30 |
| late_delivery         |      1      |   0.9667 |     0.9831 |        30 |
| payment_failure       |      1      |   1      |     1      |        30 |
| refund_status         |      0.9655 |   0.9333 |     0.9492 |        30 |
| wrong_or_missing_item |      0.9677 |   1      |     0.9836 |        30 |
| macro avg             |      0.9785 |   0.9778 |     0.9778 |       180 |

**Macro-F1: 0.9778.**

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|:---|---:|---:|---:|---:|---:|---:|
| app_or_account        | 30 | 0 | 0 | 0 | 0 | 0 |
| food_quality          | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery         | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure       | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status         | 1 | 0 | 0 | 0 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

**Overfitting.** Training and test loss fall together the whole way (0.0752 vs 0.0812 at epoch 200), and test accuracy
levels off at 0.9778 from epoch 160 while training accuracy keeps creeping up to 0.9958. So there is no harmful
overfitting within 200 epochs; the small train-test gap that opens at the end (about 2 points of accuracy) shows that
the network is starting to memorise, so training much longer would not help.

## 6. Comparison and error analysis

| category / metric     |   TF-IDF + LR F1 |   MiniLM + MLP F1 |
|:----------------------|-----------------:|------------------:|
| app_or_account        |           0.9333 |            0.9677 |
| food_quality          |           0.9831 |            0.9831 |
| late_delivery         |           0.9508 |            0.9831 |
| payment_failure       |           0.9677 |            1      |
| refund_status         |           0.931  |            0.9492 |
| wrong_or_missing_item |           0.9667 |            0.9836 |
| **macro-F1**          |       **0.9554** |        **0.9778** |

Wrong test predictions. The first four are all of the better classifier's (MiniLM + MLP) errors; it made only four, so the
TF-IDF classifier's other errors follow. Every error ticket carries a second complaint ("also ...").

| # | ticket | text | true | predicted | wrong in | likely cause |
|--:|:--|:--|:--|:--|:--|:--|
| 1 | T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | both | Second, distracting complaint about a wrong item; "wrong item" is a much stronger signal than "money has not returned", which never says "refund". |
| 2 | T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | both | Second complaint ("the app crashes ... cart") dominates; the refund part again lacks the word "refund". |
| 3 | T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | both | Two genuine complaints; the label follows the first one but "refund" is the strongest single word in the corpus, so the second complaint wins (ambiguity). |
| 4 | T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | both | Vocabulary overlap: "tracker is stuck", "does not load" and "screen goes blank" all sound like app faults. |
| 5 | T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | TF-IDF + LR | Distracting second complaint about a declined transaction; "bank", "balance" and "transaction" overlap with payment-failure vocabulary. |
| 6 | T0177 | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK ... | wrong_or_missing_item | late_delivery | TF-IDF + LR | Second complaint about lateness has more distinctive words ("delivery partner", "forever", "tracker") than "not in the package". |
| 7 | T0836 | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck | app_or_account | late_delivery | TF-IDF + LR | Vocabulary overlap on "stuck", which appears in both the app complaint and the tracker complaint, plus a distracting late-delivery clause. |
| 8 | T0756 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | TF-IDF + LR | Second complaint about a failed wallet payment; "delivery address" also overlaps with delivery words. |

**Chosen router for Parts E and F: MiniLM + MLP.** It has the higher macro-F1 (0.9778 vs 0.9554) and a higher or equal F1 in
every class, and because it works on sentence meaning rather than exact word stems it copes better with paraphrases a
customer might use (for example "has not arrived" vs "is late"). The embedding model is needed anyway for policy retrieval
(Part D) and memory (Part E), so routing adds only a tiny network on top. **Limitation:** this choice was made on the test set
(as the brief allows for this one decision), so the 0.9778 is slightly optimistic as an estimate for new tickets.

`classify_ticket(text)` in `src/text.py` returns `(category, confidence)` from this classifier;
`classify_ticket("my order has not arrived and it is late")` returns `('late_delivery', 0.9835)`. The TF-IDF model stays
available as `classify_ticket_tfidf(text)`, which also returns `late_delivery` (0.8377) for that sentence.
