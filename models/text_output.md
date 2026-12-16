# Output of `python -m src.text`

## 1. Cleaning check over all 900 tickets (True = still present): {'web address': False, 'mention': False, 'hashtag': False, 'order reference': False, 'punctuation/digit': False}
| ticket_id   | original                                                                                                          | clean_text                                                                                                      | preprocess                                                               |
|:------------|:------------------------------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------------------------------|:-------------------------------------------------------------------------|
| T0545       | I was promised a refund but nothing has come back to my account, very disappointed!!!                             | i was promised a refund but nothing has come back to my account very disappointed                               | promis refund come account disappoint                                    |
| T0161       | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT                                               | got paneer instead of chicken wrong item delivered this is urgent                                               | got paneer instead chicken wrong item deliv urgent                       |
| T0439       | CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT                                                 | card was charged and the app says payment pending this is urgent                                                | card charg app say payment pend urgent                                   |
| T0261       | `incomplete order delivered, the raita is absent https://help.example.com/t/6474`                                 | incomplete order delivered the raita is absent                                                                  | incomplet order deliv raita absent                                       |
| T0390       | MONEY GOT DEBITED FROM MY ACCOUNT BUT THE ORDER WAS NOT CONFIRMED, ALSO FOOD QUALITY WAS TERRIBLE, KINDLY RESOLVE | money got debited from my account but the order was not confirmed also food quality was terrible kindly resolve | money got debit account order confirm food qualiti terribl kindli resolv |

## Stemming vs lemmatization (word, Porter stem, WordNet lemma as verb, WordNet lemma as noun)
| word       | porter stem   | lemma (verb)   | lemma (noun, default)   |
|:-----------|:--------------|:---------------|:------------------------|
| delayed    | delay         | delay          | delayed                 |
| charged    | charg         | charge         | charged                 |
| increasing | increas       | increase       | increasing              |
| cancelled  | cancel        | cancel         | cancelled               |
| credited   | credit        | credit         | credited                |
| deducted   | deduct        | deduct         | deducted                |
| freezing   | freez         | freeze         | freezing                |
| items      | item          | items          | item                    |
| refund     | refund        | refund         | refund                  |
| quality    | qualiti       | quality        | quality                 |

Bag of Words: vocabulary 170, shape (900, 170), zero cells 96.13 %
TF-IDF: vocabulary 170, shape (900, 170), zero cells 96.13 %

## Manual TF-IDF: ticket index 7 (T0353)
original: money got debited from my account but the order was not confirmed, also how many more days will the refund take to reflect, thanks
preprocessed tokens: ['money', 'got', 'debit', 'account', 'order', 'confirm', 'day', 'refund', 'reflect', 'thank']
count('refund') = 1, total terms = 10, tf = 0.100000
documents = 900, documents containing 'refund' = 129, idf = ln(900/129) = 1.942582
tf x idf = 0.194258; tfidf_manual(...) = 0.194258
| term    |   tfidf_manual |
|:--------|---------------:|
| confirm |       0.36669  |
| debit   |       0.36669  |
| reflect |       0.36669  |
| day     |       0.316481 |
| account |       0.261274 |

## 3. Class balance
| category              |   tickets |
|:----------------------|----------:|
| app_or_account        |       150 |
| food_quality          |       150 |
| late_delivery         |       150 |
| payment_failure       |       150 |
| refund_status         |       150 |
| wrong_or_missing_item |       150 |

## 4. Classifier 1: TF-IDF (unigrams + bigrams, fitted on training tickets) + logistic regression
train / test sizes: 720 180
|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9333 |   0.9333 |     0.9333 |        30 |
| food_quality          |      1      |   0.9667 |     0.9831 |        30 |
| late_delivery         |      0.9355 |   0.9667 |     0.9508 |        30 |
| payment_failure       |      0.9375 |   1      |     0.9677 |        30 |
| refund_status         |      0.9643 |   0.9    |     0.931  |        30 |
| wrong_or_missing_item |      0.9667 |   0.9667 |     0.9667 |        30 |
| macro avg             |      0.9562 |   0.9556 |     0.9554 |       180 |
macro-F1: 0.9554
|                            |   pred app_or_account |   pred food_quality |   pred late_delivery |   pred payment_failure |   pred refund_status |   pred wrong_or_missing_item |
|:---------------------------|----------------------:|--------------------:|---------------------:|-----------------------:|---------------------:|-----------------------------:|
| true app_or_account        |                    28 |                   0 |                    1 |                      1 |                    0 |                            0 |
| true food_quality          |                     0 |                  29 |                    0 |                      0 |                    1 |                            0 |
| true late_delivery         |                     1 |                   0 |                   29 |                      0 |                    0 |                            0 |
| true payment_failure       |                     0 |                   0 |                    0 |                     30 |                    0 |                            0 |
| true refund_status         |                     1 |                   0 |                    0 |                      1 |                   27 |                            1 |
| true wrong_or_missing_item |                     0 |                   0 |                    1 |                      0 |                    0 |                           29 |

## 5. Classifier 2: all-MiniLM-L6-v2 embeddings + PyTorch MLP; embedding matrix shape (900, 384)
optimizer Adam lr=0.001 weight_decay=0.0001, dropout 0.3, epochs 200, full-batch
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
|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| app_or_account        |      0.9375 |   1      |     0.9677 |        30 |
| food_quality          |      1      |   0.9667 |     0.9831 |        30 |
| late_delivery         |      1      |   0.9667 |     0.9831 |        30 |
| payment_failure       |      1      |   1      |     1      |        30 |
| refund_status         |      0.9655 |   0.9333 |     0.9492 |        30 |
| wrong_or_missing_item |      0.9677 |   1      |     0.9836 |        30 |
| macro avg             |      0.9785 |   0.9778 |     0.9778 |       180 |
macro-F1: 0.9778
|                            |   pred app_or_account |   pred food_quality |   pred late_delivery |   pred payment_failure |   pred refund_status |   pred wrong_or_missing_item |
|:---------------------------|----------------------:|--------------------:|---------------------:|-----------------------:|---------------------:|-----------------------------:|
| true app_or_account        |                    30 |                   0 |                    0 |                      0 |                    0 |                            0 |
| true food_quality          |                     0 |                  29 |                    0 |                      0 |                    1 |                            0 |
| true late_delivery         |                     1 |                   0 |                   29 |                      0 |                    0 |                            0 |
| true payment_failure       |                     0 |                   0 |                    0 |                     30 |                    0 |                            0 |
| true refund_status         |                     1 |                   0 |                    0 |                      0 |                   28 |                            1 |
| true wrong_or_missing_item |                     0 |                   0 |                    0 |                      0 |                    0 |                           30 |

## 6. Comparison
|                       |   TF-IDF + LR F1 |   MiniLM + MLP F1 |
|:----------------------|-----------------:|------------------:|
| app_or_account        |           0.9333 |            0.9677 |
| food_quality          |           0.9831 |            0.9831 |
| late_delivery         |           0.9508 |            0.9831 |
| payment_failure       |           0.9677 |            1      |
| refund_status         |           0.931  |            0.9492 |
| wrong_or_missing_item |           0.9667 |            0.9836 |
| macro-F1              |           0.9554 |            0.9778 |
## Test tickets misclassified by at least one classifier: 8
| ticket_id   | text                                                                                                                                                         | true                  | TF-IDF + LR           | MiniLM + MLP          |
|:------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------|:----------------------|:----------------------|
| T0596       | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!                    | refund_status         | wrong_or_missing_item | wrong_or_missing_item |
| T0547       | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks                                    | refund_status         | payment_failure       | refund_status         |
| T0514       | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status         | app_or_account        | app_or_account        |
| T0177       | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice   | wrong_or_missing_item | late_delivery         | wrong_or_missing_item |
| T0646       | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!                  | food_quality          | refund_status         | refund_status         |
| T0091       | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank                           | late_delivery         | app_or_account        | app_or_account        |
| T0836       | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck                                        | app_or_account        | late_delivery         | app_or_account        |
| T0756       | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761                       | app_or_account        | payment_failure       | app_or_account        |
