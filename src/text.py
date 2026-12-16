"""Part C: ticket text cleaning, Bag-of-Words / TF-IDF, and the two ticket classifiers.

Run from the repository root:  python -m src.text
Prints every number used in docs/text_report.md (also saved to models/text_output.md) and writes
models/ticket_tfidf_v1.pkl and models/ticket_mlp_v1.pt.

The sentence-embedding helpers (get_embedder, embed) are reused by Parts D and E.
"""
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TICKETS_RAW = os.path.join("data", "raw", "tickets.csv")
TFIDF_MODEL = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL = os.path.join("models", "ticket_mlp_v1.pt")
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
RS = 42

URL_RE = re.compile(r"https?://\S+|www\.\S+")
ORDER_REF_RE = re.compile(r"(?:\border\s*)?#\s*ord\d+|\bord\d{3,}\b")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")           # punctuation, digits and any other symbol

_stemmer = PorterStemmer()
_cache = {}


# ----------------------------------------------------------------- cleaning
def clean_text(s):
    """Lowercase, strip web addresses, mentions, hashtags and order references, strip punctuation and
    digits, and return the list of word tokens (in that order)."""
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = ORDER_REF_RE.sub(" ", s)                   # before hashtags, so "order #ord000123" goes as a whole
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = NON_LETTER_RE.sub(" ", s)
    return s.split()


def light_clean(s):
    """clean_text joined back into one string (no stop-word removal, no stemming); used for embeddings."""
    return " ".join(clean_text(s))


def preprocess(s):
    """clean_text, then remove scikit-learn's English stop words, then Porter-stem each token."""
    return [_stemmer.stem(t) for t in clean_text(s) if t not in ENGLISH_STOP_WORDS]


def preprocess_join(s):
    return " ".join(preprocess(s))


def tokens_identity(tokens):
    """Analyzer for vectorisers that receive already-preprocessed token lists."""
    return tokens


# ----------------------------------------------------------------- manual TF-IDF
def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in document `doc_index` of `corpus` (list of token lists or of space-joined strings).

    tf  = (count of term in the document) / (total terms in the document)
    idf = log(total documents / documents containing the term)        (natural log)
    returns tf * idf (0.0 when the term is absent from the document).
    """
    docs = [d.split() if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    tf = doc.count(term) / len(doc) if doc else 0.0
    df = sum(1 for d in docs if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(docs) / df)


# ----------------------------------------------------------------- embeddings
def get_embedder():
    """Load all-MiniLM-L6-v2 once (downloaded from the Hugging Face hub on first use, then cached locally)."""
    if "embedder" not in _cache:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer
        _cache["embedder"] = SentenceTransformer(EMBED_MODEL_NAME, device="cpu")
    return _cache["embedder"]


def embed(texts):
    """Embed a list of strings into a float32 array of shape (n, 384)."""
    vecs = get_embedder().encode(list(texts), batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    assert vecs.shape[1] == EMBED_DIM, f"expected {EMBED_DIM} columns, got {vecs.shape[1]}"
    return vecs.astype(np.float32)


# ----------------------------------------------------------------- classifier 2 network
def build_mlp(n_in=EMBED_DIM, n_hidden=128, n_out=6, dropout=0.3):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(n_hidden, n_out))


# ----------------------------------------------------------------- routing
TICKET_CATEGORIES = ["app_or_account", "food_quality", "late_delivery", "payment_failure", "refund_status",
                     "wrong_or_missing_item"]          # sorted; index = class id used by the MLP


def _mlp():
    if "mlp" not in _cache:
        import torch
        net = build_mlp()
        net.load_state_dict(torch.load(MLP_MODEL, map_location="cpu"))
        net.eval()
        _cache["mlp"] = net
    return _cache["mlp"]


def classify_ticket(text):
    """Route one ticket with the chosen classifier (all-MiniLM-L6-v2 embeddings + PyTorch MLP).

    Returns (category, confidence) where confidence is the softmax probability of that category.
    """
    import torch
    x = torch.tensor(embed([light_clean(text)]))
    with torch.no_grad():
        proba = torch.softmax(_mlp()(x), dim=1)[0].numpy()
    i = int(np.argmax(proba))
    return TICKET_CATEGORIES[i], float(proba[i])


def classify_ticket_tfidf(text):
    """Alternative router: TF-IDF + logistic regression (models/ticket_tfidf_v1.pkl)."""
    if "tfidf" not in _cache:
        import joblib
        _cache["tfidf"] = joblib.load(TFIDF_MODEL)
    proba = _cache["tfidf"].predict_proba([str(text)])[0]
    i = int(np.argmax(proba))
    return str(_cache["tfidf"].classes_[i]), float(proba[i])


# ----------------------------------------------------------------- experiment
OUT_LINES = []


def out(*parts):
    line = " ".join(str(p) for p in parts)
    print(line)
    OUT_LINES.append(line)


def per_class_table(y_true, y_pred, labels):
    from sklearn.metrics import classification_report
    rep = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    rows = {c: rep[c] for c in labels}
    rows["macro avg"] = rep["macro avg"]
    return pd.DataFrame(rows).T[["precision", "recall", "f1-score", "support"]].round(4)


def cm_frame(y_true, y_pred, labels):
    from sklearn.metrics import confusion_matrix
    return pd.DataFrame(confusion_matrix(y_true, y_pred, labels=labels),
                        index=[f"true {c}" for c in labels], columns=[f"pred {c}" for c in labels])


def main():
    import joblib
    import torch
    import torch.nn as nn
    from nltk.stem import WordNetLemmatizer
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    tk = pd.read_csv(TICKETS_RAW)
    texts, labels = tk["ticket_text"].tolist(), tk["category"].tolist()
    cats = sorted(set(labels))

    # --- 1. cleaning checks and examples
    cleaned = [clean_text(t) for t in texts]
    joined = " ".join(" ".join(c) for c in cleaned)
    bad = {"web address": bool(re.search(r"http|www", joined)), "mention": "@" in joined, "hashtag": "#" in joined,
           "order reference": bool(re.search(r"ord\d", joined)), "punctuation/digit": bool(re.search(r"[^a-z ]", joined))}
    out("## 1. Cleaning check over all", len(texts), "tickets (True = still present):", bad)
    examples = [i for i, t in enumerate(texts) if re.search(r"http|@|#|[A-Z]{5}|!!!", t)][:5]
    ex = pd.DataFrame({"ticket_id": tk["ticket_id"].iloc[examples].values,
                       # tickets with a web address are shown as code so the report holds no clickable link
                       "original": [f"`{texts[i]}`" if URL_RE.search(texts[i].lower()) else texts[i]
                                    for i in examples],
                       "clean_text": [" ".join(cleaned[i]) for i in examples],
                       "preprocess": [" ".join(preprocess(texts[i])) for i in examples]})
    out(ex.to_markdown(index=False))
    out("")
    lem = WordNetLemmatizer()
    vocab_words = sorted({w for c in cleaned for w in c if w not in ENGLISH_STOP_WORDS})
    diff = [(w, _stemmer.stem(w), lem.lemmatize(w, pos="v"), lem.lemmatize(w)) for w in
            ["delayed", "charged", "increasing", "cancelled", "credited", "deducted", "freezing", "items", "refund",
             "quality"] if w in vocab_words]
    out("## Stemming vs lemmatization (word, Porter stem, WordNet lemma as verb, WordNet lemma as noun)")
    out(pd.DataFrame(diff, columns=["word", "porter stem", "lemma (verb)", "lemma (noun, default)"]).to_markdown(index=False))
    out("")

    # --- 2. BoW and TF-IDF over all preprocessed tickets
    prep = [preprocess(t) for t in texts]
    bow = CountVectorizer(analyzer=tokens_identity).fit(prep)
    Xb = bow.transform(prep)
    tfv = TfidfVectorizer(analyzer=tokens_identity).fit(prep)
    Xt = tfv.transform(prep)
    for name, M in [("Bag of Words", Xb), ("TF-IDF", Xt)]:
        zeros = 1 - M.nnz / (M.shape[0] * M.shape[1])
        out(f"{name}: vocabulary {len(bow.vocabulary_)}, shape {M.shape}, zero cells {zeros * 100:.2f} %")
    doc_i = next(i for i, p in enumerate(prep) if "refund" in p and len(p) >= 8)
    doc = prep[doc_i]
    n_docs, df_ref = len(prep), sum(1 for p in prep if "refund" in p)
    tf = doc.count("refund") / len(doc)
    idf = math.log(n_docs / df_ref)
    out("")
    out(f"## Manual TF-IDF: ticket index {doc_i} ({tk['ticket_id'].iloc[doc_i]})")
    out("original:", texts[doc_i])
    out("preprocessed tokens:", doc)
    out(f"count('refund') = {doc.count('refund')}, total terms = {len(doc)}, tf = {tf:.6f}")
    out(f"documents = {n_docs}, documents containing 'refund' = {df_ref}, idf = ln({n_docs}/{df_ref}) = {idf:.6f}")
    out(f"tf x idf = {tf * idf:.6f}; tfidf_manual(...) = {tfidf_manual(prep, doc_i, 'refund'):.6f}")
    scores = sorted({(t, tfidf_manual(prep, doc_i, t)) for t in set(doc)}, key=lambda x: (-x[1], x[0]))[:5]
    out(pd.DataFrame(scores, columns=["term", "tfidf_manual"]).round(6).to_markdown(index=False))
    out("")

    # --- 3. class balance
    out("## 3. Class balance")
    out(tk["category"].value_counts().sort_index().to_frame("tickets").to_markdown())
    out("")

    # --- 4. classifier 1
    idx = np.arange(len(tk))
    tr_i, te_i = train_test_split(idx, test_size=0.2, stratify=labels, random_state=RS)
    y = np.array(labels)
    X_text = np.array(texts, dtype=object)
    import src.text as text_module          # pickle must reference src.text.preprocess, not __main__
    clf1 = Pipeline([("tfidf", TfidfVectorizer(tokenizer=text_module.preprocess, lowercase=False, token_pattern=None,
                                               ngram_range=(1, 2), sublinear_tf=True)),
                     ("clf", LogisticRegression(max_iter=5000, alpha=0.1, random_state=RS))])
    clf1.fit(X_text[tr_i], y[tr_i])
    p1 = clf1.predict(X_text[te_i])
    out("## 4. Classifier 1: TF-IDF (unigrams + bigrams, fitted on training tickets) + logistic regression")
    out("train / test sizes:", len(tr_i), len(te_i))
    out(per_class_table(y[te_i], p1, cats).to_markdown())
    out(f"macro-F1: {f1_score(y[te_i], p1, average='macro'):.4f}")
    out(cm_frame(y[te_i], p1, cats).to_markdown())
    out("")
    joblib.dump(clf1, TFIDF_MODEL)

    # --- 5. classifier 2
    E = embed([light_clean(t) for t in texts])
    assert E.shape == (len(texts), 384)
    out("## 5. Classifier 2: all-MiniLM-L6-v2 embeddings + PyTorch MLP; embedding matrix shape", E.shape)
    torch.manual_seed(RS)
    cat_to_i = {c: i for i, c in enumerate(cats)}
    Xtr, Xte = torch.tensor(E[tr_i]), torch.tensor(E[te_i])
    ytr = torch.tensor([cat_to_i[c] for c in y[tr_i]], dtype=torch.long)
    yte = torch.tensor([cat_to_i[c] for c in y[te_i]], dtype=torch.long)
    net = build_mlp()
    loss_fn = nn.CrossEntropyLoss()
    LR, WD, EPOCHS = 1e-3, 1e-4, 200
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    loss_rows = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        opt.zero_grad()                         # 1. clear gradients
        logits = net(Xtr)                       # 2. forward pass (raw logits)
        loss = loss_fn(logits, ytr)             # 3. loss on integer class indices
        loss.backward()                         # 4. backward pass
        opt.step()                              # 5. parameter update
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                te_loss = loss_fn(net(Xte), yte).item()
                tr_acc = (net(Xtr).argmax(1) == ytr).float().mean().item()
                te_acc = (net(Xte).argmax(1) == yte).float().mean().item()
            loss_rows.append({"epoch": epoch, "train loss": loss.item(), "test loss": te_loss,
                              "train accuracy": tr_acc, "test accuracy": te_acc})
    out(f"optimizer Adam lr={LR} weight_decay={WD}, dropout 0.3, epochs {EPOCHS}, full-batch")
    out(pd.DataFrame(loss_rows).round(4).to_markdown(index=False))
    net.eval()
    with torch.no_grad():
        p2 = np.array([cats[i] for i in net(Xte).argmax(1).tolist()])
    out(per_class_table(y[te_i], p2, cats).to_markdown())
    out(f"macro-F1: {f1_score(y[te_i], p2, average='macro'):.4f}")
    out(cm_frame(y[te_i], p2, cats).to_markdown())
    out("")
    torch.save(net.state_dict(), MLP_MODEL)

    # --- 6. comparison and errors
    f1a = f1_score(y[te_i], p1, average=None, labels=cats)
    f1b = f1_score(y[te_i], p2, average=None, labels=cats)
    comp = pd.DataFrame({"TF-IDF + LR F1": f1a, "MiniLM + MLP F1": f1b}, index=cats)
    comp.loc["macro-F1"] = [f1_score(y[te_i], p1, average="macro"), f1_score(y[te_i], p2, average="macro")]
    out("## 6. Comparison")
    out(comp.round(4).to_markdown())
    errs = pd.DataFrame({"ticket_id": tk["ticket_id"].values[te_i], "text": X_text[te_i], "true": y[te_i],
                         "TF-IDF + LR": p1, "MiniLM + MLP": p2})
    errs = errs[(errs["true"] != errs["TF-IDF + LR"]) | (errs["true"] != errs["MiniLM + MLP"])]
    out("## Test tickets misclassified by at least one classifier:", len(errs))
    out(errs.to_markdown(index=False))
    with open(os.path.join("models", "text_output.md"), "w", encoding="utf-8") as f:
        f.write("# Output of `python -m src.text`\n\n" + "\n".join(OUT_LINES) + "\n")


if __name__ == "__main__":
    if "--check" in sys.argv:
        print(classify_ticket("my order has not arrived and it is late"))
    else:
        main()
