"""Part D: policy chunking, embeddings, cosine similarity, a plain-file vector store, retrieval and its evaluation.

Run from the repository root:  python -m src.rag
Writes data/processed/policy_store.json (section chunks) and data/processed/policy_store_fixed.json
(200-character chunks), and prints every number used in docs/rag_report.md (also saved to models/rag_output.md).
"""
import json
import os
import re

import numpy as np

from src.text import ENGLISH_STOP_WORDS, clean_text, embed

POLICIES_RAW = os.path.join("data", "raw", "policies.md")
SECTION_STORE = os.path.join("data", "processed", "policy_store.json")
FIXED_STORE = os.path.join("data", "processed", "policy_store_fixed.json")
FIXED_SIZE = 200

EVAL_QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]

SECTION_RE = re.compile(r"^## (P\d{2}) - (.+)$", re.MULTILINE)
_cache = {}


# ----------------------------------------------------------------- chunking
def read_handbook(path=POLICIES_RAW):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_spans(text):
    """(policy_id, start, end) character span of each '## Pxx' section in the handbook text."""
    heads = list(SECTION_RE.finditer(text))
    return [(m.group(1), m.start(), heads[i + 1].start() if i + 1 < len(heads) else len(text))
            for i, m in enumerate(heads)]


def section_chunker(text):
    """One chunk per policy section: {'chunk_id': 'P01', 'title', 'text', 'start', 'end'}.

    The text keeps the policy ID and title line ('P01 - Late Delivery Compensation') followed by the body.
    """
    chunks = []
    for pid, start, end in section_spans(text):
        block = text[start:end].strip()
        title_line, body = block.split("\n", 1)
        title = title_line.replace("## ", "").split(" - ", 1)[1]
        chunks.append({"chunk_id": pid, "title": title, "text": f"{pid} - {title}\n{body.strip()}",
                       "start": start, "end": end})
    return chunks


def fixed_size_chunker(text, size=FIXED_SIZE):
    """Cut the whole handbook into consecutive chunks of `size` characters (the last one may be shorter)."""
    return [{"chunk_id": f"F{i // size:02d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def fixed_chunk_policies(chunk, spans):
    """Policy IDs whose section text overlaps this fixed-size chunk."""
    return [pid for pid, s, e in spans if chunk["start"] < e and chunk["end"] > s]


# ----------------------------------------------------------------- similarity
def cosine_sim(a, b):
    """Cosine similarity of two vectors: dot(a, b) / (|a| * |b|)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = np.sqrt(np.dot(a, a)) * np.sqrt(np.dot(b, b))
    return float(np.dot(a, b) / denom) if denom else 0.0


def check_cosine(vectors, n_pairs=40, seed=42):
    """Compare cosine_sim with sklearn's cosine_similarity on random pairs; return (n_pairs, max abs difference)."""
    from sklearn.metrics.pairwise import cosine_similarity
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_pairs):
        i, j = rng.integers(len(vectors), size=2)
        ref = cosine_similarity(vectors[i].reshape(1, -1), vectors[j].reshape(1, -1))[0, 0]
        diffs.append(abs(cosine_sim(vectors[i], vectors[j]) - ref))
    max_diff = max(diffs)
    assert max_diff < 1e-6, max_diff
    return n_pairs, max_diff


# ----------------------------------------------------------------- store and retrieval
def build_store(chunks, path):
    """Embed chunks and save [{'chunk_id', 'text', 'vector'}] as JSON; returns the store."""
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape[1] == 384
    store = [{"chunk_id": c["chunk_id"], "text": c["text"], "vector": v.tolist()} for c, v in zip(chunks, vecs)]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(store, f)
    return store


def load_store(path=SECTION_STORE):
    if path not in _cache:
        if not os.path.exists(path):
            build_store(section_chunker(read_handbook()), path)
        with open(path, encoding="utf-8") as f:
            store = json.load(f)
        for e in store:
            e["vector"] = np.asarray(e["vector"], dtype=np.float32)
        _cache[path] = store
    return _cache[path]


def retrieve(query, k=3, store=None):
    """Embed `query` with all-MiniLM-L6-v2, score every chunk with cosine_sim and return the top k as
    [{'chunk_id', 'text', 'score'}] in descending score order (section store by default)."""
    store = load_store() if store is None else store
    q = embed([query])[0]
    scored = [{"chunk_id": e["chunk_id"], "text": e["text"], "score": cosine_sim(q, e["vector"])} for e in store]
    return sorted(scored, key=lambda r: -r["score"])[:k]


def keyword_tokens(s):
    return {t for t in clean_text(s) if t not in ENGLISH_STOP_WORDS}


def keyword_retrieve(query, chunks, k=3):
    """Baseline: score = number of distinct query words (lowercased, stop words removed) found in the chunk."""
    q = keyword_tokens(query)
    scored = [{"chunk_id": c["chunk_id"], "text": c["text"], "score": len(q & keyword_tokens(c["text"]))}
              for c in chunks]
    return sorted(scored, key=lambda r: -r["score"])[:k]     # stable sort: ties keep handbook order


# ----------------------------------------------------------------- evaluation
def main():
    import pandas as pd
    lines = []

    def out(*p):
        s = " ".join(str(x) for x in p)
        print(s)
        lines.append(s)

    text = read_handbook()
    spans = section_spans(text)
    sec, fix = section_chunker(text), fixed_size_chunker(text)
    out(f"## 1. Chunking\nhandbook characters: {len(text)}; section chunks: {len(sec)}; fixed-size (200 chars) chunks: {len(fix)}")
    assert len(sec) == 12 and all(c["chunk_id"] == f"P{i + 1:02d}" for i, c in enumerate(sec))
    mid = []
    for c in fix:
        s, e = c["start"], c["end"]
        cut_start = s > 0 and text[s - 1].isalnum() and text[s].isalnum()
        cut_end = e < len(text) and text[e - 1].isalnum() and text[e].isalnum()
        if cut_start or cut_end:
            mid.append((c["chunk_id"], cut_start, cut_end, c["text"]))
    out(f"fixed chunks that start or end inside a word: {len(mid)} of {len(fix)}")
    for cid, cs, ce, t in mid[:3]:
        out(f"{cid} (starts mid-word: {cs}, ends mid-word: {ce}): {t!r}")
    out("")

    sec_store = build_store(sec, SECTION_STORE)
    fix_store = build_store(fix, FIXED_STORE)
    _cache[SECTION_STORE] = [{**e, "vector": np.asarray(e["vector"], dtype=np.float32)} for e in sec_store]
    fix_store = [{**e, "vector": np.asarray(e["vector"], dtype=np.float32)} for e in fix_store]
    out("## 2. Embeddings: section matrix", (len(sec_store), len(sec_store[0]["vector"])),
        "fixed matrix", (len(fix_store), len(fix_store[0]["vector"])))
    allv = np.array([e["vector"] for e in sec_store + fix_store])
    n, md = check_cosine(allv)
    out(f"cosine_sim vs sklearn cosine_similarity on {n} pairs: largest absolute difference = {md:.3e}")
    out("")

    fix_pol = {c["chunk_id"]: fixed_chunk_policies(c, spans) for c in fix}
    rows, hits = [], {"semantic (section)": [0, 0], "semantic (fixed 200)": [0, 0], "keyword (section)": [0, 0]}
    for i, (q, gold) in enumerate(EVAL_QUESTIONS, 1):
        rs = retrieve(q, 3, _cache[SECTION_STORE])
        rf = retrieve(q, 3, fix_store)
        rk = keyword_retrieve(q, sec, 3)
        ok = {"semantic (section)": [r["chunk_id"] == gold for r in rs],
              "semantic (fixed 200)": [gold in fix_pol[r["chunk_id"]] for r in rf],
              "keyword (section)": [r["chunk_id"] == gold for r in rk]}
        for m, flags in ok.items():
            hits[m][0] += flags[0]
            hits[m][1] += any(flags)
        rows.append({"#": i, "question": q, "correct": gold,
                     "semantic section top-1": f"{rs[0]['chunk_id']} ({rs[0]['score']:.3f})" + (" ✓" if ok["semantic (section)"][0] else " ✗"),
                     "semantic fixed top-1": f"{rf[0]['chunk_id']}→{'/'.join(fix_pol[rf[0]['chunk_id']]) or '-'} ({rf[0]['score']:.3f})" + (" ✓" if ok["semantic (fixed 200)"][0] else " ✗"),
                     "semantic section top-3": ",".join(r["chunk_id"] for r in rs) + (" ✓" if any(ok["semantic (section)"]) else " ✗"),
                     "semantic fixed top-3": ",".join(r["chunk_id"] for r in rf) + (" ✓" if any(ok["semantic (fixed 200)"]) else " ✗"),
                     "keyword top-1": f"{rk[0]['chunk_id']} ({rk[0]['score']})" + (" ✓" if ok["keyword (section)"][0] else " ✗"),
                     "keyword top-3": ",".join(r["chunk_id"] for r in rk) + (" ✓" if any(ok["keyword (section)"]) else " ✗"),
                     "query words": " ".join(sorted(keyword_tokens(q)))})
    out("## 3-4. Retrieval evaluation (12 in-scope questions)")
    summ = pd.DataFrame([{"method": m, "hit@1": f"{h1}/12 ({h1 / 12 * 100:.1f} %)", "hit@3": f"{h3}/12 ({h3 / 12 * 100:.1f} %)"}
                         for m, (h1, h3) in hits.items()])
    out(summ.to_markdown(index=False))
    out("")
    out(pd.DataFrame(rows).to_markdown(index=False))
    out("")
    out("fixed chunk -> overlapping policies:", json.dumps(fix_pol))
    with open(os.path.join("models", "rag_output.md"), "w", encoding="utf-8") as f:
        f.write("# Output of `python -m src.rag`\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
