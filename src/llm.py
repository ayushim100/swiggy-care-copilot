"""Part D: prompt builder, deterministic mock LLM and grounded answer().

No network call is made anywhere in this file: mock_llm is plain Python string handling.

Run from the repository root:  python -m src.llm
Prints the top-1 score of the 12 in-scope and 3 out-of-scope questions, MIN_SCORE, and every answer
(also saved to models/llm_output.md).
"""
import os
import re

from src.rag import EVAL_QUESTIONS, OUT_OF_SCOPE, retrieve

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
NO_POLICY = "No policy found for this question."
INSUFFICIENT_TAG = "[INSUFFICIENT]"
MAX_WORDS = 80

# Minimum top-1 cosine score for the retrieved context to count as sufficient.
# Evidence (docs/rag_report.md): the 3 out-of-scope questions score at most 0.1665 and the lowest in-scope
# top-1 is 0.2272, so 0.20 sits in the gap: all 3 out-of-scope questions are refused, no in-scope one is.
MIN_SCORE = 0.20

GOAL_TEXT = ("You are the Swiggy Care Copilot. Answer the customer's question using the care policy "
             "handbook and the tool results given below.")
_TAG_LINE_RE = re.compile(r"^\[([A-Z0-9_]+)\]\s?(.*)$")


def _static_prompt():
    with open(SYSTEM_PROMPT_PATH, encoding="utf-8") as f:
        return f.read().strip()


def format_chunk(tag, text):
    """One Context line: '[TAG] text'; the chunk's own lines are joined with ' | ' so a policy chunk reads
    '[P05] P05 - Failed Payments with Amount Deducted | If money is deducted ...'."""
    lines = [" ".join(ln.split()) for ln in str(text).splitlines() if ln.strip()]
    return f"[{tag}] " + " | ".join(lines)


def build_prompt(query, chunks, history=None):
    """Return the full prompt string with the labelled sections Goal, History, Context, Constraint, Format, Example.

    chunks: list of dicts with 'tag' (policy ID, 'MEMORY', 'TOOL', ...) and 'text', in priority order
            (the first chunk is what the answer is built from). An empty list marks the context as insufficient.
    history: optional string (key facts, recent turns, recalled turns) placed in its own History section.
    """
    if chunks:
        context = "\n".join(format_chunk(c["tag"], c["text"]) for c in chunks)
    else:
        context = format_chunk("INSUFFICIENT", "The retrieved policies do not cover this question.")
    parts = [f"### Goal\n{GOAL_TEXT}\nCustomer question: {query}"]
    parts.append("### History\n" + (history.strip() if history and history.strip() else "(none)"))
    parts.append(f"### Context\n{context}")
    parts.append(_static_prompt())
    return "\n\n".join(parts) + "\n"


def _context_lines(prompt):
    m = re.search(r"^### Context\n(.*?)(?=^### |\Z)", prompt, flags=re.MULTILINE | re.DOTALL)
    if not m:
        return []
    return [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip()]


def _strip_title(text):
    """Drop a leading 'P01 - Title | ' heading so the answer reads as plain sentences."""
    return re.sub(r"^P\d{2} - [^|]*\|\s*", "", text).replace(" | ", " ").strip()


def _trim_words(text, limit=MAX_WORDS - 2):
    """Keep whole sentences while the answer stays under the word limit (always at least the first sentence)."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    out, n = [], 0
    for s in sentences:
        w = len(s.split())
        if out and n + w > limit:
            break
        out.append(s)
        n += w
    words = " ".join(out).split()
    return " ".join(words[:limit])


def mock_llm(prompt):
    """Deterministic stand-in for an LLM.

    Parses the Context section of the prompt. If it is marked [INSUFFICIENT] (or empty) it returns exactly
    'No policy found for this question.'. Otherwise it builds the answer only from the FIRST context chunk and
    ends it with that chunk's source tag in square brackets, e.g. '... [P05]' or '... [MEMORY]'.
    """
    lines = _context_lines(prompt)
    if not lines or lines[0].startswith(INSUFFICIENT_TAG):
        return NO_POLICY
    m = _TAG_LINE_RE.match(lines[0])
    if not m:
        return NO_POLICY
    tag, text = m.group(1), m.group(2)
    body = _trim_words(_strip_title(text))
    return f"{body} [{tag}]"


def policy_chunks(results):
    return [{"tag": r["chunk_id"], "text": r["text"], "score": r["score"]} for r in results]


def answer(query, k=3, history=None, return_details=False):
    """Retrieve the top-k policy chunks, check sufficiency with MIN_SCORE, build the prompt and call mock_llm."""
    results = retrieve(query, k=k)
    sufficient = bool(results) and results[0]["score"] >= MIN_SCORE
    prompt = build_prompt(query, policy_chunks(results) if sufficient else [], history)
    reply = mock_llm(prompt)
    if return_details:
        return {"answer": reply, "top1": results[0]["chunk_id"], "top1_score": results[0]["score"],
                "sufficient": sufficient, "prompt": prompt}
    return reply


def main():
    import pandas as pd
    lines = []

    def out(*p):
        s = " ".join(str(x) for x in p)
        print(s)
        lines.append(s)

    rows = []
    for q, gold in EVAL_QUESTIONS + [(q, None) for q in OUT_OF_SCOPE]:
        d = answer(q, return_details=True)
        cited = re.findall(r"\[(P\d{2}|MEMORY)\]$", d["answer"])
        rows.append({"question": q, "expected": gold or "refuse", "top-1": d["top1"],
                     "top-1 score": round(d["top1_score"], 4), "cited": cited[0] if cited else "-",
                     "correct": (cited[:1] == [gold]) if gold else d["answer"] == NO_POLICY,
                     "answer": d["answer"]})
    df = pd.DataFrame(rows)
    ins, oos = df[df.expected != "refuse"], df[df.expected == "refuse"]
    out(f"MIN_SCORE = {MIN_SCORE}")
    out(f"out-of-scope top-1 scores: max {oos['top-1 score'].max():.4f}; in-scope top-1 scores: min {ins['top-1 score'].min():.4f}, "
        f"lowest score of a correct top-1: {ins[ins['top-1'] == ins['expected']]['top-1 score'].min():.4f}")
    out(f"in-scope answered with the correct policy ID: {int(ins.correct.sum())}/12; "
        f"in-scope wrongly refused: {int((ins.answer == NO_POLICY).sum())}/12; "
        f"out-of-scope correctly refused: {int(oos.correct.sum())}/3")
    out(df.drop(columns=["answer"]).to_markdown(index=False))
    out("")
    for r in rows:
        out(f"- Q: {r['question']}\n  A: {r['answer']}")
    out("\n## Example prompt (question 5)\n```text\n" + answer(EVAL_QUESTIONS[4][0], return_details=True)["prompt"] + "```")
    out("\nDeterminism check (same prompt twice gives the same output):",
        mock_llm(build_prompt("x", [{"tag": "P02", "text": "A. B."}])) == mock_llm(build_prompt("x", [{"tag": "P02", "text": "A. B."}])))
    with open(os.path.join("models", "llm_output.md"), "w", encoding="utf-8") as f:
        f.write("# Output of `python -m src.llm`\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
