"""Part E: conversation memory with a buffer, key facts and a vector memory."""
import re

from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150          # tokens approximated as whitespace-separated words

NAME_RE = re.compile(r"\b(?i:i am|i'm|my name is)\s+([A-Z][a-zA-Z]+)")
CITY_RE = re.compile(r"\b(?i:from)\s+([A-Z][a-zA-Z]+)")
ORDER_RE = re.compile(r"\bORD\d{6}\b")


def count_tokens(text):
    return len(str(text).split())


class Memory:
    """Three memory parts for one customer session.

    buffer      list of {'role': 'user' | 'AI', 'text'} holding every turn (never trimmed)
    key_facts   dict with 'name', 'city', 'last_order_id' (read with .get and a default)
    vectors     list of {'turn', 'text', 'vector'} for every user turn (sentence embeddings)
    """

    def __init__(self, max_context_tokens=MAX_CONTEXT_TOKENS):
        self.buffer = []
        self.key_facts = {}
        self.vectors = []
        self.max_context_tokens = max_context_tokens
        self.user_turns = 0

    # ------------------------------------------------------------- writing
    def update_key_facts(self, text):
        name, city, order = NAME_RE.search(text), CITY_RE.search(text), ORDER_RE.findall(text)
        if name:
            self.key_facts["name"] = name.group(1)
        if city:
            self.key_facts["city"] = city.group(1)
        if order:
            self.key_facts["last_order_id"] = order[-1]
        return self.key_facts

    def add_user_turn(self, text):
        """Store a user turn in the buffer, the key facts and the vector memory; returns its turn number."""
        self.user_turns += 1
        self.buffer.append({"role": "user", "text": text})
        self.update_key_facts(text)
        self.vectors.append({"turn": self.user_turns, "text": text, "vector": embed([text])[0]})
        return self.user_turns

    def add_ai_turn(self, text):
        self.buffer.append({"role": "AI", "text": text})

    # ------------------------------------------------------------- reading
    def get_fact(self, key, default="unknown"):
        return self.key_facts.get(key, default)

    def recall(self, query, k=2):
        """Return the k past user turns most similar to `query`: [{'turn', 'text', 'score'}], best first."""
        if not self.vectors:
            return []
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": round(cosine_sim(q, v["vector"]), 4)}
                  for v in self.vectors]
        return sorted(scored, key=lambda r: -r["score"])[:k]

    def history_for_prompt(self):
        """Most recent buffer turns whose total word count fits within max_context_tokens.

        Returns (turns, tokens, dropped): the kept turns in order, their token count, and how many older turns were
        left out of this view (they stay in self.buffer, the key facts and the vector memory).
        """
        kept, tokens = [], 0
        for turn in reversed(self.buffer):
            n = count_tokens(f"{turn['role']}: {turn['text']}")
            if tokens + n > self.max_context_tokens:
                break
            kept.append(turn)
            tokens += n
        kept.reverse()
        return kept, tokens, len(self.buffer) - len(kept)

    def key_facts_text(self):
        return (f"name: {self.get_fact('name')}; city: {self.get_fact('city')}; "
                f"last order ID: {self.get_fact('last_order_id', 'none')}")
