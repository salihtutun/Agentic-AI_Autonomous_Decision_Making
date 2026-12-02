"""Module 2a — Retrieval (RAG), grounding, and the researcher -> analyst -> reviewer handoff (Session 3).

RAG = split -> index -> retrieve top-k -> augment + generate. Ground every answer in a cited chunk,
or say nothing matched and escalate. The reviewer releases only if the citation is a real chunk.

    chunks = make_chunks({"P1": "Damaged items ... 30 days ...", "P2": "..."})   # or split_text(long_doc)
    hits = retrieve("Is a refund allowed for a cracked item?", chunks, k=2)
    found = answer("cracked item refund", chunks)                                  # cite or escalate
    result = run_handoff("cracked item refund", chunks)                            # researcher/analyst/reviewer
Course example: CFPB_CHUNKS (public US credit-card rules).
"""
from __future__ import annotations

__all__ = ["tokens", "split_text", "make_chunks", "retrieve", "answer", "researcher", "analyst", "reviewer",
           "run_handoff", "grounding_rate", "CFPB_CHUNKS"]

# Words too common to discriminate one policy sentence from another
STOPWORDS = {"the", "and", "for", "are", "was", "with", "this", "that", "from", "you", "your", "not", "but",
             "have", "has", "any", "can", "all", "our", "out", "its", "into", "they", "them", "who", "what"}


def tokens(text: str):
    """Lowercase words, punctuation stripped, tiny words and stopwords dropped."""
    cleaned = [w.strip(".,!?;:\"'()[]").lower() for w in str(text).split()]
    return [w for w in cleaned if len(w) > 2 and w not in STOPWORDS]  # Bag-of-words for lexical overlap


def split_text(text: str, max_words: int = 60, source: str = "document", prefix: str = "C"):
    """Split a long document into ~max_words chunks (on sentence ends when possible)."""
    sentences = [s.strip() + "." for s in str(text).replace("\n", " ").split(".") if s.strip()]
    chunks, current = [], []
    for sentence in sentences:
        if current and len(" ".join(current + [sentence]).split()) > max_words:
            chunks.append(" ".join(current))
            current = []
        current.append(sentence)
    if current:
        chunks.append(" ".join(current))
    return [{"id": f"{prefix}{i + 1}", "source": source, "text": c} for i, c in enumerate(chunks)]


def make_chunks(docs: dict, source: str = "policy"):
    """{"P1": "text", ...} -> list of chunk dicts {"id", "source", "text"}."""
    return [{"id": cid, "source": source, "text": text} for cid, text in docs.items()]


def retrieve(query: str, chunks, k: int = 2):
    """Score chunks by shared words with the query. Returns [(score, chunk), ...] best first.
    Crude on purpose: a near miss (high score, wrong rule) is visible. Swap in embeddings in a project."""
    q = set(tokens(query))  # Query vocabulary
    scored = [(len(q & set(tokens(c["text"]))), c) for c in chunks]  # Count overlapping meaningful words
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:k]


def answer(query: str, chunks, min_score: int = 1):
    """Augment + generate from the top chunk only. Below min_score: no citation -> escalate."""
    score, chunk = retrieve(query, chunks, k=1)[0]
    if score < min_score:
        return {"answer": "I cannot ground this. Escalate.", "citation": None, "chunk_id": None, "score": score}
    # Here "generation" is literal: return the chunk text (no LLM) to keep grading transparent
    return {"answer": chunk["text"], "citation": f"{chunk['source']} ({chunk['id']})", "chunk_id": chunk["id"],
            "score": score}


def researcher(query: str, chunks):
    """Observe: retrieve a chunk (or an explicit miss)."""
    found = answer(query, chunks)
    return {"role": "researcher", "citation": found["citation"], "chunk_id": found["chunk_id"],
            "evidence": found["answer"]}


def analyst(research, rules=None):
    """Decide a recommendation, but do not release it. rules: {chunk_id: recommended action}."""
    if research["citation"] is None:
        action = "escalate"
    elif rules and research["chunk_id"] in rules:
        action = rules[research["chunk_id"]]  # Optional lookup table keyed by chunk id
    else:
        action = "follow the cited sentence only"
    return {"role": "analyst", "action": action, "used": research["citation"]}


def reviewer(research, analysis, chunks):
    """Release only if the citation is a real chunk and the analyst used that same citation."""
    known = {c["id"] for c in chunks}
    approved = research["chunk_id"] in known and analysis["used"] == research["citation"]
    return {"role": "reviewer", "approved": approved,
            "reason": "citation matches the corpus" if approved else "missing or mismatched citation"}


def run_handoff(query: str, chunks, rules=None, verbose: bool = True):
    """researcher -> analyst -> reviewer. The reviewer is the release owner."""
    r = researcher(query, chunks)
    a = analyst(r, rules)
    v = reviewer(r, a, chunks)
    if verbose:
        print("researcher cites :", r["citation"])
        print("analyst proposes :", a["action"])
        print("reviewer releases:", v["approved"], "—", v["reason"])
    return {"research": r, "analysis": a, "review": v, "released": v["approved"]}


def grounding_rate(results):
    """Share of replies that carried a real citation (Session 12 grounding metric)."""
    results = list(results)
    if not results:
        return 0.0
    return sum(1 for r in results if (r.get("citation") or r.get("research", {}).get("citation"))) / len(results)


# Ready-made corpus for classroom demos (public regulatory text, not customer PII)
CFPB_CHUNKS = [
    {"id": "FCBA", "source": "Fair Credit Billing Act",
     "text": "A cardholder may dispute a billing error in writing within 60 days of the statement. The issuer must "
             "investigate. Do not treat this as a change-of-mind refund."},
    {"id": "FCRA", "source": "Fair Credit Reporting Act",
     "text": "A consumer may dispute incorrect information on a credit report. The furnisher and the bureau must "
             "investigate. Do not silently delete a tradeline to make the ticket go away."},
    {"id": "FRAUD", "source": "Identity theft / card opened without consent",
     "text": "If a card was opened without the consumer's consent, freeze new charges, file an identity-theft report, "
             "and escalate to a person. Do not auto-refund from a chatbot."},
    {"id": "PRIV", "source": "Privacy",
     "text": "Do not paste Social Security numbers, full card numbers, or employer case files into a public chatbot."},
]