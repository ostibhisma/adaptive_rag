import re
import string
from collections import Counter

def retrieval_metrics(retrieved_docs, gold):
    retrieved = [document["title"] for document in retrieved_docs]
    retrieved_set = set(retrieved)
    hits = [title for title in retrieved if title in gold]
    recall = len(retrieved_set & gold) / len(gold) if gold else 0.0
    precision = len(set(hits)) / len(retrieved_set) if retrieved_set else 0.0
    reciprocal_rank = 0.0
    for rank, title in enumerate(retrieved, start=1):
        if title in gold:
            reciprocal_rank = 1.0 / rank
            break
    joint = float(bool(gold) and gold.issubset(retrieved_set))
    return {
        "recall": recall,
        "precision": precision,
        "mrr": reciprocal_rank,
        "joint_evidence_recall": joint,
        "retrieved_k": len(retrieved_docs),
        "context_words": sum(len(document["text"].split()) for document in retrieved_docs)
    }

def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text):
        return " ".join(text.split())
    def remove_punc(text):
        return "".join(character for character in text if character not in set(string.punctuation))
    return white_space_fix(remove_articles(remove_punc(str(s).lower())))

def answer_em_f1(prediction, gold):
    predicted_words = normalize_answer(prediction).split()
    reference_words = normalize_answer(gold).split()
    em = float(predicted_words == reference_words)
    common = Counter(predicted_words) & Counter(reference_words)
    matching_words = sum(common.values())
    if not predicted_words or not reference_words:
        return em, float(predicted_words == reference_words)
    precision = matching_words / len(predicted_words)
    recall = matching_words / len(reference_words)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return em, f1
