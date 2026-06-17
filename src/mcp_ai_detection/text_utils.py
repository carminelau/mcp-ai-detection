from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]*")
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def split_sentences(text: str) -> list[str]:
    candidates = SENTENCE_BOUNDARY_RE.split(text.strip())
    return [candidate.strip() for candidate in candidates if len(candidate.split()) >= 3]


def ngram_repetition(tokens: list[str], n: int) -> float:
    if len(tokens) < n * 2:
        return 0.0
    grams = [tuple(tokens[index : index + n]) for index in range(len(tokens) - n + 1)]
    counts = Counter(grams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / max(1, len(grams))


def lexical_entropy(tokens: list[str]) -> float:
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    total = len(tokens)
    entropy = -sum((count / total) * math.log2(count / total) for count in counts.values())
    max_entropy = math.log2(max(2, len(counts)))
    return entropy / max_entropy if max_entropy else 0.0


def sentence_jaccard_coherence(sentences: list[str]) -> float:
    if len(sentences) < 2:
        return 0.0
    scores: list[float] = []
    token_sets = [set(tokenize(sentence)) for sentence in sentences]
    for left, right in zip(token_sets, token_sets[1:], strict=False):
        if not left or not right:
            continue
        scores.append(len(left & right) / len(left | right))
    return sum(scores) / len(scores) if scores else 0.0
