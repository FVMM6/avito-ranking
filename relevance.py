from collections import Counter
from functools import lru_cache
from math import fsum, log, sqrt

import numpy as np
import pandas as pd

from features import tokens


SIMILARITIES = [
    "trigram_recall", "trigram_jaccard", "weighted_recall",
    "tfidf_cosine", "bm25", "title_support",
]
RELATIVE = ["tfidf_cosine", "bm25", "title_support"]
TEXT_FEATURES = SIMILARITIES + [
    f"{name}_{suffix}" for name in RELATIVE for suffix in ("rank", "gap")
]

TRANSLITERATION = str.maketrans(dict(zip(
    "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
    "a b v g d e e zh z i y k l m n o p r s t u f h ts ch sh sch _ y _ e yu ya".split(),
    strict=True,
)))


@lru_cache(maxsize=50_000)
def trigrams(text):
    normalized = "".join(tokens(text)).translate(TRANSLITERATION).replace("_", "")
    if not normalized:
        return set()
    padded = f"^{normalized}$"
    return {padded[i:i + 3] for i in range(len(normalized))}


def local_similarity(query, titles):
    requested = trigrams(query)
    documents = [trigrams(title) for title in titles]
    counts = Counter(gram for document in documents for gram in document)
    size = len(documents)
    squared_idf = [
        (1 + log((size + 1) / (count + 1))) ** 2 for count in range(size + 1)
    ]
    query_norm = fsum(squared_idf[counts[gram]] for gram in requested)
    query_tokens = set(tokens(query))
    document_tokens = [set(tokens(title)) for title in titles]
    frequency = Counter(word for words in document_tokens for word in words)
    idf = {
        word: log((size + 1) / (frequency[word] + 0.5))
        for word in query_tokens
    }
    average_length = max(1, sum(map(len, document_tokens)) / size)
    for grams, words in zip(documents, document_tokens):
        intersection = requested & grams
        dot = fsum(squared_idf[counts[gram]] for gram in intersection)
        document_norm = fsum(squared_idf[counts[gram]] for gram in grams)
        length = len(words) / average_length
        bm25 = fsum(idf[word] for word in words & query_tokens) * 2.2 / (1.3 + 0.9 * length)
        support = sum(frequency[word] - 1 for word in words)
        yield (
            len(intersection) / max(1, len(requested)),
            len(intersection) / max(1, len(grams | requested)),
            dot / max(1, query_norm),
            dot / sqrt(max(1, query_norm * document_norm)),
            bm25,
            support / max(1, (size - 1) * len(words)),
        )


def relevance_features(frame):
    titles = frame["title"].fillna("").to_numpy()
    grouped_queries = frame.groupby("search_id", sort=False)["query"]
    if grouped_queries.nunique().gt(1).any():
        raise ValueError("Multiple queries in one search")
    queries = grouped_queries.first().fillna("").to_numpy()
    sizes = frame.groupby("search_id", sort=False).size().to_numpy()
    values = np.empty((len(frame), len(SIMILARITIES)), dtype=np.float32)
    start = 0
    for query, size in zip(queries, sizes):
        end = start + size
        values[start:end] = list(local_similarity(query, titles[start:end]))
        start = end
    result = pd.DataFrame(values, columns=SIMILARITIES, index=frame.index)
    for name in RELATIVE:
        grouped = result[name].groupby(frame["search_id"], sort=False)
        result[f"{name}_rank"] = grouped.rank(pct=True)
        result[f"{name}_gap"] = grouped.transform("max") - result[name]
    return result
