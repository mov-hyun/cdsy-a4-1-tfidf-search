"""English review preprocessing and NumPy implementations of TF-IDF and BM25."""

from collections import Counter, defaultdict
from collections.abc import Iterable
import heapq
import html
import re
import unicodedata
from typing import NamedTuple

import numpy as np


# 감정을 뒤집을 수 있는 no, nor, not, never, without은 불용어에서 제외한다.
STOP_WORDS = frozenset(
    """
    a an the and or but if while of at by for with about into from in on to as
    i me my mine we us our ours you your yours he him his she her hers it its
    they them their theirs this that these those who whom which what
    am is are was were be been being do does did doing have has had having
    can could will would shall should may might must there here than then also
    """.split()
)
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_CONTRACTION = re.compile(r"'(?:s|re|ve|ll|d|m)\b")
_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Return lowercase English words and numbers, preserving negation."""
    text = _TAG.sub(" ", html.unescape(text)).lower()
    text = _URL.sub(" ", text)
    text = unicodedata.normalize("NFKD", text).replace("’", "'")
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"\b(?:cannot|can't)\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bshan't\b", "shall not", text)
    text = re.sub(r"\bain't\b", "is not", text)
    text = re.sub(r"n't\b", " not", text)
    text = _CONTRACTION.sub("", text)
    return [word for word in _WORD.findall(text) if word not in STOP_WORDS]


def _documents(texts: Iterable[str]) -> list[Counter]:
    if isinstance(texts, str):
        raise TypeError("Pass an iterable of documents, e.g. [text].")
    return [Counter(tokenize(text)) for text in texts]


class Tfidf:
    """Learn a sorted vocabulary and smooth IDF, then L2-normalize each row."""

    def __init__(self, tf: str = "raw"):
        if tf not in ("raw", "log", "double"):
            raise ValueError("tf must be 'raw', 'log', or 'double'")
        self.tf = tf

    def _fit_documents(self, documents: list[Counter]) -> None:
        # Counter의 키만 순회하므로 한 단어를 10번 쓴 문서도 DF에는 1번 기여한다.
        df = Counter(term for document in documents for term in document)
        self.vocabulary_ = {term: i for i, term in enumerate(sorted(df))}
        frequencies = np.array([df[term] for term in self.vocabulary_], dtype=float)
        self.idf_ = 1.0 + np.log((1.0 + len(documents)) / (1.0 + frequencies))

    def _count_matrix(self, documents: list[Counter]) -> np.ndarray:
        if not hasattr(self, "vocabulary_"):
            raise ValueError("Fit the vectorizer before transforming documents.")
        counts = np.zeros((len(documents), len(self.vocabulary_)), dtype=float)
        for row, document in enumerate(documents):
            for term, count in document.items():
                column = self.vocabulary_.get(term)
                if column is not None:
                    counts[row, column] = count
        return counts

    def _weight(self, counts: np.ndarray, idf: np.ndarray) -> np.ndarray:
        if counts.shape[1] == 0:
            return counts.copy()
        if self.tf == "log":
            present = counts > 0
            tf = np.log(counts, out=np.zeros_like(counts), where=present) + present
        elif self.tf == "double":
            maxima = counts.max(axis=1, keepdims=True)
            # 등장하지 않은 단어에는 기본 가중치 0.5도 부여하지 않는다.
            tf = 0.5 * (counts > 0) + 0.5 * counts / np.maximum(maxima, 1.0)
        else:
            tf = counts
        weights = tf * idf
        norms = np.linalg.norm(weights, axis=1, keepdims=True)
        return np.divide(weights, norms, out=weights, where=norms > 0)

    def fit(self, texts: Iterable[str]) -> "Tfidf":
        self._fit_documents(_documents(texts))
        return self

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        counts = self._count_matrix(_documents(texts))
        return self._weight(counts, self.idf_)

    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        documents = _documents(texts)
        self._fit_documents(documents)
        return self._weight(self._count_matrix(documents), self.idf_)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Return the cosine between two 1-D vectors, assigning zero to a zero norm."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Expected two one-dimensional vectors of the same size.")
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator else 0.0


class _Posting(NamedTuple):
    rows: np.ndarray
    tfidf: np.ndarray
    bm25: np.ndarray


class SearchIndex:
    """Rank reviews by cosine (full scan or postings) or by Okapi BM25."""

    def __init__(self, texts: Iterable[str], tf: str = "raw"):
        documents = _documents(texts)
        self.vectorizer = Tfidf(tf)
        self.vectorizer._fit_documents(documents)
        counts = self.vectorizer._count_matrix(documents)
        self.matrix = self.vectorizer._weight(counts, self.vectorizer.idf_)

        self._postings = []
        lengths = counts.sum(axis=1)
        average_length = lengths.mean() if len(documents) else 0.0
        k1, b = 1.5, 0.75
        for column in range(counts.shape[1]):
            rows = np.flatnonzero(counts[:, column])
            frequency = counts[rows, column]
            df = len(rows)
            idf = np.log1p((len(documents) - df + 0.5) / (df + 0.5))
            # 같은 단어가 같은 횟수로 나오면 평균보다 긴 문서의 BM25 기여도가 작다.
            length_factor = 1 - b + b * lengths[rows] / average_length
            bm25 = idf * frequency * (k1 + 1) / (frequency + k1 * length_factor)
            self._postings.append(_Posting(rows, self.matrix[rows, column], bm25))

    def rank(self, query: str, topk: int = 5, method: str = "tfidf") -> list[tuple[int, float]]:
        """Return positive (row, score) pairs, breaking ties by input row."""
        if method not in ("tfidf", "inverted", "bm25"):
            raise ValueError("method must be 'tfidf', 'inverted', or 'bm25'")
        if topk <= 0:
            return []
        vocabulary = self.vectorizer.vocabulary_
        query_counts = Counter(vocabulary[t] for t in tokenize(query) if t in vocabulary)
        if not query_counts:
            return []
        columns = sorted(query_counts)
        counts = np.array([query_counts[col] for col in columns], dtype=float)
        if method == "bm25":
            weights = counts
        else:
            idf = self.vectorizer.idf_[columns]
            weights = self.vectorizer._weight(counts[None, :], idf)[0]

        if method == "tfidf":
            # 모든 문서를 비교한다. 정규화한 두 벡터는 내적이 곧 코사인 유사도다.
            scores = np.zeros(len(self.matrix))
            for column, weight in zip(columns, weights):
                scores += self.matrix[:, column] * weight
            pairs = ((row, float(scores[row])) for row in np.flatnonzero(scores))
        else:
            # 질의어가 실제 등장한 행에만 같은 순서로 점수를 누적한다.
            matched = defaultdict(float)
            for column, weight in zip(columns, weights):
                posting = self._postings[column]
                values = posting.bm25 if method == "bm25" else posting.tfidf
                for row, contribution in zip(posting.rows, values * weight):
                    matched[int(row)] += float(contribution)
            pairs = matched.items()
        best = heapq.nsmallest(topk, pairs, key=lambda pair: (-pair[1], pair[0]))
        return [(int(row), score) for row, score in best]
