import math
import unittest

import numpy as np

from engine import SearchIndex, Tfidf, cosine_similarity, tokenize


class TfidfTests(unittest.TestCase):
    def test_tokenization_preserves_negation_and_product_codes(self):
        text = "<p>It isn’t bad &amp; won't scratch my café’s X2.</p> HTTP://hid.example/x"
        self.assertEqual(tokenize(text), ["not", "bad", "not", "scratch", "cafe", "x2"])
        self.assertEqual(tokenize("no nor never without"), ["no", "nor", "never", "without"])

    def test_tf_definitions_smoothing_and_normalization(self):
        texts = ["red red blue", "blue", "green", "the"]
        # Four documents; df(red)=1, df(blue)=2. Absent terms must always have zero TF.
        blue_idf, red_idf = 1 + math.log(5 / 3), 1 + math.log(5 / 2)
        for mode, red_tf, blue_tf in (("raw", 2, 1), ("log", 1 + math.log(2), 1),
                                      ("double", 1, 0.75)):
            with self.subTest(mode=mode):
                vectorizer = Tfidf(mode)
                rows = vectorizer.fit_transform(iter(texts))
                self.assertEqual(vectorizer.vocabulary_, {"blue": 0, "green": 1, "red": 2})
                np.testing.assert_allclose(vectorizer.idf_, [blue_idf, red_idf, red_idf])
                expected = np.array([blue_tf * blue_idf, 0, red_tf * red_idf])
                expected /= np.linalg.norm(expected)
                np.testing.assert_allclose(rows[0], expected)
                np.testing.assert_array_equal(rows[1:], [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
                np.testing.assert_array_equal(rows, vectorizer.transform(texts))

    def test_transform_uses_only_fit_vocabulary_and_idf(self):
        vectorizer = Tfidf("double").fit(["audio mic", "audio"])
        original_idf = vectorizer.idf_.copy()
        expected = vectorizer.transform(["audio audio mic"])
        actual = vectorizer.transform(["audio audio mic novel novel novel"])
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(vectorizer.idf_, original_idf)
        self.assertNotIn("novel", vectorizer.vocabulary_)
        self.assertEqual(vectorizer.transform([]).shape, (0, 2))

    def test_empty_vocabulary_and_zero_vectors(self):
        for mode in ("raw", "log", "double"):
            vectorizer = Tfidf(mode)
            self.assertEqual(vectorizer.fit_transform([]).shape, (0, 0))
            self.assertEqual(vectorizer.fit_transform(["the", "!!"]).shape, (2, 0))
            self.assertEqual(vectorizer.transform(["new"]).shape, (1, 0))
        self.assertAlmostEqual(cosine_similarity([1, 1], [0, 2]), 1 / math.sqrt(2))
        self.assertEqual(cosine_similarity([0, 0], [0, 2]), 0)


class SearchTests(unittest.TestCase):
    def test_full_and_inverted_match_direct_cosine_in_all_modes(self):
        texts = ["bass bass mic", "bass", "mic", "bass", "", "speaker"]
        query = "mic bass bass unknown"
        for mode in ("raw", "log", "double"):
            index = SearchIndex(texts, tf=mode)
            query_vector = index.vectorizer.transform([query])[0]
            expected = [(row, cosine_similarity(doc, query_vector))
                        for row, doc in enumerate(index.matrix)]
            expected = sorted((p for p in expected if p[1] > 0), key=lambda p: (-p[1], p[0]))
            for k in (1, 2, 8):
                actual = index.rank(query, topk=k)
                self.assertEqual(actual, index.rank(query, topk=k, method="inverted"))
                self.assertEqual([r for r, _ in actual], [r for r, _ in expected[:k]])
                np.testing.assert_allclose([s for _, s in actual], [s for _, s in expected[:k]])

    def test_bm25_frequency_saturation_document_length_and_query_frequency(self):
        index = SearchIndex(["bass bass mic", "bass", "mic", "screen screen screen"])
        # N=4, df(bass)=2, average document length=2, k1=1.5, b=0.75.
        idf = math.log(1 + 2.5 / 2.5)
        expected = {0: idf * 5 / (2 + 1.5 * (0.25 + 0.75 * 3 / 2)),
                    1: idf * 2.5 / (1 + 1.5 * (0.25 + 0.75 / 2))}
        actual = index.rank("bass bass", method="bm25")
        self.assertEqual([row for row, _ in actual], [1, 0])
        for row, score in actual:
            self.assertAlmostEqual(score, 2 * expected[row])

    def test_zero_queries_nonmatches_and_ties(self):
        index = SearchIndex(["audio", "the", "audio", "screen"])
        for method in ("tfidf", "inverted", "bm25"):
            self.assertEqual(index.rank("the", method=method), [])
            self.assertEqual(index.rank("mystery", method=method), [])
            self.assertEqual(index.rank("audio", topk=0, method=method), [])
            self.assertEqual(SearchIndex([]).rank("audio", method=method), [])
            matches = index.rank("audio", topk=20, method=method)
            self.assertEqual([row for row, _ in matches], [0, 2])
            self.assertEqual(matches[0][1], matches[1][1])


if __name__ == "__main__":
    unittest.main()
