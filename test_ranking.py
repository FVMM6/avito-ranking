import unittest

import numpy as np
import pandas as pd

from metrics import ndcg
from relevance import TEXT_FEATURES, relevance_features, trigrams


class RankingTest(unittest.TestCase):
    def test_linear_gain_with_ties_and_an_inactive_search(self):
        target = np.array([1, 3, 0, 0])
        scores = np.ones(4)
        actual = ndcg(target, scores, np.array([2, 2]))
        discount = 1 / np.log2(3)
        expected = (1 + 3 * discount) / (3 + discount)
        np.testing.assert_allclose(actual, [expected])

    def test_only_first_ten_positions_count(self):
        target = np.array([0] * 10 + [3])
        scores = np.arange(11, 0, -1)
        np.testing.assert_allclose(ndcg(target, scores, np.array([11])), [0])

    def test_equivalent_spellings(self):
        self.assertEqual(trigrams("Самсунг 23"), trigrams("samsung23"))

    def test_text_features_are_local_and_label_independent(self):
        frame = pd.DataFrame({
            "search_id": ["a", "a", "b"],
            "query": ["велосипед", "велосипед", "самокат"],
            "title": ["Велосипед", "Шлем", "Шлем"],
            "target": [1, 3, 0],
        })
        features = relevance_features(frame)
        isolated = relevance_features(frame.iloc[:2].drop(columns="target"))
        pd.testing.assert_frame_equal(features.iloc[:2], isolated)
        self.assertEqual(list(features), TEXT_FEATURES)
        self.assertGreater(features.loc[0, "bm25"], features.loc[1, "bm25"])

    def test_missing_text(self):
        frame = pd.DataFrame({"search_id": ["a"], "query": [None], "title": [None]})
        self.assertTrue(np.isfinite(relevance_features(frame)).all().all())


if __name__ == "__main__":
    unittest.main()
