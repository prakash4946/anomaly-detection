import unittest

import numpy as np

from src.data import generate_transactions, split_data
from src.evaluate import precision_recall_f1, roc_auc
from src.model import IsolationForest, average_path_length_c


class TestPathLengthConstant(unittest.TestCase):
    def test_c_values(self):
        self.assertEqual(average_path_length_c(1), 0.0)
        # Known value from the paper: c(256) ~= 10.24
        self.assertAlmostEqual(average_path_length_c(256), 10.24, delta=0.1)
        self.assertLess(average_path_length_c(10), average_path_length_c(100))


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        y = np.array([0, 0, 1, 1])
        m = precision_recall_f1(y, y)
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (1.0, 1.0, 1.0))

    def test_auc_perfect_and_random(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])), 0.5)


class TestForest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = generate_transactions(n_normal=3000, n_anomalies=200, seed=5)
        cls.train, cls.val, cls.test = split_data(data)
        cls.forest = IsolationForest(n_trees=100, seed=0).fit(cls.train.X)
        cls.scores = cls.forest.score_samples(cls.test.X)

    def test_scores_in_unit_interval(self):
        self.assertTrue(((self.scores > 0) & (self.scores <= 1)).all())

    def test_anomalies_score_higher_on_average(self):
        self.assertGreater(
            self.scores[self.test.y == 1].mean(), self.scores[self.test.y == 0].mean()
        )

    def test_auc_well_above_chance(self):
        self.assertGreater(roc_auc(self.test.y, self.scores), 0.85)

    def test_extreme_outlier_scores_highest(self):
        outlier = np.array([[9.0, 0.0, -1.0, 1.0, 30.0, 900.0]])
        score = self.forest.score_samples(outlier)[0]
        self.assertGreater(score, np.quantile(self.scores, 0.99))


if __name__ == "__main__":
    unittest.main()
