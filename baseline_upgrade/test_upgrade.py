import unittest

import numpy as np

from baseline_upgrade.compat import original_msa
from baseline_upgrade.detector import Config, anomaly_score, baseline_predict, local_deviation
from baseline_upgrade.objects import evaluate_objects, ground_truth, match_objects


class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.dem = np.full((11, 11), -12.0, dtype=np.float32)
        self.valid = np.ones_like(self.dem, dtype=bool)

    def test_b0_matches_notebook_at_5m_and_90m(self):
        self.dem[4:6, 4:6] += 50
        self.valid[7, 6] = False
        for resolution in ((5, 5), (90, 90)):
            score, pred = baseline_predict(
                self.dem, self.valid, {"threshold": 0.25, "resolution": resolution}
            )
            expected = original_msa()(self.dem, self.valid, resolution)
            np.testing.assert_array_equal(score, expected)
            np.testing.assert_array_equal(pred, np.isfinite(expected) & (expected >= 0.25))

    def test_constant_and_ramp_have_zero_interior_deviation(self):
        np.testing.assert_array_equal(local_deviation(self.dem)[2:-2, 2:-2], 0)
        y, x = np.indices(self.dem.shape)
        np.testing.assert_array_equal(local_deviation(2.0*y + 3.0*x)[2:-2, 2:-2], 0)

    def test_positive_and_negative_anomalies(self):
        for height in (60, -60):
            dem = self.dem.copy()
            dem[5, 5] += height
            for method in ("B1", "B2"):
                score, pred = baseline_predict(
                    dem, self.valid, {"method": method, "threshold": 10, "deviation_m": 15}
                )
                self.assertGreaterEqual(score[5, 5], 1.0)
                self.assertEqual(pred.sum(), 1)

    def test_nan_nodata_and_tiny_windows(self):
        dem = self.dem.copy()
        dem[3, 3] = np.nan
        dem[4, 4] = -9999
        self.valid[4, 4] = False
        for method in ("B1", "B2"):
            score, pred = baseline_predict(dem, self.valid, {"method": method, "threshold": 0.5})
            self.assertTrue(np.isnan(score[3, 3]) and np.isnan(score[4, 4]))
            self.assertFalse(pred.any())
            score, pred = baseline_predict(
                dem[:1, :1], self.valid[:1, :1], {"method": method, "threshold": 0.5}
            )
            self.assertTrue(np.isnan(score[0, 0]))
            self.assertFalse(pred.any())

    def test_adaptive_cutoff_responds_to_same_unit_mad(self):
        features = {key: np.array([[value]], dtype=float) for key, value in {
            "slope": 0.0, "deviation": 30.0, "median": 20.0, "mad": 10.0,
        }.items()}
        valid = np.ones((1, 1), dtype=bool)
        self.assertGreater(anomaly_score(features, valid, Config("B1", 0.5, 15)).item(), 1)
        self.assertLess(anomaly_score(features, valid, Config("B2", 0.5, 15)).item(), 1)

    def test_adaptive_filter_spans_multiple_memory_batches(self):
        dem = np.zeros((640, 640), dtype=np.float32)
        dem[320, 320] = 60
        _, pred = baseline_predict(
            dem, np.ones_like(dem, dtype=bool),
            {"method": "B2", "threshold": 10, "deviation_m": 15},
        )
        self.assertEqual(pred.sum(), 1)
        self.assertEqual(pred[320, 320], 1)


class ObjectTests(unittest.TestCase):
    def test_class_boundaries_diagonals_and_ignore(self):
        label = np.array([[1, 0, 2], [0, 1, 2], [255, 0, 0]])
        truth = ground_truth(label)
        np.testing.assert_array_equal(truth[1], [0, 1, 2])
        areas, matches = evaluate_objects(np.ones_like(label), label != 255, truth)
        np.testing.assert_array_equal(areas[1:], [8])
        self.assertEqual(len(matches[0.25][0]), 1)
        self.assertEqual(len(matches[0.50][0]), 0)

    def test_matching_prefers_cardinality_then_iou(self):
        rows, cols, ious = match_objects(
            2, 2, np.array([0, 0, 1]), np.array([0, 1, 0]), np.array([0.9, 0.2, 0.3]), 0.1
        )
        np.testing.assert_array_equal(rows, [0, 1])
        np.testing.assert_array_equal(cols, [1, 0])
        np.testing.assert_allclose(ious, [0.2, 0.3])
        rows, cols, _ = match_objects(
            2, 2, np.array([0, 0, 1, 1]), np.array([0, 1, 0, 1]),
            np.array([0.9, 0.2, 0.3, 0.8]), 0.1,
        )
        np.testing.assert_array_equal(cols, [0, 1])

    def test_empty_objects(self):
        label = np.zeros((2, 2), dtype=int)
        _, matches = evaluate_objects(label, label == 0, ground_truth(label))
        self.assertTrue(all(not len(value[0]) for value in matches.values()))


if __name__ == "__main__":
    unittest.main()
