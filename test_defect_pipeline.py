"""Unit tests for defect vision preprocessing and classification pipeline."""

import unittest

from defect_pipeline import classify_patch_features, normalize_patch, softmax


class TestDefectPipeline(unittest.TestCase):
    def test_normalize_patch_clamps_and_scales(self) -> None:
        result = normalize_patch([0.0, 127.5, 255.0], mean=0.5, std=0.5)
        self.assertAlmostEqual(result[0], -1.0, places=4)
        self.assertAlmostEqual(result[1], 0.0, places=4)
        self.assertAlmostEqual(result[2], 1.0, places=4)

    def test_softmax_sums_to_one(self) -> None:
        probs = softmax([2.0, 1.0, 0.1])
        self.assertAlmostEqual(sum(probs), 1.0, places=6)

    def test_clean_surface_classified_ok(self) -> None:
        res = classify_patch_features(edge_density=0.05, contrast=0.08, dark_spot_ratio=0.01)
        self.assertEqual(res.label, "ok")
        self.assertFalse(res.is_defective)

    def test_severe_crack_classified_defective(self) -> None:
        res = classify_patch_features(edge_density=0.75, contrast=0.35, dark_spot_ratio=0.85)
        self.assertEqual(res.label, "crack")
        self.assertTrue(res.is_defective)


if __name__ == "__main__":
    unittest.main()
