"""No dataset, network access, or training framework required."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluate import masks, measure
from parallaxquilt import FEATURES, Minima, census, match, predict, prepare, scene
from parallaxquilt.__main__ import save_outputs


class Geometry(unittest.TestCase):
    def test_order_statistics_and_quadratic(self):
        m = Minima((1, 2))
        for i, v in enumerate((3.0, 1.0, 2.0, 4.0)):
            m.update(np.array([[v, 7.0 - v]], dtype=np.float32), slice(None), i)
        np.testing.assert_array_equal(m.d, [[1, 3]])
        np.testing.assert_array_equal(m.second, [[2, 4]])
        self.assertAlmostEqual(float(m.refine()[0, 0]), 1 + 1 / 6, places=6)
        self.assertEqual(m.refine()[0, 1], 3)

    def test_census_does_not_depend_on_brightness_offset(self):
        a = np.arange(42).reshape(6, 7)
        np.testing.assert_array_equal(census(a), census(2 * a + 11))

    def test_integer_translation(self):
        rng = np.random.default_rng(101)
        a = rng.integers(0, 256, size=(32, 80), dtype=np.uint8)
        b = np.pad(a[:, 7:], ((0, 0), (0, 7)))
        out = match(a, b, 12)
        core = out.disparity[6:-6, 18:-14]
        self.assertLess(float(abs(core - 7).max()), 0.5)

    def test_flat_fallback(self):
        image = np.zeros((8, 16), dtype=np.uint8)
        out = match(image, image, 5)
        self.assertFalse(out.anchors.any())
        self.assertFalse(out.repaired.any())
        self.assertTrue(np.all(out.source == 0))
        self.assertTrue(np.all(out.disparity == 0))

    def test_no_wrapped_left_edge_in_raw(self):
        left, right, _ = scene(shape=(32, 90))
        out = match(left, right, 31)
        self.assertTrue((out.raw <= np.arange(90)).all())
        np.testing.assert_array_equal(out.raw[:, 0], 0)

    def test_invalid_pixels_are_not_penalized(self):
        gt = np.array([[0.0, 3.0, 1.0, 1.0]])
        opposite = np.array([[1.0, 1.0, 5.0, 5.0]])
        region = masks(gt, opposite)
        self.assertEqual(region["all"].sum(), 3)
        self.assertEqual(region["outside"].sum(), 1)
        self.assertEqual(region["visible"].sum(), 1)
        self.assertEqual(region["inconsistent"].sum(), 1)
        stats = measure(np.array([[99.0, 4.0, 1.0, 3.0]]), gt, region)
        self.assertAlmostEqual(stats["bad1_all"], 1 / 3)

    def test_input_errors(self):
        a = np.zeros((12, 18), dtype=np.uint8)
        for left, right, maximum in ((a, a[:, :6], 3), (a, a, 18), (a, a, 0), (a * 1.0, a, 3)):
            with self.assertRaises(ValueError):
                match(left, right, maximum)


class Selector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.left, cls.right, cls.gt = scene(19, shape=(96, 190))
        cls.out = match(cls.left, cls.right, 32)

    def test_synthetic_accuracy(self):
        error = np.mean(abs(self.out.disparity - self.gt) > 1)
        self.assertLess(error, 0.035)
        self.assertLess(error, np.mean(abs(self.out.raw - self.gt) > 1))

    def test_seeds_are_immutable(self):
        o = self.out
        self.assertTrue(o.anchors.any() and o.repaired.any())
        self.assertFalse((o.anchors & o.repaired).any())
        np.testing.assert_array_equal(o.raw[o.anchors], o.disparity[o.anchors])

    def test_provenance_reconstructs_output(self):
        raw, anchors, _, candidates = prepare(self.left, self.right, 32)
        d, valid, x, _, _ = candidates
        self.assertEqual(x.shape, (int((~anchors).sum()), 5, len(FEATURES)))
        self.assertTrue(np.isfinite(x).all())
        choices = self.out.source[~anchors]
        loc = np.arange(len(d)), choices
        self.assertTrue(valid[loc].all())
        raw[~anchors] = d[loc]
        np.testing.assert_array_equal(raw, self.out.disparity)

    def test_masked_logits(self):
        m = {
            "features": FEATURES,
            "w": np.zeros((len(FEATURES), 4)),
            "b": np.zeros(4),
            "v": np.zeros(4),
        }
        x = np.zeros((1, 5, len(FEATURES)), dtype=np.float32)
        self.assertEqual(predict(x, np.array([[False, False, True, True, True]]), m)[0], 2)
        m["features"] = ["other"]
        with self.assertRaises(ValueError):
            predict(x, np.ones((1, 5), dtype=bool), m)

    def test_lossless_files(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            save_outputs(path, self.out, 32)
            np.testing.assert_array_equal(np.load(path / "source.npy"), self.out.source)
            np.testing.assert_array_equal(np.load(path / "disparity.npy"), self.out.disparity)

    def test_report_uses_scene_macro_mean(self):
        data = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(data["scenes"]), 21)
        self.assertNotIn("cones", data["scenes"])
        for name, row in data["macro"].items():
            errors = [scene[name]["bad1_all"] for scene in data["scenes"].values()]
            self.assertAlmostEqual(row["bad1_all"], np.mean(errors))


if __name__ == "__main__":
    unittest.main()
