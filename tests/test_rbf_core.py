"""Unit tests for rbf_core. Runs outside Blender:

    python tests/test_rbf_core.py
"""

import os
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rbf_core import RBFField, farthest_point_sampling


def sphere_points(n, radius=1.0, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * radius


def bump_displacement(points, center, sigma=0.35, amount=(0.0, 0.0, 0.3)):
    """Smooth gaussian bump displacement field (ground truth)."""
    d2 = ((points - center) ** 2).sum(axis=1)
    w = np.exp(-d2 / (2.0 * sigma * sigma))
    return w[:, None] * np.asarray(amount)


class TestFPS(unittest.TestCase):
    def test_unique_and_deterministic(self):
        pts = sphere_points(500)
        a = farthest_point_sampling(pts, 50, first=3)
        b = farthest_point_sampling(pts, 50, first=3)
        self.assertEqual(len(a), 50)
        self.assertEqual(len(np.unique(a)), 50)
        np.testing.assert_array_equal(a, b)

    def test_duplicate_points_terminate(self):
        pts = np.zeros((10, 3))
        sel = farthest_point_sampling(pts, 5, first=0)
        self.assertEqual(len(sel), 1)


class TestAffineReproduction(unittest.TestCase):
    def test_exact_affine_extrapolation(self):
        """Affine deformations must be reproduced exactly, even far away."""
        src = sphere_points(300, seed=1)
        ang = 0.3
        rot = np.array([[np.cos(ang), -np.sin(ang), 0],
                        [np.sin(ang), np.cos(ang), 0],
                        [0, 0, 1.1]])
        trans = np.array([0.2, -0.1, 0.5])
        disp = src @ rot.T + trans - src

        field = RBFField.fit(src, disp[None], refine=False)

        far = sphere_points(50, radius=5.0, seed=2)  # way outside samples
        expect = far @ rot.T + trans - far
        got = field(far)[0]
        # Sub-micron at 5x extrapolation on a ~2m cloud. Blender mesh verts
        # are float32 (~1e-7 relative), so this is "exact" for all purposes.
        np.testing.assert_allclose(got, expect, atol=1e-6)


class TestInterpolation(unittest.TestCase):
    def test_bump_field_accuracy(self):
        src = sphere_points(2000, seed=3)
        truth = bump_displacement(src, center=(0, 0, 1))
        field = RBFField.fit(src, truth[None], max_centers=400)

        probe = sphere_points(500, radius=1.02, seed=4)  # slightly offset shell
        expect = bump_displacement(probe, center=(0, 0, 1))
        got = field(probe)[0]
        err = np.linalg.norm(got - expect, axis=1).max()
        self.assertLess(err, 0.01)  # 3% of the 0.3 bump height

    def test_refine_improves_residual(self):
        src = sphere_points(3000, seed=5)
        truth = bump_displacement(src, center=(0, 0, 1), sigma=0.15)  # sharp
        plain = RBFField.fit(src, truth[None], max_centers=300, refine=False)
        refined = RBFField.fit(src, truth[None], max_centers=300, refine=True)
        self.assertLessEqual(refined.residual_max, plain.residual_max * 1.001)

    def test_multi_key_matches_single(self):
        src = sphere_points(1500, seed=6)
        d1 = bump_displacement(src, center=(0, 0, 1))
        d2 = bump_displacement(src, center=(1, 0, 0), amount=(0.2, 0, 0))
        both = RBFField.fit(src, np.stack([d1, d2]), max_centers=400)

        probe = sphere_points(300, seed=7)
        e1 = bump_displacement(probe, center=(0, 0, 1))
        e2 = bump_displacement(probe, center=(1, 0, 0), amount=(0.2, 0, 0))
        got = both(probe)
        self.assertEqual(got.shape, (2, 300, 3))
        self.assertLess(np.linalg.norm(got[0] - e1, axis=1).max(), 0.015)
        self.assertLess(np.linalg.norm(got[1] - e2, axis=1).max(), 0.015)


class TestSmoothing(unittest.TestCase):
    def test_smoothing_rejects_noise(self):
        src = sphere_points(1500, seed=8)
        clean = bump_displacement(src, center=(0, 0, 1))
        rng = np.random.default_rng(9)
        noisy = clean + rng.normal(scale=0.01, size=clean.shape)

        probe = sphere_points(400, seed=10)
        expect = bump_displacement(probe, center=(0, 0, 1))

        errs = {}
        for s in (0.0, 0.5):
            f = RBFField.fit(src, noisy[None], max_centers=600, smoothing=s)
            got = f(probe)[0]
            errs[s] = float(np.linalg.norm(got - expect, axis=1).mean())
        self.assertLess(errs[0.5], errs[0.0])


class TestMirror(unittest.TestCase):
    def test_mirror_symmetrizes_result(self):
        rng = np.random.default_rng(11)
        # Samples only on +X side; symmetric ground truth bump on the X axis.
        src = rng.uniform([-0.05, -1, -1], [1, 1, 1], size=(1200, 3))
        truth = bump_displacement(src, center=(0.0, 0.0, 0.0), sigma=0.5)
        field = RBFField.fit(src, truth[None], max_centers=400, mirror_x=True)

        probe = rng.uniform([0.1, -1, -1], [1, 1, 1], size=(200, 3))
        flip = probe * [-1, 1, 1]
        dp = field(probe)[0]
        dm = field(flip)[0]
        # Z displacement must match across the mirror; X must flip.
        np.testing.assert_allclose(dm[:, 2], dp[:, 2], atol=5e-3)
        np.testing.assert_allclose(dm[:, 0], -dp[:, 0], atol=5e-3)


class TestOffSurface(unittest.TestCase):
    def test_normal_constraints_stabilize_offset(self):
        """A garment floats slightly off the body: the surface deformation
        should carry straight outward instead of decaying/overshooting."""
        src = sphere_points(2000, seed=20)
        normals = src.copy()  # unit sphere: normal == position
        truth = bump_displacement(src, center=(0, 0, 1))

        probe = sphere_points(300, seed=21)
        with_n = RBFField.fit(src, truth[None], max_centers=500,
                              normals=normals)
        without = RBFField.fit(src, truth[None], max_centers=500)

        # Drift between the surface and a 5%-offset shell.
        drift_w = np.linalg.norm(
            with_n(probe * 1.05)[0] - with_n(probe)[0], axis=1).max()
        drift_wo = np.linalg.norm(
            without(probe * 1.05)[0] - without(probe)[0], axis=1).max()
        self.assertLess(drift_w, drift_wo)  # constraints help
        self.assertLess(drift_w, 0.02)      # and are small in absolute terms

        # On-surface accuracy is not sacrificed.
        expect = bump_displacement(probe, center=(0, 0, 1))
        err_on = np.linalg.norm(with_n(probe)[0] - expect, axis=1).max()
        self.assertLess(err_on, 0.015)


class TestKernels(unittest.TestCase):
    def test_all_kernels_run(self):
        src = sphere_points(800, seed=12)
        truth = bump_displacement(src, center=(0, 0, 1))
        probe = sphere_points(200, seed=13)
        expect = bump_displacement(probe, center=(0, 0, 1))
        for kernel in ('BIHARMONIC', 'TRIHARMONIC', 'WENDLAND'):
            f = RBFField.fit(src, truth[None], kernel=kernel, max_centers=400)
            err = np.linalg.norm(f(probe)[0] - expect, axis=1).max()
            self.assertLess(err, 0.03, kernel)

    def test_wendland_no_leak_far_away(self):
        """Local falloff promises zero influence outside the support radius,
        so there must be no polynomial term leaking global deformation."""
        src = sphere_points(800, seed=22)
        truth = np.tile([0.1, 0.0, 0.0], (len(src), 1))  # translation-like
        f = RBFField.fit(src, truth[None], kernel='WENDLAND', max_centers=300)
        far = sphere_points(50, radius=20.0, seed=23)
        np.testing.assert_allclose(f(far)[0], 0.0, atol=1e-12)

    def test_scale_invariance(self):
        """Same data at 100x scene scale must give the same relative result."""
        src = sphere_points(1000, seed=14)
        truth = bump_displacement(src, center=(0, 0, 1))
        probe = sphere_points(200, seed=15)

        f1 = RBFField.fit(src, truth[None], max_centers=300)
        f2 = RBFField.fit(src * 100.0, truth[None] * 100.0, max_centers=300)
        np.testing.assert_allclose(f2(probe * 100.0)[0] / 100.0, f1(probe)[0],
                                   atol=1e-9)


class TestDeterminism(unittest.TestCase):
    def test_repeat_fit_identical(self):
        src = sphere_points(1000, seed=16)
        truth = bump_displacement(src, center=(0, 0, 1))
        probe = sphere_points(100, seed=17)
        a = RBFField.fit(src, truth[None], max_centers=350)(probe)
        b = RBFField.fit(src, truth[None], max_centers=350)(probe)
        np.testing.assert_array_equal(a, b)


class TestPerformance(unittest.TestCase):
    def test_smoke_large(self):
        rng = np.random.default_rng(18)
        src = rng.uniform(-1, 1, size=(30000, 3))
        disps = np.stack([
            bump_displacement(src, center=(0, 0, 1), sigma=0.5),
            bump_displacement(src, center=(1, 0, 0), sigma=0.5, amount=(0.2, 0, 0)),
            bump_displacement(src, center=(0, 1, 0), sigma=0.5, amount=(0, 0.2, 0)),
        ])
        t0 = time.perf_counter()
        field = RBFField.fit(src, disps, max_centers=1500)
        t_fit = time.perf_counter() - t0

        probe = rng.uniform(-1, 1, size=(50000, 3))
        t0 = time.perf_counter()
        out = field(probe)
        t_eval = time.perf_counter() - t0

        print(f"\n[smoke] fit(n=30000, K=3, m={field.num_centers}): {t_fit:.2f}s, "
              f"eval(50000): {t_eval:.2f}s, residual_max={field.residual_max:.5f}")
        self.assertEqual(out.shape, (3, 50000, 3))
        self.assertLess(t_fit, 60.0)
        self.assertLess(t_eval, 30.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
