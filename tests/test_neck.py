"""The neck's Stewart inverse kinematics (``dropbear_teleop.teleop.neck``), from the CAD's joint centres."""
from __future__ import annotations

import math

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401  (adds source/)

from dropbear_teleop.teleop.neck import MARGIN_M, STROKE_M, StewartNeck, geometry, rpy_matrix  # noqa: E402


def test_six_legs_of_one_length_sliding_along_themselves():
    g, n = geometry(), StewartNeck()
    assert np.ptp(n.rest_len) < 0.0015 and 0.14 < n.rest_len.mean() < 0.15
    for i in range(6):
        leg = (g["top"][i] - g["base"][i]) / np.linalg.norm(g["top"][i] - g["base"][i])
        assert np.degrees(np.arccos(np.clip(leg @ g["slide"][i], -1, 1))) < 3.0  # leg 1's top centre is approximate


def test_the_lowest_pose_is_all_retracted_and_level_rise_is_even():
    n = StewartNeck()
    np.testing.assert_allclose(n.extensions(np.eye(3), rise=0.0), 0.0, atol=1e-9)
    e = n.extensions(np.eye(3), rise=0.02)
    assert np.ptp(e) < 0.001 and 0.017 < e.mean() < 0.020


def test_turning_the_head_splits_the_legs_in_three_pairs():
    n = StewartNeck()
    level = n.extensions(np.eye(3))
    d = n.extensions(rpy_matrix(0, 0, math.radians(15))) - level
    assert sorted(np.sign(d)) == [-1, -1, -1, 1, 1, 1]
    assert np.ptp(d[d > 0]) < 0.001 and np.ptp(d[d < 0]) < 0.001  # each three by the same amount (8.3 out, 6 in)


def test_screw_targets_use_the_usd_sign():
    n = StewartNeck()
    np.testing.assert_allclose(n.screw_targets(np.eye(3)), -n.extensions(np.eye(3)))
    assert np.all(n.screw_targets(np.eye(3)) < 0)


@pytest.mark.parametrize("rpy", [(0.0, 0.0, 1.2), (0.6, 0.0, 0.0), (0.0, 0.9, 0.0), (0.3, -0.5, 0.8)])
def test_out_of_reach_poses_are_scaled_back_inside_the_stroke(rpy):
    n = StewartNeck()
    ext, kept = n.limit(*rpy)
    assert 0.0 < kept < 1.0
    assert np.all(ext >= MARGIN_M - 1e-6) and np.all(ext <= STROKE_M - MARGIN_M + 1e-6)


def test_reach_at_the_working_height():
    """At 20 mm up the head turns about 47 deg, tilts 27 down / 15 up and rolls 16 (2026-11-27)."""
    n = StewartNeck()
    for rpy, low, high in (((0, 0, 1.0), 44, 50), ((0, 1.0, 0), 24, 30), ((0, -1.0, 0), 12, 18), ((1.0, 0, 0), 14, 19)):
        _, kept = n.limit(*rpy)
        assert low <= math.degrees(kept) <= high, (rpy, math.degrees(kept))
