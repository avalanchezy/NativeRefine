import numpy as np
import pytest

from nativerefine.metrics import evaluate
from test_refine import scene


def test_perfect_geometry_scores_zero_up_to_one_global_scale():
    depth, _, K, _, c2w = scene()
    scaled = c2w.clone()
    scaled[:, :3, 3] *= 2
    scores = evaluate(2 * depth, scaled, K, depth, c2w, K)
    assert all(value < 1e-6 for value in scores.values())


def test_depth_and_motion_share_one_scale():
    depth, _, K, _, c2w = scene()
    scores = evaluate(2 * depth, c2w, K, depth, c2w, K)              # depth doubled, motion unchanged
    assert scores["SA_T"] < 1e-6
    assert scores["ST"] == pytest.approx(0.5 * np.mean([0.15, 0.30]), rel=1e-5)
    assert scores["P"] > 0.01
