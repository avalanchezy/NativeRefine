"""The package must return exactly what the experiment code in paper/code returns."""
from pathlib import Path
import sys

import torch

from nativerefine import refine
from test_refine import H, W, scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper" / "code"))


def test_bit_identical_to_the_paper_implementation():
    import correspondence_probe
    import scale_transfer_refinement

    for seed, views in ((0, 2), (1, 3), (2, 5)):
        depth, c2w, K, matches, _ = scene(views, seed)
        old_matches = correspondence_probe.MatchSet(*(getattr(matches, f) for f in type(matches).__dataclass_fields__))
        expected = scale_transfer_refinement.refine_mechanism(
            depth, c2w, K, torch.zeros(views, 3, H, W), old_matches, "centered_transfer", "cpu").geometry
        result = refine(depth, c2w, K, matches, device="cpu")
        assert expected.status == result.status == "complete"
        assert torch.equal(result.depth, expected.depth_z[0])
        assert torch.equal(result.c2w, expected.c2w[0])
