"""Properties of the refiner on a small synthetic scene. Runs on CPU in seconds."""
import pytest
import torch

from nativerefine import Matches, RefineConfig, refine

H, W = 56, 70


def scene(views=3, seed=0):
    """A wavy surface seen by translating cameras, with exact matches from view v to v + 1."""
    K = torch.tensor([[60.0, 0, 34.5], [0, 60.0, 27.5], [0, 0, 1]]).expand(views, 3, 3).clone()
    c2w = torch.eye(4).repeat(views, 1, 1)
    c2w[:, 0, 3] = torch.arange(views) * 0.15
    y, x = torch.meshgrid(torch.arange(H).float(), torch.arange(W).float(), indexing="ij")
    depth = torch.stack([3 + 0.3 * torch.sin((x + 12 * v) / 15) + 0.2 * torch.cos(y / 11) for v in range(views)])
    parts = []
    for a in range(views - 1):
        uv = torch.stack(torch.meshgrid(torch.arange(16, W - 8, 6), torch.arange(4, H, 6), indexing="xy"), -1).reshape(-1, 2)
        z = depth[a, uv[:, 1], uv[:, 0]]
        points = torch.cat((uv.float(), torch.ones(len(uv), 1)), 1) @ torch.linalg.inv(K[a]).T * z[:, None]
        points = points + c2w[a, :3, 3] - c2w[a + 1, :3, 3]
        target = points @ K[a + 1].T
        target = target[:, :2] / target[:, 2:]
        source = torch.full((len(uv),), a)
        parts.append(Matches(source, source + 1, uv.float(), target, torch.ones(len(uv)), torch.zeros(len(uv))))
    generator = torch.Generator().manual_seed(seed)
    native_c2w = c2w.clone()
    native_c2w[1:, :3, 3] += 0.03 * torch.randn(views - 1, 3, generator=generator)
    return depth, native_c2w, K, Matches.concatenate(parts), c2w


def test_refinement_improves_matches_and_keeps_native_statistics():
    depth, c2w, K, matches, _ = scene()
    result = refine(depth, c2w, K, matches)
    assert result.status == "complete"
    assert result.reprojection_after < 0.7 * result.reprojection_before
    log_ratio = (result.depth / depth).log()
    assert abs(float(log_ratio.mean())) < 1e-6                       # geometric mean of the window is preserved
    assert float(log_ratio.abs().max()) < 2 * 0.175 + 1e-3           # bounded correction
    assert torch.equal(result.c2w[0], c2w[0])                        # the first camera defines the gauge
    assert result.coarse_log_depth.shape == (3, H // 14, W // 14)    # the whole depth correction is compact


def test_refit_never_moves_the_cameras():
    depth, c2w, K, matches, _ = scene()
    short = refine(depth, c2w, K, matches, config=RefineConfig(refit_steps=0))
    full = refine(depth, c2w, K, matches)
    assert torch.equal(short.c2w, full.c2w)
    assert not torch.equal(short.depth, full.depth)


def test_ray_variables_are_centered_per_component():
    depth, c2w, K, matches, _ = scene(views=4)
    keep = matches.source_index != 1                                 # leaves the components {0, 1} and {2, 3}
    split = Matches(*(getattr(matches, f)[keep] for f in Matches.__dataclass_fields__))
    result = refine(depth, c2w, K, split)
    first = split.source_index[split.source_index == 0].numel()
    assert abs(float(result.ray_log_depth[:first].mean())) < 1e-6
    assert abs(float(result.ray_log_depth[first:].mean())) < 1e-6
    assert torch.equal(result.c2w[2], c2w[2])                        # each component keeps its first camera


def test_too_few_matches_return_the_native_prediction():
    depth, c2w, K, matches, _ = scene()
    few = Matches(*(getattr(matches, f)[:10] for f in Matches.__dataclass_fields__))
    result = refine(depth, c2w, K, few)
    assert (result.status, result.reason) == ("fallback", "too_few_matches")
    assert torch.equal(result.depth, depth) and torch.equal(result.c2w, c2w)


def test_invalid_depth_is_rejected():
    depth, c2w, K, matches, _ = scene()
    depth[0, 0, 0] = 0
    with pytest.raises(ValueError):
        refine(depth, c2w, K, matches)


def test_matches_round_trip(tmp_path):
    matches = scene()[3]
    matches.save(tmp_path / "matches.npz")
    loaded = Matches.load(tmp_path / "matches.npz")
    assert all(torch.equal(getattr(loaded, f), getattr(matches, f)) for f in Matches.__dataclass_fields__)
