"""Frozen MapAnything encoder feature cache."""

import argparse
from contextlib import contextmanager, nullcontext
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch

from round2.data.manifest import validate_roles
from round2.models.native_adapter import NativeAdapter, precision_scope


def make_projection(input_dim=1536, output_dim=96, seed=42):
    rng = np.random.default_rng(seed)
    projection = rng.standard_normal((input_dim, output_dim)).astype(np.float32)
    return projection / np.float32(math.sqrt(output_dim))


def encode_features(model, images, map_views, projection):
    if images.ndim != 5:
        raise ValueError("images must be [B,V,3,H,W]")
    if images.shape[2] != 3:
        raise ValueError("images must have 3 RGB channels")
    if images.shape[-2] % 14 or images.shape[-1] % 14:
        raise ValueError("image height and width must be divisible by 14")
    if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("RGB images must be finite and in [0,1]")

    projection_tensor = torch.as_tensor(projection, dtype=torch.float32, device=images.device)
    if projection_tensor.shape != (1536, 96):
        raise ValueError("projection must have shape [1536,96]")

    views = map_views(images, None, None)
    with torch.no_grad(), precision_scope(True):
        with torch.autocast(images.device.type, enabled=False):
            patch_list, register_list = model._encode_n_views(views)

    batch, view_count, _, height, width = images.shape
    expected_patch = (batch, 1536, height // 14, width // 14)
    if len(patch_list) != view_count or any(tuple(value.shape) != expected_patch for value in patch_list):
        raise ValueError("encoder patch output does not match input batch/view shape")
    if register_list is None or len(register_list) != view_count or any(
        tuple(value.shape) != (batch, 1536, 1) for value in register_list
    ):
        raise ValueError("deployed encoder must return exactly one CLS register per view")

    patches = torch.stack(patch_list, dim=1).float()
    cls = torch.stack(register_list, dim=1)[..., 0].float()
    patch_mean = patches.mean(dim=(-2, -1))
    patch_projected = torch.einsum("bvchw,co->bvohw", patches, projection_tensor)
    result = {
        "patch_projected": patch_projected.detach(),
        "cls": cls.detach(),
        "patch_mean": patch_mean.detach(),
    }
    if any(not torch.isfinite(value).all() for value in result.values()):
        raise ValueError("encoder features must be finite")
    return result


def select_rows(rows, fit_per_group=0, dev_limit=0, smoke=False):
    validate_roles(rows)
    if any(row["role"] == "TEST_NEW" for row in rows):
        raise ValueError("TEST_NEW rows are locked and cannot be consumed")
    if fit_per_group < 0 or dev_limit < 0:
        raise ValueError("row limits must be nonnegative")

    grouped = {}
    for row in rows:
        if row["role"] == "FIT":
            grouped.setdefault(str(row["group"]), []).append(row)
    fit_rows = []
    for group in sorted(grouped):
        candidates = sorted(grouped[group], key=lambda row: str(row["id"]))
        if fit_per_group and len(candidates) > fit_per_group:
            indices = np.rint(np.linspace(0, len(candidates) - 1, fit_per_group)).astype(int)
            candidates = [candidates[index] for index in indices]
        fit_rows.extend(candidates)
    if smoke:
        if not fit_rows:
            raise ValueError("smoke requires at least one eligible FIT row")
        return fit_rows[:1]

    dev_rows = sorted(
        (row for row in rows if row["role"] == "DEV"),
        key=lambda row: str(row["id"]),
    )
    if dev_limit:
        dev_rows = dev_rows[:dev_limit]
    return fit_rows + dev_rows


def _read_manifest(path):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("rows") if isinstance(payload, dict) else payload
    if not isinstance(rows, list):
        raise ValueError("manifest must be a row list or an object containing rows")
    return rows


def _load_images(row, root, device):
    path = Path(row["npz"])
    if not path.is_absolute():
        path = root / path
    with np.load(path, allow_pickle=False) as saved:
        source = saved["images"]
        images = torch.from_numpy(source.copy()).float()
        if source.dtype == np.uint8:
            images = images / 255.0
    if images.ndim == 4:
        images = images[None]
    return images.to(device)


def _build_runtime(root, device):
    adapter = NativeAdapter("map", root, device)
    asset_path = root / "assets.json"
    assets = json.loads(asset_path.read_text(encoding="utf-8")) if asset_path.exists() else {}
    native_owner = Path(assets.get("native_owner", str(root)))
    native_source = Path(assets.get("native_source", str(native_owner / "external" / "native_backend")))
    spec = importlib.util.spec_from_file_location(
        "correspondence_refinement_native_backend", native_source / "backends.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return adapter, module.map_views


@contextmanager
def _downstream_blocked(model):
    handles = []

    def blocked(name):
        def fail(*_args, **_kwargs):
            raise RuntimeError(f"smoke encoder path entered downstream module {name}")
        return fail

    for name in ("info_sharing", "dense_head", "pose_head", "scale_head"):
        module = getattr(model, name, None)
        if module is not None:
            handles.append(module.register_forward_pre_hook(blocked(name)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _direct_features(model, images, map_views, projection):
    views = map_views(images, None, None)
    with torch.no_grad(), precision_scope(True):
        with torch.autocast(images.device.type, enabled=False):
            patch_list, register_list = model._encode_n_views(views)
    patches = torch.stack(patch_list, dim=1).float()
    registers = torch.stack(register_list, dim=1).float()
    projection_tensor = torch.as_tensor(projection, dtype=torch.float32, device=images.device)
    return {
        "patch_projected": torch.einsum("bvchw,co->bvohw", patches, projection_tensor),
        "cls": registers[..., 0],
        "patch_mean": patches.mean(dim=(-2, -1)),
    }


def _prepare_output(output):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")
    (output / "features").mkdir(parents=True, exist_ok=True)


def _compact_row(row, feature_path, features):
    compact = {
        key: row[key]
        for key in (
            "id", "role", "group", "dataset", "domain", "scene",
            "official_split", "rgb", "npz", "native_cache",
        )
        if key in row
    }
    compact["feature_cache"] = str(feature_path.resolve())
    compact["feature_shapes"] = {
        name: list(value.shape) for name, value in features.items()
    }
    return compact


def run_cache(rows, root, output, manifest_path, device="cuda", fit_per_group=0,
              dev_limit=0, smoke=False):
    root = Path(root).resolve()
    output = Path(output).resolve()
    manifest_path = Path(manifest_path).resolve()
    selected = select_rows(
        rows, fit_per_group=fit_per_group, dev_limit=dev_limit, smoke=smoke,
    )
    if not selected:
        raise ValueError("no eligible FIT or DEV rows selected")
    _prepare_output(output)

    projection_array = make_projection()
    np.save(output / "projection.npy", projection_array)
    adapter, map_views = _build_runtime(root, device)
    projection = torch.from_numpy(projection_array).to(device)
    cached_rows = []
    smoke_difference = None

    for position, row in enumerate(selected, start=1):
        images = _load_images(row, root, device)
        context = _downstream_blocked(adapter.model) if smoke else nullcontext()
        with context:
            features = encode_features(adapter.model, images, map_views, projection)
            if smoke:
                direct = _direct_features(adapter.model, images, map_views, projection)
                smoke_difference = max(
                    float((features[name] - direct[name]).abs().max().item())
                    for name in features
                )

        relative_feature_path = Path("features") / f"{position - 1:06d}.npz"
        absolute_feature_path = (output / relative_feature_path).resolve()
        np.savez(
            absolute_feature_path,
            patch_projected=features["patch_projected"].cpu().numpy().astype(np.float16),
            cls=features["cls"].cpu().numpy().astype(np.float32),
            patch_mean=features["patch_mean"].cpu().numpy().astype(np.float32),
        )
        cached_rows.append(_compact_row(row, absolute_feature_path, features))
        if position % 25 == 0 or position == len(selected):
            print(f"[semantic-cache {position}/{len(selected)}] {row['role']} {row['id']}", flush=True)

    role_counts = {
        role: sum(row["role"] == role for row in cached_rows)
        for role in sorted({row["role"] for row in cached_rows})
    }
    role_groups = {
        role: sorted({str(row["group"]) for row in cached_rows if row["role"] == role})
        for role in role_counts
    }
    metadata = {
        "schema": "correspondence_refinement.semantic_encoder_cache.v1",
        "extractor": "frozen_map_checkpoint_encoder",
        "artifact_kind": "feature_acquisition",
        "scientific_report": False,
        "checkpoint": adapter.checkpoint,
        "projection": {"seed": 42, "input_dim": 1536, "output_dim": 96},
        "dtypes": {"patch_projected": "float16", "cls": "float32", "patch_mean": "float32"},
        "input_manifest": str(manifest_path),
        "input_root": str(root),
        "selected_ids": [str(row["id"]) for row in cached_rows],
        "counts": role_counts,
        "groups": role_groups,
        "rows": cached_rows,
    }
    (output / "manifest.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    report = {
        key: metadata[key]
        for key in (
            "schema", "extractor", "artifact_kind", "scientific_report",
            "checkpoint", "projection", "dtypes",
            "input_manifest", "input_root", "selected_ids", "counts", "groups",
        )
    }
    report.update({
        "status": "smoke_complete" if smoke else "complete",
        "cases_written": len(cached_rows),
        "feature_shapes": cached_rows[0]["feature_shapes"],
    })
    if smoke:
        report["smoke_parity_max_abs_difference"] = smoke_difference
    (output / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--fit-per-group", type=int, default=0)
    parser.add_argument("--dev-limit", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    manifest_path = Path(args.manifest).resolve()
    rows = _read_manifest(manifest_path)
    run_cache(
        rows, root=args.root, output=args.output, manifest_path=manifest_path,
        device=args.device, fit_per_group=args.fit_per_group,
        dev_limit=args.dev_limit, smoke=args.smoke,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
