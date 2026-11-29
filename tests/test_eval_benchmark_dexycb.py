"""--eval_benchmark_clips on DexYCB: a clip set stored in the loader's units, metres x6.

The set is written as prepare_clips.py exports DexYCB's samples: lengths in the
loader's stored units at a factor of 1/6, and each clip's view_ids naming its
views in the loader's order. Label depth is capped at --kubric_max_depth in the
stored units, and every figure the eval reports is in metres. The clips are the
fixture world stored at a factor of 1/6, as DexYCB's are, written with
test_eval_benchmark_clips.py's _write_set.
"""

from __future__ import annotations

import copy
import shutil

import numpy as np
import pytest
import torch

import arc.training.scene_provider as scene_provider_module
import train_temporal_tracking as train_cli
from arc.training.visual_dump import read_visual_dump
from scene_fixtures import fixture_datapoint
from test_eval_benchmark_clips import (
    _args,
    _benchmark_lines,
    _bundle,
    _evaluate,
    _open,
    _plant_pointmaps,
    _write_set,
)

_SIXTH = 1 / 6
# The stored-unit gauges: stored length per model length, so a scene stored at
# metres x6 reads them six times larger. Every other float in the metrics is
# metres, a count or a ratio.
_GAUGES = ("alignment_scale", "baseline_scale")
_IDENTITY = {"checkpoint_dir": "released/4rc", "commit": "0123abcd"}


def _dexycb_datapoint(name):
    """The fixture world shaped as DexYCB's Datapoint: four views of float
    video, no camera ids, a factor of 1/6, and a track that starts at frame 2."""

    sample = fixture_datapoint(
        scene_name=name, view_count=4, time_count=4, query_times=(0, 0, 2)
    )
    sample.video = sample.video.float()
    sample.sample_views = None
    sample.track_upscaling_factor = _SIXTH
    return sample


# ------------------------------------------------------------ the scenes ---


def test_dexycb_label_depth_is_capped_in_stored_units(tmp_path, capsys, monkeypatch):
    def planted(name):
        sample = _dexycb_datapoint(name)
        # Stored units are metres x6: 24 is 4 m, kept (strict >); 24.5 is
        # 4.08 m, which a cap read in metres would keep.
        sample.videodepth[0, 0, 0, 10, 10] = 24.0
        sample.videodepth[0, 0, 0, 10, 11] = 24.5
        sample.videodepth[1, 3, 0, 20, 30] = 30.0
        return sample

    clips = _write_set(
        tmp_path / "clips",
        [(name, planted(name)) for name in ("s01", "s02")],
        frames=4,
        view_ids=[0, 1, 2, 3],
    )
    args = _args(tmp_path, clips, val_cameras=[0, 1, 2, 3], depth_input=True)
    held_out = train_cli._held_out_set(args, object(), _open(args))
    # Each plan carries the clip's length, as a training plan does, not the
    # window's span.
    assert [plan.seq_len for plan in held_out.plans] == [4, 4]

    scene = held_out.scene_provider(held_out.plans[0])

    # The clip's own factor, exactly: the scene stays in its stored units.
    assert scene.track_upscaling_factor == _SIXTH
    expected = planted("s01").videodepth.clone()
    expected[0, 0, 0, 10, 11] = 0.0
    expected[1, 3, 0, 20, 30] = 0.0
    assert torch.equal(scene.depth, expected)
    # The encoder's input reads the capped pixel invalid and the kept one at
    # the cap: one number for both depths, as on the held-out path.
    depth_input = scene.views[0]["depth_map"][0]
    assert depth_input[:, 10, 11].tolist() == [0.0, 0.0]
    assert depth_input[:, 10, 10].tolist() == [1.0, 1.0]
    # One line per scene, out of the valid pixels (4 views x 4 frames x 56 x 56).
    assert _benchmark_lines(capsys.readouterr().out) == [
        "benchmark scene=s01 frames=4 label_depth_zeroed=2/50176 (0.0040%) beyond 24"
    ]
    held_out.scene_provider(held_out.plans[0])
    held_out.scene_provider(held_out.plans[1])
    assert _benchmark_lines(capsys.readouterr().out) == [
        "benchmark scene=s02 frames=4 label_depth_zeroed=2/50176 (0.0040%) beyond 24"
    ]
    # Every rank loads every scene at the preflight; only rank 0 says so.
    monkeypatch.setattr(scene_provider_module, "is_main_process", lambda: False)
    other_rank = train_cli._held_out_set(args, object(), _open(args))
    capped = other_rank.scene_provider(other_rank.plans[0])
    assert torch.equal(capped.depth, expected)
    assert _benchmark_lines(capsys.readouterr().out) == []


@pytest.mark.parametrize("cameras", [[4, 5, 6, 7], [1, 0, 3, 2]], ids=["views4567", "views1032"])
def test_a_dexycb_scene_names_the_cameras_it_loaded(tmp_path, cameras):
    """The video axis is stacked in view_ids order, as prepare_clips.py writes
    the loader's views_to_return, so each position's camera is that list's
    entry, not its index."""

    clips = _write_set(
        tmp_path / "clips", [("s01", _dexycb_datapoint("s01"))], frames=4, view_ids=cameras
    )
    args = _args(tmp_path, clips, val_cameras=cameras)
    held_out = train_cli._held_out_set(args, object(), _open(args))

    scene = held_out.scene_provider(held_out.plans[0])

    assert scene.camera_ids == tuple(cameras)
    assert scene.view_ids.tolist() == cameras
    assert scene.query_anchors == ((cameras[0], 0),)
    # Slot 0 holds position 0 of the video -- the first camera returned.
    assert scene.observations[0].camera == 0
    assert scene.observations[0].camera_id == cameras[0]


# ------------------------------------------------------------ the units ---


def _rescaled(sample, scale):
    """The same world with every stored length times ``scale`` and the factor
    divided by it, so every distance in metres is unchanged."""

    out = copy.deepcopy(sample)
    out.videodepth = sample.videodepth * scale
    out.trajectory_3d = sample.trajectory_3d * scale
    out.query_points_3d = torch.cat(
        [sample.query_points_3d[:, :1], sample.query_points_3d[:, 1:] * scale], dim=1
    )
    out.extrs = sample.extrs.clone()
    out.extrs[..., :3, 3] *= scale
    out.track_upscaling_factor = sample.track_upscaling_factor / scale
    return out


def _anchor_pixel(sample, track, *, view=0, time=0):
    """Where ``track`` projects in one view: the pixel the anchor gate reads."""

    world_to_camera = sample.extrs[view, time].double()
    camera_point = (
        world_to_camera[:, :3] @ sample.trajectory_3d[time, track].double()
        + world_to_camera[:, 3]
    )
    u, v, w = (sample.intrs[view, time].double() @ camera_point).tolist()
    return int(np.rint(v / w)), int(np.rint(u / w))


def _gated_world(name):
    """The DexYCB-shaped world, stored at metres x6, with the depth at two of
    camera 0's anchor pixels moved off the surface: track 0 by 0.05 m (inside
    the 10 cm gate only when the factor is applied once) and track 1 by 0.3 m
    (outside it unless the factor is applied twice)."""

    world = _dexycb_datapoint(name)
    for track, metres in ((0, 0.05), (1, 0.3)):
        row, column = _anchor_pixel(world, track)
        world.videodepth[0, 0, 0, row, column] += metres / _SIXTH
    return world


def _assert_same_metres(metres, stored, path="metrics"):
    """Every figure equal between the two worlds, but the stored-unit gauges,
    which read exactly six times larger in the world stored at metres x6."""

    if isinstance(metres, dict):
        assert list(stored) == list(metres), path
        for key, value in metres.items():
            if key in _GAUGES and value is not None:
                assert stored[key] == pytest.approx(6 * value, rel=1e-6), f"{path}.{key}"
            else:
                _assert_same_metres(value, stored[key], f"{path}.{key}")
    elif isinstance(metres, (list, tuple)):
        assert len(stored) == len(metres), path
        for index, (left, right) in enumerate(zip(metres, stored)):
            _assert_same_metres(left, right, f"{path}[{index}]")
    elif isinstance(metres, float):
        assert type(stored) is float, path
        assert stored == pytest.approx(metres, rel=1e-5, abs=1e-6, nan_ok=True), path
    else:
        assert type(stored) is type(metres) and stored == metres, path


_REJECTED_NOTHING = {
    "query_time_mismatch": 0,
    "not_visible_in_anchor": 0,
    "projection": 0,
    "anchor_depth_gate": 0,
    "pixel_dedup": 0,
}


@pytest.mark.parametrize("source", ["predicted", "query_position", "gt_depth"])
def test_a_dexycb_scene_is_scored_in_metres(tmp_path, monkeypatch, source):
    """The pin of the units audit: the world stored at metres x6 with a factor
    of 1/6 is scored exactly as the same world stored in metres at 1. Both
    planted with the same model-unit pointmaps, so the stored world's Sim(3)
    reads a scale of 6 and every figure in metres must agree: a factor
    dropped anywhere reads six times larger, one applied twice six times
    smaller, and at the anchor gate either one moves a planted query across
    10 cm."""

    stored = _gated_world("s01")
    metres = _rescaled(stored, _SIXTH)
    assert metres.track_upscaling_factor == 1.0
    clips = tmp_path / "clips"

    def serve(world):
        # One set path for both worlds: the eval_benchmark record names the
        # set, and _assert_same_metres compares it whole.
        shutil.rmtree(clips, ignore_errors=True)
        _write_set(clips, [("s01", world)], frames=4, view_ids=[0, 1, 2, 3])

    serve(metres)
    args = _args(tmp_path, clips, val_cameras=[0, 1, 2, 3])
    held_out = train_cli._held_out_set(args, object(), _open(args))
    spec = train_cli._eval_anchor_spec(
        _args(tmp_path, clips, val_cameras=[0, 1, 2, 3], eval_query_anchors=["all"])
    )
    assert spec == ["1:0", "2:0", "3:0", "0:1", "1:1", "2:1", "3:1"]
    _plant_pointmaps(monkeypatch, held_out.scene_provider(held_out.plans[0]))

    runs = {}
    for world_name, world in (("metres", metres), ("stored", stored)):
        serve(world)
        for anchors_name, anchors in (("seated", None), ("all", spec)):
            directory = tmp_path / f"{world_name}-{anchors_name}"
            metrics, _ = _evaluate(
                directory,
                held_out,
                anchors,
                eval_query_anchor_source=source,
                visual_scenes=frozenset({"s01"}),
                run_identity=dict(_IDENTITY),
            )
            runs[world_name, anchors_name] = (
                metrics,
                _bundle(directory, "s01"),
                read_visual_dump(directory / "eval" / "step-3" / "visual" / "s01.npz"),
            )

    for anchors_name in ("seated", "all"):
        metrics_m, bundle_m, (visual_m, meta_m) = runs["metres", anchors_name]
        metrics_s, bundle_s, (visual_s, meta_s) = runs["stored", anchors_name]
        # Every figure the eval reports, metres and counts alike.
        _assert_same_metres(metrics_m, metrics_s)
        # Not vacuous: real errors, a fitted baseline, the anchor readout.
        entry_m, entry_s = metrics_m["per_scene"][0], metrics_s["per_scene"][0]
        assert metrics_m["metric_error_m"] > 0.1
        assert entry_m["velocity_consistency"] is not None
        assert entry_m["drift"]["pose"]["camera_center_error_m"]["mean"] > 0.1
        assert entry_m["drift"]["pose"]["baseline_scale"] is not None
        assert entry_m["alignment_scale"] == pytest.approx(1.0, rel=1e-6)
        assert entry_s["alignment_scale"] == pytest.approx(6.0, rel=1e-6)
        assert entry_m["anchor_error_m"]["0:0"]["count"] >= 1

        # The bundles, as the scorer reads them at a factor of 1.
        assert list(bundle_s) == list(bundle_m)
        for key in ("pred", "gt", "query_points"):
            np.testing.assert_allclose(bundle_s[key], bundle_m[key], rtol=1e-5, atol=1e-6)
        for key in ("conf", "occ", "gt_vis_any", "tau", "confidence_alpha", "tau_distance_m"):
            assert np.array_equal(bundle_s[key], bundle_m[key]), key
        # The stored world's rows are its stored values times 1/6.
        np.testing.assert_allclose(
            bundle_s["gt"], stored.trajectory_3d[[0, 2]].numpy() * _SIXTH, rtol=1e-6
        )
        np.testing.assert_allclose(
            bundle_s["query_points"][:, 1:],
            stored.query_points_3d[:, 1:].numpy() * _SIXTH,
            rtol=1e-6,
        )

        # The visual dump, in the same metres.
        assert sorted(visual_s) == sorted(visual_m)
        for key, value in visual_m.items():
            if key == "metadata":
                continue
            if value.dtype.kind == "f":
                np.testing.assert_allclose(visual_s[key], value, rtol=1e-5, atol=1e-6, err_msg=key)
            else:
                assert np.array_equal(visual_s[key], value), key
        assert meta_s.pop("output_dir") != meta_m.pop("output_dir")
        _assert_same_metres(meta_m, meta_s, "metadata")
        np.testing.assert_allclose(
            visual_s["gt_camera_center_m"][:, 0],
            visual_s["slot_camera_id"] * _SIXTH,
            rtol=1e-6,
        )
        np.testing.assert_allclose(visual_s["track_gt"], bundle_s["gt"])

    # The gate, at the seated anchor: track 0 sits 5 cm off the surface and is
    # admitted, track 1 sits 30 cm off and is not, track 2 starts at frame 2.
    for world_name in ("metres", "stored"):
        seated = runs[world_name, "seated"][0]["eval_benchmark"]["per_scene"][0]
        assert seated["admitted_by_start_time"] == {"0": 1}
        assert seated["unanchored_by_start_time"] == {"0": 1, "2": 1}
        assert seated["unanchored_rejected"] == {
            **_REJECTED_NOTHING,
            "query_time_mismatch": 1,
            "anchor_depth_gate": 1,
        }
        # Camera 1 sees track 1 on its surface, and frame 2 seats track 2.
        everything = runs[world_name, "all"][0]["eval_benchmark"]["per_scene"][0]
        assert everything["admitted_by_start_time"] == {"0": 2, "2": 1}
        # The two unscored rows, held still at their query point in metres.
        bundle = runs[world_name, "seated"][1]
        world = metres if world_name == "metres" else stored
        for track in (1, 2):
            start = int(world.query_points_3d[track, 0])
            point = world.trajectory_3d[start, track].numpy() * world.track_upscaling_factor
            np.testing.assert_allclose(bundle["pred"][:, track], np.stack([point, point]), rtol=1e-6)
            assert np.array_equal(bundle["conf"][:, track], [0.0, 0.0])
            assert bundle["occ"][:, track].all()
