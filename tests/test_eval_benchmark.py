"""The held-out benchmark's eval: every query of every scene, in the set's own order.

A benchmark replaces --val_scenes_file's scenes as the held-out set and is
scored on every one of its queries, in dataset order: the rows an anchor
admits, and for every other query its point held still at confidence 0. Run on
--eval_benchmark_clips sets that test_eval_benchmark_clips.py's writers export
from the Kubric stub's samples, as prepare_clips.py exports MVTracker's; the
scenes are the in-memory fixture world.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

import train_temporal_tracking as train_cli
from test_eval_benchmark_clips import (
    _args,
    _bundle,
    _evaluate,
    _kubric_set,
    _open,
    _plant_pointmaps,
)
from test_eval_query_anchors import _without_new_keys
from test_trainer_loop import _FakeArc, _loop_args, _plans


@pytest.fixture
def benchmark():
    """A two-scene stub of the samples MVTracker's Kubric loader returns, which
    _kubric_set exports as a clip set: ``state["names"]`` the scenes it exports
    and ``state["query_times"]`` each scene's query frames."""

    return {
        "names": ["1", "2"],
        "query_times": {"1": (0, 1, 2), "2": (0, 0, 3)},
        # Track 1 of scene 1 is hidden from camera 1 at frame 2, so a fallback
        # row's gt_vis_any reduces with any, not all.
        "invisible": {"1": ((1, 2, 1),)},
        # Scene 1 is stored at a factor of 2, so every row is lifted to metres.
        "factor": {"1": 2.0},
    }


# ------------------------------------------------------------ the opening ---


def test_without_a_benchmark_the_scene_list_is_on_the_training_provider(tmp_path):
    """Without a benchmark the held-out set is the scene list, on the training
    provider; without a scene list either, there is none -- nor at
    --eval_every 0, where nothing would score one, so the list is not read."""

    scenes = tmp_path / "val.json"
    scenes.write_text(json.dumps(["0000"]))
    provider = object()
    plain = _loop_args(
        tmp_path, val_scenes_file=str(scenes), val_data_root="/held", eval_every=500
    )
    listed = train_cli._held_out_set(plain, provider, None)
    assert listed.scene_provider is provider and listed.benchmark is None
    assert listed.plans == train_cli._val_plans(plain)
    assert train_cli._held_out_set(
        _loop_args(tmp_path, val_scenes_file=None, eval_every=500), provider, None
    ) is None
    scenes.write_text("not json")
    assert train_cli._held_out_set(
        _loop_args(tmp_path, val_scenes_file=str(scenes), val_data_root="/held"),
        provider,
        None,
    ) is None


# ------------------------------------------------------------ the scenes ---


def test_the_benchmark_is_anchored_at_the_slots_the_window_seats(tmp_path, benchmark):
    """Under a ceiling the spec is wider than the window; the benchmark's
    scenes are anchored at what the window seats, as the scene list's are."""

    clips = _kubric_set(tmp_path, benchmark)
    args = _args(
        tmp_path,
        clips,
        query_anchors=["0:0", "1:0", "2:0", "3:0"],
        adaptive_query_anchors=True,
    )
    provider = _open(args)
    assert provider.query_anchor_slots == train_cli._val_anchor_slots(args) == ((0, 0), (1, 0))
    held_out = train_cli._held_out_set(args, object(), provider)
    assert held_out.scene_provider(held_out.plans[0]).query_anchors == ((0, 0), (1, 0))


# ------------------------------------------------------------ the bundle ---


def test_every_query_is_written_in_dataset_order(tmp_path, monkeypatch, benchmark):
    """Scene 1 starts its tracks at frames 0, 1 and 2 on a window covering 0
    and 2: the time-0 track is scored, the odd-frame one can only fall back,
    and the frame-2 one falls back without extra anchors and is scored with
    them. Scene 2's frame-3 track starts past the window's last time."""

    clips = _kubric_set(tmp_path, benchmark)
    args = _args(tmp_path, clips)
    held_out = train_cli._held_out_set(args, object(), _open(args))
    scene = held_out.scene_provider(held_out.plans[0])
    _plant_pointmaps(monkeypatch, scene)
    spec = train_cli._eval_anchor_spec(_args(tmp_path, clips, eval_query_anchors=["all"]))
    assert spec == ["1:0", "0:1", "1:1"]

    plain, _ = _evaluate(tmp_path / "plain", train_cli.HeldOut(held_out.plans, held_out.scene_provider, None))
    off, _ = _evaluate(tmp_path / "off", held_out)
    on, on_model = _evaluate(tmp_path / "on", held_out, spec)
    rows = {name: _bundle(tmp_path / name, "1") for name in ("plain", "off", "on")}

    # One row per query, in dataset order.
    for name in ("off", "on"):
        assert rows[name]["query_points"].shape == (3, 4)
        assert rows[name]["pred"].shape == (2, 3, 3)
    # The scored rows are the non-benchmark eval's rows.
    for key, value in rows["plain"].items():
        if key == "query_points":
            assert np.array_equal(rows["off"][key][:1], value), key
            assert np.array_equal(rows["on"][key][:1], value), key
        elif value.ndim >= 2:
            assert np.array_equal(rows["off"][key][:, :1], value), key
            assert np.array_equal(rows["on"][key][:, :1], value), key
        else:
            assert np.array_equal(rows["off"][key], value, equal_nan=True), key

    # The fallback rows: the query point held still, confidence 0, occluded,
    # with the ground truth a scored row would carry.
    # In metres: scene 1 is stored at a factor of 2.
    assert scene.track_upscaling_factor == 2.0
    trajectories = scene.trajectories_world.numpy() * scene.track_upscaling_factor
    visibility = scene.visibility.numpy()
    for name, fallback, index in (("off", (1, 2), (0, 1)), ("on", (1,), (0,))):
        bundle = rows[name]
        for track, covered_index in zip(fallback, index):
            start = int(scene.query_points[track, 0])
            point = trajectories[start, track]
            assert np.array_equal(bundle["query_points"][track], [covered_index, *point])
            assert np.array_equal(bundle["pred"][:, track], np.stack([point, point]))
            assert np.array_equal(bundle["conf"][:, track], [0.0, 0.0])
            assert bundle["occ"][:, track].all()
            assert np.array_equal(bundle["gt"][:, track], trajectories[[0, 2], track])
            assert np.array_equal(
                bundle["gt_vis_any"][:, track], visibility[:, [0, 2], track].any(axis=0)
            )
    # The hidden camera does not hide the point: camera 0 still sees it.
    assert not visibility[:, 2, 1].all() and rows["off"]["gt_vis_any"][1, 1]
    # With the extra anchors the frame-2 track is scored at its own time,
    # through forward B, whose only anchor is 0:1 -- camera 0 at frame 2.
    assert rows["on"]["query_points"][2, 0] == 1.0
    assert rows["on"]["conf"][:, 2].min() > 1.0
    assert not rows["on"]["occ"][:, 2].any()
    assert on_model.forward_slots[2] == [1]

    # Counts by original start frame: the odd frame shows by name.
    assert off["eval_benchmark"]["per_scene"][0] == {
        "scene": "1",
        "query_count": 3,
        "skipped": False,
        "admitted_by_start_time": {"0": 1},
        "unanchored_by_start_time": {"1": 1, "2": 1},
        "unanchored_rejected": {
            "query_time_mismatch": 2,
            "not_visible_in_anchor": 0,
            "projection": 0,
            "anchor_depth_gate": 0,
            "pixel_dedup": 0,
        },
    }
    assert on["eval_benchmark"]["per_scene"][0]["admitted_by_start_time"] == {"0": 1, "2": 1}
    assert on["eval_benchmark"]["per_scene"][0]["unanchored_by_start_time"] == {"1": 1}
    assert on["eval_benchmark"]["per_scene"][0]["unanchored_rejected"]["query_time_mismatch"] == 1
    # Scene 2: its frame-3 track lies past the window and lands on its last index.
    second = _bundle(tmp_path / "off", "2")
    assert second["query_points"][:, 0].tolist() == [0.0, 0.0, 1.0]
    assert off["eval_benchmark"]["per_scene"][1]["unanchored_by_start_time"] == {"3": 1}
    # The record: the set's identity and window, then every scene in order.
    assert off["eval_benchmark"] == {
        **held_out.benchmark,
        "per_scene": off["eval_benchmark"]["per_scene"],
    }
    assert [entry["scene"] for entry in off["eval_benchmark"]["per_scene"]] == ["1", "2"]
    for entry in off["eval_benchmark"]["per_scene"]:
        admitted = sum(entry["admitted_by_start_time"].values())
        unanchored = sum(entry["unanchored_by_start_time"].values())
        assert admitted + unanchored == entry["query_count"]
        assert unanchored == sum(entry["unanchored_rejected"].values())
    # Every figure but the bundle layout is the non-benchmark eval's.
    assert json.dumps(_without_new_keys(off)) == json.dumps(_without_new_keys(plain))
    assert plain["eval_benchmark"] is None


def test_a_scene_no_seated_anchor_reaches_still_writes_every_query(tmp_path, monkeypatch, benchmark):
    benchmark["query_times"]["1"] = (1, 2, 3)
    clips = _kubric_set(tmp_path, benchmark)
    args = _args(tmp_path, clips)
    held_out = train_cli._held_out_set(args, object(), _open(args))
    _plant_pointmaps(monkeypatch, held_out.scene_provider(held_out.plans[1]))

    metrics, model = _evaluate(tmp_path, held_out)

    assert [entry["scene"] for entry in metrics["skipped_scenes"]] == ["1"]
    assert metrics["scenes"] == 1
    bundle = _bundle(tmp_path, "1")
    assert bundle["query_points"][:, 0].tolist() == [0.0, 1.0, 1.0]
    assert np.array_equal(bundle["conf"], np.zeros((2, 3), dtype=np.float32))
    assert bundle["occ"].all()
    assert metrics["eval_benchmark"]["per_scene"][0] == {
        "scene": "1",
        "query_count": 3,
        "skipped": True,
        "admitted_by_start_time": {},
        "unanchored_by_start_time": {"1": 1, "2": 1, "3": 1},
        "unanchored_rejected": metrics["skipped_scenes"][0]["eligibility"]["rejected"],
    }
    # Only the scored scene ran a forward: two, the plain arm and the shuffled.
    assert len(model.forward_slots) == 2


def test_a_scene_whose_alignment_is_degenerate_is_skipped_and_still_writes_every_query(
    tmp_path, monkeypatch, benchmark
):
    """A reconstruction the Sim(3) cannot be fitted to ends neither the eval
    nor the run: the scene is recorded with its reason, its bundle still holds
    every query as the fallback row, and its accounting still sums to the
    query count -- every eligible query rejected at the alignment."""

    import arc.training as training

    clips = _kubric_set(tmp_path, benchmark)
    args = _args(tmp_path, clips)
    held_out = train_cli._held_out_set(args, object(), _open(args))
    _plant_pointmaps(monkeypatch, held_out.scene_provider(held_out.plans[1]))
    fit = training.fit_scene_sim3
    calls = []

    def first_degenerate(raw, scene):
        calls.append(scene)
        if len(calls) == 1:
            raise training.DegenerateAlignmentError(
                "Degenerate Sim(3): source points are collinear"
            )
        return fit(raw, scene)

    monkeypatch.setattr(training, "fit_scene_sim3", first_degenerate)

    metrics, _ = _evaluate(tmp_path, held_out)

    (skipped,) = metrics["skipped_scenes"]
    assert (skipped["scene"], skipped["reason"]) == ("1", "degenerate_alignment")
    assert metrics["scenes"] == 1
    bundle = _bundle(tmp_path, "1")
    assert np.array_equal(bundle["conf"], np.zeros_like(bundle["conf"]))
    assert bundle["occ"].all()
    counts = metrics["eval_benchmark"]["per_scene"][0]
    assert counts["skipped"] is True and counts["admitted_by_start_time"] == {}
    assert sum(counts["unanchored_by_start_time"].values()) == counts["query_count"]
    assert sum(counts["unanchored_rejected"].values()) == counts["query_count"]
    assert counts["unanchored_rejected"]["degenerate_alignment"] == (
        skipped["eligibility"]["eligible_query_count"]
    ) > 0


def test_the_scene_line_counts_every_benchmark_query(tmp_path, monkeypatch, benchmark, capsys):
    clips = _kubric_set(tmp_path, benchmark)
    args = _args(tmp_path, clips)
    held_out = train_cli._held_out_set(args, object(), _open(args))
    _plant_pointmaps(monkeypatch, held_out.scene_provider(held_out.plans[0]))

    _evaluate(tmp_path, held_out)

    lines = [line for line in capsys.readouterr().out.splitlines() if "anchors=" in line]
    assert [line.split(" seconds=")[0] for line in lines] == [
        "eval step=3 scene=1 anchors=1+0/0 rows=1+0/3",
        "eval step=3 scene=2 anchors=1+0/0 rows=2+0/3",
    ]


def test_the_benchmark_is_scored_in_its_clip_sets_listing_order(tmp_path, benchmark):
    benchmark["names"][:] = ["2", "10", "1"]
    benchmark["query_times"]["10"] = (0, 0, 0)

    clips = _kubric_set(tmp_path, benchmark)
    args = _args(tmp_path, clips)
    provider = _open(args)
    # A clip set's own order is its listing's, plain string order: neither the
    # order the clips were written in nor a natural sort.
    assert provider.scene_names == ["1", "10", "2"]
    # The plans re-sort nothing: on a provider listing its scenes unsorted,
    # they keep its order.
    provider.scene_names = ["2", "10", "1"]
    held_out = train_cli._held_out_set(args, object(), provider)

    assert [plan.seq_name for plan in held_out.plans] == ["2", "10", "1"]


def test_counts_are_keyed_in_frame_order():
    assert list(train_cli._count_by_frame([3, 1, 3, 0, 10])) == ["0", "1", "3", "10"]
    assert train_cli._count_by_frame([3, 1, 3, 0, 10]) == {"0": 1, "1": 1, "3": 2, "10": 1}


def test_the_fallback_index_is_the_last_covered_time_at_or_before_the_start():
    from scene_fixtures import fixture_scene

    scene = fixture_scene(
        cameras=(0, 1), times=(0, 2), size=56, time_count=4, query_times=(0, 1, 3)
    )
    columns = train_cli._benchmark_columns(scene, None, torch.zeros(0, dtype=torch.long))
    assert columns["query_points"][:, 0].tolist() == [0.0, 0.0, 1.0]
    covered_start = fixture_scene(
        cameras=(0, 1), times=(0, 1, 2, 3), size=56, time_count=4, query_times=(0, 1, 3)
    )
    columns = train_cli._benchmark_columns(covered_start, None, torch.zeros(0, dtype=torch.long))
    assert columns["query_points"][:, 0].tolist() == [0.0, 1.0, 3.0]


# ------------------------------------------------------------ the loop ---


def test_the_benchmark_moves_no_training_byte(tmp_path, monkeypatch, benchmark):
    """The real step, scored on the scene list or on the benchmark: the
    training artifacts are byte for byte the same either way."""

    clips = _kubric_set(tmp_path, benchmark)
    args = _args(tmp_path, clips)
    opened = train_cli._held_out_set(args, object(), _open(args))
    loads = []

    def recording(plan):
        loads.append(plan.seq_name)
        return opened.scene_provider(plan)

    benchmark_held_out = train_cli.HeldOut(opened.plans, recording, opened.benchmark)
    scene = opened.scene_provider(opened.plans[0])
    _plant_pointmaps(monkeypatch, scene)
    listed = train_cli.HeldOut(
        plans=[benchmark_held_out.plans[0]], scene_provider=lambda _plan: scene, benchmark=None
    )

    def run(directory, held_out, **overrides):
        torch.manual_seed(0)
        model = _FakeArc(scene.num_observations, *scene.views[0]["img"].shape[-2:])
        return train_cli.run_training(
            model=model,
            optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            plans=_plans(4),
            args=_args(directory, clips, num_steps=4, save_every=2, **overrides),
            scene_provider=lambda _plan: scene,
            output_dir=directory,
            held_out=held_out,
        )

    listed_run = run(tmp_path / "listed", listed, eval_benchmark_clips=None)
    benchmark_run = run(tmp_path / "benchmark", benchmark_held_out)

    # The preflight and both evals load through the benchmark's own provider,
    # every scene in order; the steps never touch it.
    assert loads == ["1", "2", "1", "2", "1", "2"]
    for name in ("history.jsonl", "train_state.pt"):
        assert (tmp_path / "benchmark" / name).read_bytes() == (
            tmp_path / "listed" / name
        ).read_bytes()
    assert [entry["step"] for entry in benchmark_run["evaluations"]] == [2, 4]
    assert benchmark_run["evaluations"][0]["eval_benchmark"]["scene_count"] == 2
    assert listed_run["evaluations"][0]["eval_benchmark"] is None
