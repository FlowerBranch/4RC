"""Pins for the manifest replay's decision layer.

The planner is the whole of landing 2: it turns one MVTracker manifest record
into a concrete window selection, and it is the part that can be settled without
a GPU, without scene data and without knowing yet whether scenes will arrive from
the live dataset or through the dumper.

Three of these tests exist because the schema names a hazard that a reasonable
implementation walks straight into -- repeated ``track_indices``, null-provenance
rows, and the difference between a row that cannot be replayed and one this
trainer merely declines. Those are the ones worth reading.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

import train_temporal_tracking as train_cli
from arc.training.manifest_plan import (
    BOUND_BUDGET,
    BOUND_EMBEDDING_ROWS,
    BOUND_WINDOW,
    SKIP_EXCLUDED_DATA_ROOT,
    SKIP_TOO_FEW_VIEWS,
    SKIP_UNREPLAYABLE,
    SKIP_WINDOW_TOO_SHORT,
    ManifestPlanError,
    plan_identity,
    plan_manifest,
    plan_record,
    require_cameras,
    select_times,
)
from arc.training.sample_manifest import (
    MANIFEST_RECORD_KEYS,
    MANIFEST_VERSION,
    encode_manifest_line,
    read_manifest,
)


def _record(**overrides):
    """A complete, valid record. Every key present, as the schema requires."""

    record = {
        "manifest_version": MANIFEST_VERSION,
        "step": 0,
        "rank": 0,
        "batch_index": 0,
        "batch_size": 1,
        "data_root": "/data/splits/curve/kubric-multiview/train",
        "seq_name": "0731",
        "sample_index": 0,
        "real_len": 100,
        "dataset_seed": 7,
        "sample_seed": 7,
        "views": [0, 1, 2, 3],
        "frame_start": 0,
        "seq_len": 24,
        "track_indices": [3, 1, 4, 1, 5],
        "traj_per_sample": 5,
        "traj_per_sample_configured": 2048,
        "depth_type": "gt",
        "augmented": False,
        "scene_transform": {"scale": 1.0, "rot_x_deg": 0.0, "rot_y_deg": 0.0},
    }
    record.update(overrides)
    return record


def _write_manifest(path: Path, records) -> Path:
    path.write_text("".join(encode_manifest_line(r) + "\n" for r in records))
    return path


# ------------------------------------------------------------------- replay ---


def test_replay_is_faithful_over_a_hand_written_manifest(tmp_path):
    """Work-order test 1: five records in, five steps out, in that order.

    The manifest is the authority on what a step consumed -- ``sample_index``
    plus the dataset config provably does not reproduce a draw, because the
    cropping augmentation feeds off the global numpy stream. So a replay that
    reordered, dropped or re-derived anything here would be training on a
    different stream while every curve still looked comparable.
    """

    records = [
        _record(step=0, seq_name="0731", views=[0, 1, 2, 3], frame_start=0, seq_len=24),
        _record(step=1, seq_name="0004", views=[2, 3], frame_start=0, seq_len=24),
        _record(step=2, seq_name="0731", views=[0, 1], frame_start=4, seq_len=20),
        _record(step=3, seq_name="1200", views=[1, 2, 3], frame_start=0, seq_len=12),
        _record(step=4, seq_name="0004", views=[0, 3], frame_start=2, seq_len=22),
    ]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)

    tally = plan_manifest(read_manifest(manifest), budget=40, stride=2)

    assert [plan.step for plan in tally.planned] == [0, 1, 2, 3, 4]
    assert [plan.seq_name for plan in tally.planned] == [
        "0731",
        "0004",
        "0731",
        "1200",
        "0004",
    ]
    assert [plan.cameras for plan in tally.planned] == [
        (0, 1, 2, 3),
        (2, 3),
        (0, 1),
        (1, 2, 3),
        (0, 3),
    ]
    assert [(plan.frame_start, plan.seq_len) for plan in tally.planned] == [
        (0, 24),
        (0, 24),
        (4, 20),
        (0, 12),
        (2, 22),
    ]
    assert not tally.skipped


def test_camera_order_is_preserved_rather_than_sorted(tmp_path):
    """``views`` is the order along the view axis, not a set.

    Sorting them would silently transpose the model's view axis relative to the
    arrays the manifest describes.
    """

    plan = plan_record(_record(views=[3, 1, 0, 2]), budget=40, stride=2)

    assert plan.cameras == (3, 1, 0, 2)


# ------------------------------------------------------------------ cameras ---


def test_a_camera_the_scene_does_not_have_fails_loudly_naming_both():
    """Work-order test 2, checked against ids rather than a loader exception.

    ``build_scene`` raises ``ValueError`` for non-increasing times, a bad anchor
    and a bad upscaling factor too, so a wrapper that caught it and reported
    "views the scene cannot serve" would mislabel three unrelated faults
    as a camera problem.
    """

    with pytest.raises(ManifestPlanError, match=r"0731.*camera\(s\) \[7\].*\[0, 1, 2, 3\]"):
        require_cameras("0731", [0, 1, 2, 3], [0, 7])


def test_the_camera_check_runs_through_plan_record_when_scene_facts_are_supplied():
    """The check has to be reachable from the planner, not only callable."""

    available = {"0731": [0, 1, 2, 3]}

    plan = plan_record(_record(views=[0, 2]), available_cameras=available, budget=40)
    assert plan.cameras == (0, 2)

    with pytest.raises(ManifestPlanError, match="camera"):
        plan_record(_record(views=[0, 9]), available_cameras=available, budget=40)

    # A callable is accepted too, which is how landing 3 will hand it a scene source.
    plan = plan_record(
        _record(views=[0, 2]),
        available_cameras=lambda name: available[name],
        budget=40,
    )
    assert plan.cameras == (0, 2)


def test_a_single_view_record_is_skipped_rather_than_clamped():
    """One camera has no synchronized pair, so there is nothing to learn from.

    Clamping T instead would produce a step that trains happily and cannot
    measure the only thing the run exists to measure.
    """

    outcome = plan_record(_record(views=[1]), budget=40, stride=2)

    assert outcome.cause == SKIP_TOO_FEW_VIEWS
    assert "synchronized cross-view pair" in outcome.detail


def test_a_row_wider_than_the_budget_refuses_the_replay_by_name():
    """Six views under a budget of five seat no time at all. That is the budget
    flag's fault, not damage in the row, so the replay is refused naming the
    row and the flag -- not skipped, which would train without the manifest's
    widest steps, and not select_times' bare ValueError, which main() did not
    catch and which ended --plan_only in a traceback. A row exactly as wide as
    the budget seats one time."""

    with pytest.raises(
        ManifestPlanError,
        match=r"step 9 \(scene '0731'\) carries 6 views, more than "
        r"--observation_budget 5",
    ):
        plan_record(_record(step=9, views=[0, 1, 2, 3, 4, 5]), budget=5, stride=2)

    plan = plan_record(_record(views=[0, 1, 2, 3, 4]), budget=5, stride=2)
    assert plan.times == (0,)

    # Checked last, just before select_times, so every row an earlier check
    # skips or refuses keeps that outcome: a wide row whose window holds no
    # frame is still skipped, and one naming a camera the scene lacks still
    # gets the camera refusal.
    empty = plan_record(_record(views=[0, 1, 2, 3, 4, 5], seq_len=0), budget=5, stride=2)
    assert empty.cause == SKIP_WINDOW_TOO_SHORT
    with pytest.raises(ManifestPlanError, match=r"does not have camera\(s\) \[9\]"):
        plan_record(
            _record(views=[0, 1, 2, 3, 4, 9]),
            available_cameras={"0731": [0, 1, 2, 3, 4, 5]},
            budget=5,
            stride=2,
        )


# -------------------------------------------------------------------- times ---


def test_time_selection_stays_in_window_and_is_strictly_increasing():
    """Work-order test 3, over every window the committed settings can meet."""

    for seq_len in range(1, 40):
        for view_count in (2, 3, 4):
            times, bound = select_times(
                frame_start=5,
                seq_len=seq_len,
                view_count=view_count,
                budget=40,
                stride=2,
                max_time_indices=32,
            )

            assert times, "selection must never be empty"
            assert list(times) == sorted(set(times)), "strictly increasing, no repeats"
            assert times[0] == 5
            assert times[-1] < 5 + seq_len, "must stay inside the manifest's window"
            assert bound in {BOUND_BUDGET, BOUND_EMBEDDING_ROWS, BOUND_WINDOW}


def test_the_committed_window_is_four_cameras_by_twelve_times_at_stride_two():
    """The first run's window, pinned so a default drift is visible here.

    48 observations, measured at 132.2 GiB on an H200 — 94% of the card, which is
    why the number is pinned rather than left to a default someone can nudge.
    """

    times, bound = select_times(
        frame_start=0,
        seq_len=24,
        view_count=4,
        budget=train_cli.DEFAULT_OBSERVATION_BUDGET,
        stride=train_cli.DEFAULT_STRIDE,
        max_time_indices=32,
    )

    assert train_cli.DEFAULT_OBSERVATION_BUDGET == 48
    assert times == (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22)
    assert bound == BOUND_BUDGET
    assert len(times) * 4 == 48
    # T=12 is inside the embedding table, which is the other ceiling on a window.
    assert len(times) <= 32


def test_the_forty_observation_fallback_keeps_the_embedding_contract():
    """`--observation_budget 40` is the documented way down from 94% occupancy.

    It must change only how many times a window carries, never what a row means:
    the stride is unchanged, so row k is still k*stride frames after the anchor
    and a patch stays loadable across the change.
    """

    fallback, _ = select_times(
        frame_start=0, seq_len=24, view_count=4, budget=40, stride=2, max_time_indices=32
    )
    committed, _ = select_times(
        frame_start=0, seq_len=24, view_count=4, budget=48, stride=2, max_time_indices=32
    )

    assert fallback == committed[: len(fallback)]
    assert len(fallback) * 4 == 40


def test_which_bound_decided_the_time_count_is_reported():
    """Three bounds with different fixes: a flag, a model constant, the manifest.

    Reporting only ``T`` would leave an operator unable to tell "raise the
    budget" from "this clip is short" from "the embedding table is full".
    """

    _, budget_bound = select_times(
        frame_start=0, seq_len=100, view_count=4, budget=40, stride=1, max_time_indices=32
    )
    assert budget_bound == BOUND_BUDGET

    _, rows_bound = select_times(
        frame_start=0, seq_len=100, view_count=1, budget=1000, stride=1, max_time_indices=32
    )
    assert rows_bound == BOUND_EMBEDDING_ROWS

    _, window_bound = select_times(
        frame_start=0, seq_len=6, view_count=2, budget=1000, stride=1, max_time_indices=32
    )
    assert window_bound == BOUND_WINDOW


def test_a_stride_that_overruns_the_window_still_stays_inside_it():
    """The window bound is computed from the stride, not from the frame count."""

    times, bound = select_times(
        frame_start=10, seq_len=5, view_count=2, budget=40, stride=3, max_time_indices=32
    )

    assert times == (10, 13)
    assert bound == BOUND_WINDOW


# ------------------------------------------------------------------- tracks ---


def test_repeated_track_indices_survive_positionally():
    """The hazard the schema calls out by name, and the reason not to use a set.

    The loader draws independently from a "dynamic" and a "very dynamic" pool,
    the second a subset of the first, so an id can legitimately appear twice --
    as a second, independent column with its own query timestep. A ``set`` or a
    dict keyed by id drops that column, and nothing downstream can tell: the
    tensors are simply narrower than the manifest says.
    """

    record = _record(track_indices=[3, 1, 4, 1, 5, 3, 3], traj_per_sample=7)

    plan = plan_record(record, budget=40, stride=2)

    assert plan.track_indices == (3, 1, 4, 1, 5, 3, 3)
    assert len(plan.track_indices) == record["traj_per_sample"]
    assert len(plan.track_indices) != len(set(plan.track_indices))
    # Reported as a number so a set-based regression is visible in the artifacts.
    assert plan.duplicate_track_count == 3


# -------------------------------------------------------------- row policy ---


def test_a_null_data_root_row_is_unreplayable_and_counts_toward_the_threshold():
    """No provenance stamp means the loader observations are null with it."""

    outcome = plan_record(
        _record(
            data_root=None,
            sample_index=None,
            views=None,
            frame_start=None,
            track_indices=None,
        ),
        budget=40,
    )

    assert outcome.cause == SKIP_UNREPLAYABLE
    assert outcome.counts_toward_threshold


def test_an_excluded_data_root_is_a_deliberate_choice_not_damage():
    """Static-pretraining rows are replayable rows this trainer declines.

    They are hundreds of rows at the head of a run and are marked by nothing but
    their ``data_root``. Counting them with genuine corruption would trip any
    threshold small enough to catch corruption at all -- so they are excluded
    from both sides of the ratio, which also stops a large exclusion from diluting
    a real failure into passing.
    """

    static = "/data/static-pretrain"
    records = [_record(step=i, data_root=static, dataset_seed=None) for i in range(300)]
    records += [_record(step=300 + i) for i in range(10)]
    records += [_record(step=400, data_root=None)]

    tally = plan_manifest(records, budget=40, excluded_data_roots=[static])

    assert tally.skip_counts[SKIP_EXCLUDED_DATA_ROOT] == 300
    assert tally.skip_counts[SKIP_UNREPLAYABLE] == 1
    assert len(tally.planned) == 10
    # 1 unreplayable against 11 considered, not against 311.
    assert tally.considered == 11
    assert tally.threshold_skip_fraction == pytest.approx(1 / 11)


# ------------------------------------------------------------ vendored copy ---


def test_the_vendored_manifest_module_is_byte_identical_to_its_recorded_hash():
    """"We vendored it" is a comment; this makes it a check.

    The upstream module is the single definition of the format and is stdlib-only
    so it can be copied rather than reimplemented. A local edit is how a reader
    and a writer drift apart with no test noticing, so the header records the
    hash of the body and this recomputes it.
    """

    source = Path(train_cli.__file__).parent / "arc" / "training" / "sample_manifest.py"
    text = source.read_text()
    header, _, body = text.partition('"""Per-step sample manifest')
    body = '"""Per-step sample manifest' + body

    recorded = re.findall(r"^#\s*sha256\s*:\s*([0-9a-f]{64})\s*$", header, re.MULTILINE)
    assert recorded, "the vendoring header must record the upstream hash"
    assert hashlib.sha256(body.encode()).hexdigest() == recorded[0]


def test_the_vendored_module_round_trips_every_schema_key(tmp_path):
    """A record must survive encode/read with its key set intact."""

    record = _record()
    assert set(record) == set(MANIFEST_RECORD_KEYS)

    manifest = _write_manifest(tmp_path / "m.jsonl", [record])
    (read_back,) = read_manifest(manifest)

    assert read_back == record


def test_a_malformed_manifest_line_is_rejected_by_line_number(tmp_path):
    """The writer flushes per record, so a truncation lands between lines.

    A malformed line is therefore real corruption rather than a killed job, and
    papering over it would replay a manifest that is not the one written.
    """

    path = tmp_path / "m.jsonl"
    path.write_text(encode_manifest_line(_record()) + "\n" + "{not json\n")

    with pytest.raises(ValueError, match=r":2: malformed manifest line"):
        read_manifest(path)


# ----------------------------------------------------------------------- cli ---


def test_plan_only_reports_a_manifest_without_cuda_or_a_checkpoint(tmp_path, monkeypatch, capsys):
    """The mode's whole point: a submit-time answer, before a GPU is allocated."""

    records = [_record(step=i, seq_name=f"{i:04d}") for i in range(3)]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    out = tmp_path / "plan.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--manifest",
            str(manifest),
            "--plan_only",
            "--json_out",
            str(out),
        ],
    )

    train_cli.main()

    printed = capsys.readouterr().out
    assert "PASS planned 3 steps" in printed
    summary = json.loads(out.read_text())
    assert summary["planned_steps"] == 3
    assert summary["distinct_scenes"] == 3
    assert summary["observations_per_step"] == {"48": 3}
    assert summary["time_bound"] == {BOUND_BUDGET: 3}
    assert summary["duplicate_track_ids"]["total"] == 3
    assert summary["records_with_scene_transform"] == 3


def test_training_without_a_checkpoint_or_output_dir_is_refused(tmp_path, monkeypatch):
    """The trainer trains now, so what must not happen is a silent plan-and-exit.

    Landing 4 bound `scene_provider`, so the old "not implemented" refusal is
    gone; the remaining way to get nothing while looking healthy is to accept the
    training flags with nowhere to load weights from or write results to. That
    fails at argument validation, before a GPU is touched.
    """

    manifest = _write_manifest(tmp_path / "manifest.jsonl", [_record()])
    monkeypatch.setattr(
        sys, "argv", ["train_temporal_tracking.py", "--manifest", str(manifest)]
    )

    with pytest.raises(SystemExit) as excinfo:
        train_cli.main()

    # argparse's own error path, so the message names the missing flags.
    assert excinfo.value.code == 2


def test_an_all_unreplayable_manifest_exits_non_zero(tmp_path, monkeypatch):
    """Work-order test 6's shape: a manifest this trainer cannot use must fail.

    Training on the handful of rows that happened to parse, while reporting a
    healthy run, is the failure mode the threshold exists to prevent.
    """

    records = [_record(step=i, data_root=None) for i in range(5)]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_temporal_tracking.py", "--manifest", str(manifest), "--plan_only"],
    )

    with pytest.raises(SystemExit) as excinfo:
        train_cli.main()

    assert excinfo.value.code == 1


@pytest.mark.parametrize("route", ["--manifest", "--sampler_from_manifest"])
def test_a_row_wider_than_the_budget_ends_at_the_command_line(
    tmp_path, monkeypatch, capsys, route
):
    """Both routes that plan a manifest's rows at the operator's budget end
    with the parser's exit code and the row named -- not a traceback."""

    records = [_record(step=0, views=[0, 1]), _record(step=1, views=[0, 1, 2, 3])]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    argv = ["train_temporal_tracking.py", route, str(manifest)]
    if route == "--manifest":
        argv.append("--plan_only")
    monkeypatch.setattr(sys, "argv", [*argv, "--observation_budget", "3"])

    with pytest.raises(SystemExit) as excinfo:
        train_cli.main()

    assert excinfo.value.code == 2
    assert "step 1 (scene '0731') carries 4 views" in capsys.readouterr().err


def _damaged(case):
    """A two-record manifest whose second record is damaged as ``case`` says."""

    good = encode_manifest_line(_record(step=0, views=[0, 1])).encode()
    if case == "malformed":
        second = b'{"step": 1, "views": [0'
    elif case == "not_an_object":
        second = b"[1, 2]"
    elif case == "no_views":
        record = _record(step=1)
        del record["views"]
        second = encode_manifest_line(record).encode()
    elif case == "null_frame_start":
        second = encode_manifest_line(_record(step=1, frame_start=None)).encode()
    elif case == "infinite_frame_start":
        # json writes and reads Infinity; int() of it raises OverflowError.
        second = encode_manifest_line(_record(step=1, frame_start=float("inf"))).encode()
    elif case == "garbage_transform":
        second = encode_manifest_line(_record(step=1, scene_transform="garbage")).encode()
    elif case == "no_step":
        record = _record(step=1)
        del record["step"]
        second = encode_manifest_line(record).encode()
    else:
        second = encode_manifest_line(_record(step=1)).encode() + b"\xff"
    return good + b"\n" + second + b"\n"


@pytest.mark.parametrize("route", ["--manifest", "--sampler_from_manifest"])
@pytest.mark.parametrize(
    "case, said",
    [
        ("malformed", ":2: malformed manifest line"),
        ("not_an_object", "record(s) [2] (counting non-blank lines from 1) are not JSON objects"),
        ("no_views", "step 1 (scene '0731'): manifest field 'views' is missing"),
        ("null_frame_start", "manifest field 'frame_start' is not an integer, got None"),
        ("infinite_frame_start", "manifest field 'frame_start' is not an integer, got inf"),
        ("no_step", "step None (scene '0731'): manifest field 'step' is missing"),
        ("garbage_transform", "manifest field 'scene_transform' is not null or a"),
        ("not_utf8", "is not UTF-8 text"),
    ],
)
def test_a_damaged_manifest_ends_at_the_command_line(
    tmp_path, monkeypatch, capsys, route, case, said
):
    """Every way a manifest can be damaged ends with the parser's exit code
    and a message naming the line or the row and field -- not a traceback,
    on both routes into the planner."""

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_bytes(_damaged(case))
    argv = ["train_temporal_tracking.py", route, str(manifest)]
    if route == "--manifest":
        argv.append("--plan_only")
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as excinfo:
        train_cli.main()

    assert excinfo.value.code == 2
    error = capsys.readouterr().err
    assert route in error and said in error


@pytest.mark.parametrize(
    "field, value, said",
    [
        ("step", None, "'step' is not an integer, got None"),
        ("step", "3", "'step' is not an integer, got '3'"),
        ("frame_start", float("inf"), "'frame_start' is not an integer, got inf"),
        ("seq_len", float("-inf"), "'seq_len' is not an integer, got -inf"),
        ("frame_start", float("nan"), "'frame_start' is not an integer, got nan"),
        ("frame_start", 2.5, "'frame_start' is not an integer, got 2.5"),
        ("frame_start", True, "'frame_start' is not an integer, got True"),
        ("seq_len", "24", "'seq_len' is not an integer, got '24'"),
        ("views", "0123", "'views' is not a list of camera ids, got '0123'"),
        # Empty, a string or a dict has no items to fail on: only the list
        # check stands between it and an empty list of cameras or tracks.
        ("views", "", "'views' is not a list of camera ids, got ''"),
        ("track_indices", {}, "'track_indices' is not a list of track ids, got {}"),
        ("views", [0, 1, float("inf")], "'views' is not a list of camera ids, got [0, 1, inf]"),
        ("views", [0, 1, True], "'views' is not a list of camera ids, got [0, 1, True]"),
        ("track_indices", [3, 1.5], "'track_indices' is not a list of track ids, got [3, 1.5]"),
        ("real_len", float("inf"), "'real_len' is not an integer or null, got inf"),
        ("seq_name", None, "'seq_name' is not a non-empty string, got None"),
        ("seq_name", "", "'seq_name' is not a non-empty string, got ''"),
        ("seq_name", 731, "'seq_name' is not a non-empty string, got 731"),
        ("data_root", 7, "'data_root' is not a non-empty string or null, got 7"),
    ],
)
def test_a_value_int_would_bend_is_refused_naming_its_field(field, value, said):
    """int() takes too much: it raises OverflowError, naming nothing, on an
    infinity json reads back, and turns a bool, a numeric string or a fraction
    into some integer without a word -- True as camera 1, "0123" as cameras
    0 to 3, 2.5 as frame 2. Each is refused naming the row and the field."""

    with pytest.raises(ManifestPlanError, match=re.escape(said)) as refused:
        plan_record(_record(**{field: value}), budget=48, stride=2)
    assert str(refused.value).startswith(f"step {_record(**{field: value})['step']!r} (scene ")


@pytest.mark.parametrize(
    "transform",
    [
        "garbage",
        [1.0, 0.0, 0.0],
        {"scale": "x"},
        {"scale": True},
        {"scale": 0.0},
        {"scale": -1.2},
        {"scale": float("nan")},
        {"rot_x_deg": float("inf")},
        {"scale": 1.0, "rot_z_deg": 3.0},
        {"scale": 1e-320},
        {"scale": 1e39},
        {"scale": 10**400},
        {"rot_x_deg": -(10**309)},
    ],
    ids=["string", "list", "scale_text", "scale_bool", "scale_zero", "scale_negative",
         "scale_nan", "rotation_inf", "unread_key", "scale_tiny", "scale_huge",
         "scale_past_float", "rotation_past_float"],
)
def test_a_malformed_scene_transform_is_refused_when_its_row_is_planned(transform):
    """The provider applies the transform when the step loads its scene, where
    a malformed one would end the run -- at the same step on every resume: a
    scale whose reciprocal, or whose product with depth, overflows the
    provider's float32 geometry included, and an integer too large for a float.
    It is refused when the row is planned, by --plan_only included."""

    with pytest.raises(
        ManifestPlanError,
        match=r"step 0 \(scene '0731'\): manifest field 'scene_transform' is not null or a",
    ):
        plan_record(_record(scene_transform=transform), budget=48, stride=2)


def test_a_recorded_or_absent_scene_transform_plans_as_it_was():
    """What MVTracker writes -- null, or its three keys as numbers -- plans
    unchanged, the very object carried; an absent key reads as null, as it
    always did."""

    for transform in (
        None,
        {},
        {"scale": 1.2},
        {"scale": 1, "rot_x_deg": -3, "rot_y_deg": 2.5},
    ):
        plan = plan_record(_record(scene_transform=transform), budget=48, stride=2)
        assert plan.scene_transform is transform
    row = _record()
    del row["scene_transform"]
    assert plan_record(row, budget=48, stride=2).scene_transform is None


def test_every_line_must_be_a_record_whatever_the_record_cap(tmp_path, monkeypatch, capsys):
    """read_manifest parses every line, so a line past --max_records that is
    not JSON was always refused; one that is JSON but not a record object is
    the same damage, and is refused the same way."""

    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text(encode_manifest_line(_record(step=0)) + "\n[1]\n")
    monkeypatch.setattr(
        sys,
        "argv",
        ["train_temporal_tracking.py", "--manifest", str(manifest), "--max_records", "1", "--plan_only"],
    )

    with pytest.raises(SystemExit) as excinfo:
        train_cli.main()

    assert excinfo.value.code == 2
    assert "record(s) [2] (counting non-blank lines from 1) are not JSON objects" in (
        capsys.readouterr().err
    )


def test_a_manifest_version_of_any_json_type_warns_and_plans(tmp_path, monkeypatch, capsys):
    """The version check is a warning: a version that is a list or an object,
    which no set can hold, warns like any other instead of ending the plan."""

    manifest = _write_manifest(
        tmp_path / "manifest.jsonl",
        [_record(step=0), _record(step=1, manifest_version=[1]), _record(step=2, manifest_version={"v": 1})],
    )
    monkeypatch.setattr(sys, "argv", ["train_temporal_tracking.py", "--manifest", str(manifest), "--plan_only"])

    train_cli.main()

    assert """WARNING manifest_version ['1', '[1]', '{"v": 1}'] against the vendored schema's 1""" in (
        capsys.readouterr().err
    )


def test_an_unreadable_paired_config_warns_and_a_linked_manifest_finds_its_own(
    tmp_path, monkeypatch, capsys
):
    """A .hydra/config.yaml that is not YAML warns, as an absent one does,
    rather than ending the plan pass. And the config is looked up beside the
    manifest's resolved path, so a manifest linked from elsewhere -- a frozen
    name pointing at the paired run's file -- is checked against that run's
    own config."""

    import yaml

    run = tmp_path / "run"
    run.mkdir()
    manifest = _write_manifest(run / "manifest.jsonl", [_record(step=0)])
    (run / ".hydra").mkdir()
    (run / ".hydra" / "config.yaml").write_text("datasets: [unclosed\n")
    monkeypatch.setattr(sys, "argv", ["train_temporal_tracking.py", "--manifest", str(manifest), "--plan_only"])
    train_cli.main()
    error = capsys.readouterr().err
    assert "gives no datasets.train.kubric_max_depth" in error
    assert "cannot be checked against it" in error

    (run / ".hydra" / "config.yaml").write_text(
        yaml.safe_dump({"datasets": {"train": {"kubric_max_depth": 1000}}})
    )
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "manifest-run1.jsonl").symlink_to(manifest)
    monkeypatch.setattr(
        sys, "argv", ["train_temporal_tracking.py", "--manifest", str(frozen / "manifest-run1.jsonl"), "--plan_only"]
    )
    with pytest.raises(SystemExit) as excinfo:
        train_cli.main()
    assert excinfo.value.code == 2
    assert "Pass --kubric_max_depth 1000" in capsys.readouterr().err


def test_the_sampler_comparison_reads_no_seed_from_the_row():
    """No plan reads a dataset seed and the comparison compares none, so a
    row's own, unchecked, cannot end --sampler_from_manifest."""

    from arc.training.scene_sampler import compare_sampler_against_manifest

    for seed in ("x", [7], float("inf"), {"a": 1}):
        result = compare_sampler_against_manifest([_record(dataset_seed=seed)], budget=48, stride=2)
        assert result["compared"] == 1 and result["mismatched"] == []


def test_a_whole_number_written_as_a_float_plans_as_its_integer():
    """Another writer's 3.0 is the integer 3: planned, and planned exactly as
    the integer row is, types included."""

    as_floats = plan_record(
        _record(step=2.0, views=[0.0, 1.0, 2.0, 3.0], frame_start=0.0, seq_len=24.0,
                track_indices=[3.0, 1, 4.0], real_len=100.0),
        budget=48, stride=2,
    )
    as_integers = plan_record(
        _record(step=2, views=[0, 1, 2, 3], frame_start=0, seq_len=24,
                track_indices=[3, 1, 4], real_len=100),
        budget=48, stride=2,
    )
    assert as_floats == as_integers
    for name in ("step", "frame_start", "seq_len", "real_len"):
        assert type(getattr(as_floats, name)) is int, name
    assert all(type(item) is int for item in as_floats.cameras + as_floats.track_indices)


def test_a_row_the_planner_skips_is_not_read_past_its_skip():
    """The field checks sit where each field is read, so a row skipped before
    its window -- too few views -- still skips with a null frame_start, as it
    always did."""

    skipped = plan_record(_record(views=[1], frame_start=None), budget=40, stride=2)
    assert skipped.cause == SKIP_TOO_FEW_VIEWS
    with pytest.raises(ManifestPlanError, match="'track_indices' is not a list of track ids"):
        plan_record(_record(track_indices=None), budget=40, stride=2)
    with pytest.raises(ManifestPlanError, match="'real_len' is not an integer or null"):
        plan_record(_record(real_len="many"), budget=40, stride=2)


@pytest.mark.parametrize(
    "config, exit_code, said",
    [
        (None, None, "is not beside the manifest, so --kubric_max_depth 24.0 cannot be checked"),
        ({"datasets": {"train": {"kubric_max_depth": 24}}}, None, None),
        (
            {"datasets": {"train": {"kubric_max_depth": 1000}}},
            2,
            "--kubric_max_depth 24.0, but the paired run's resolved config",
        ),
        (
            {
                "datasets": {"train": {"kubric_max_depth": 24}},
                "augmentations": {"camera_params_noise": True},
            },
            None,
            "augmentations.camera_params_noise on",
        ),
        ({"datasets": {}}, None, "gives no datasets.train.kubric_max_depth"),
    ],
    ids=["absent", "agrees", "other_cap", "camera_noise", "no_key"],
)
def test_the_plan_pass_checks_the_depth_cap_against_the_paired_run(
    tmp_path, monkeypatch, capsys, config, exit_code, said
):
    """The paired MVTracker run's resolved hydra config sits beside its
    manifest. A depth cap other than --kubric_max_depth trains every replayed
    step on other labels and geometry, so the plan pass refuses it, naming
    both; an augmentation the replay cannot reproduce, an absent config and an
    unreadable one each warn; an agreeing config passes silently."""

    import yaml

    manifest = _write_manifest(tmp_path / "manifest.jsonl", [_record(step=0)])
    if config is not None:
        (tmp_path / ".hydra").mkdir()
        (tmp_path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(config))
    monkeypatch.setattr(
        sys, "argv", ["train_temporal_tracking.py", "--manifest", str(manifest), "--plan_only"]
    )

    if exit_code is None:
        train_cli.main()
    else:
        with pytest.raises(SystemExit) as excinfo:
            train_cli.main()
        assert excinfo.value.code == exit_code
    error = capsys.readouterr().err
    if said is None:
        assert "WARNING" not in error
    else:
        assert said in error
    if exit_code:
        assert "datasets.train.kubric_max_depth 1000" in error and "Pass --kubric_max_depth 1000" in error


# ----------------------------------------------------------------- identity ---


def test_the_plan_identity_is_the_steps_a_manifest_plans(tmp_path):
    """What a resume compares a replayed manifest by: the planned steps, in
    order, every field. So the path, a re-read, key order, a row the planner
    skips and a row field no plan carries change nothing, while an edited
    planned field, a reordered pair, a removed row and an appended planned row
    each change it."""

    records = [_record(step=i, seq_name=f"{i:04d}") for i in range(3)]

    def identity(rows):
        return plan_identity(plan_manifest(rows, budget=48, stride=2).planned)

    base = identity(records)
    expected = hashlib.sha256()
    for plan in plan_manifest(records, budget=48, stride=2).planned:
        line = json.dumps(dataclasses.asdict(plan), sort_keys=True, separators=(",", ":"))
        expected.update((line + "\n").encode("utf-8"))
    assert base == {"planned": 3, "sha256": expected.hexdigest()}

    _write_manifest(tmp_path / "manifest.jsonl", records)
    skipped = _record(step=9, views=[1])
    for same in (
        read_manifest(tmp_path / "manifest.jsonl"),
        [dict(reversed(list(row.items()))) for row in records],
        [*records[:2], skipped, records[2]],
        [records[0], {**records[1], "dataset_seed": 99}, records[2]],
    ):
        assert identity(same) == base

    edited = [records[0], _record(step=1, seq_name="0001", frame_start=2), records[2]]
    for other in (
        edited,
        [records[1], records[0], records[2]],
        records[:2],
        [*records, _record(step=3, seq_name="0003")],
    ):
        assert identity(other) != base
    assert identity([*records, _record(step=3, seq_name="0003")])["planned"] == 4


def test_main_stores_the_steps_it_plans(tmp_path, monkeypatch):
    """A training invocation hashes the planned steps of the rows --max_records
    keeps, so a row past the truncation -- one appended since -- changes
    nothing a resume compares, and a row the planner skips is not a step. The
    stored identity also names how many rows were read. A plan pass stores
    nothing, so it hashes nothing."""

    records = [_record(step=i, seq_name=f"{i:04d}") for i in range(4)]
    records[1] = _record(step=1, seq_name="0001", views=[1])
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    argv = [
        "train_temporal_tracking.py",
        "--manifest", str(manifest),
        "--max_records", "3",
    ]

    planned_only = []
    summary = train_cli._plan_summary
    monkeypatch.setattr(
        train_cli,
        "_plan_summary",
        lambda tally, args: planned_only.append(args.manifest_records)
        or summary(tally, args),
    )
    monkeypatch.setattr(sys, "argv", [*argv, "--plan_only"])
    train_cli.main()
    assert planned_only == [None]

    class _Stored(Exception):
        pass

    stored = []

    def stop(args):
        stored.append(args.manifest_records)
        raise _Stored

    monkeypatch.setattr(train_cli, "_check_training_paths", stop)
    monkeypatch.setattr(
        sys,
        "argv",
        [*argv, "--checkpoint_dir", str(tmp_path), "--output_dir", str(tmp_path / "out")],
    )
    with pytest.raises(_Stored):
        train_cli.main()

    planned = plan_manifest(records[:3], budget=48, stride=2).planned
    assert len(planned) == 2
    assert stored == [{"records": 3, **plan_identity(planned)}]
