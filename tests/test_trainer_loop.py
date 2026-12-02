"""Pins for the training loop: schedule, resume, cache, signals, guards.

The loop is driven end to end here with an injected step function and scene
provider. That is not a testing convenience bolted on: the scene source is
genuinely unbound until a cluster measurement decides it, and the same seam is
what the real provider plugs into. Injecting it means the planner, the schedule,
the cache, the checkpointing and the resume are all under test on CPU, which is
where every regression in this file was found.

The resume test is the one worth reading. A schedule that captures its base rates
*after* `optimizer.load_state_dict` restarts the cosine from the already-decayed
value and compounds it once per requeue — nothing raises, and the only symptom is
a loss curve that flattens on a long job. It is asserted at every step of the
resumed segment, because the final value alone hides it.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import re
import signal
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

import train_temporal_tracking as train_cli
from arc.models.arc.arc import Arc
from arc.training.predictions import (
    PREDICTION_KEYS,
    UNTHRESHOLDED_PREDICTION_KEYS,
    OCCLUSION_DISTANCE_M,
)

# The alpha the eval tests pass, and the threshold it implies. _FakeArc's confidence
# channel spans [1+100q, 101+100q) per query slot, so a tau of 50 lands inside the
# q=0 band and splits it -- which is what makes `occ` a real call rather than a
# constant array that would satisfy every assertion below for the wrong reason.
_EVAL_ALPHA = 5.0
_EVAL_TAU = _EVAL_ALPHA / OCCLUSION_DISTANCE_M
from arc.training.scene_provider import MVTrackerSceneProvider, SceneProviderError
from arc.training.manifest_plan import StepPlan
from arc.training.schedule import (
    apply_learning_rate,
    capture_base_learning_rates,
    warmup_cosine_scale,
)
from arc.training.trainer_state import (
    build_trainer_state,
    capture_rng_state,
    read_trainer_settings,
    read_trainer_state,
    restore_rng_state,
    save_atomically,
)
from test_manifest_plan import _record
from test_sparse_tracking import (
    _assert_same_rng_state,
    _ground_truth_raw_reconstruction,
    _steered_to,
)
from arc.training.manifest_plan import plan_record


# ----------------------------------------------------------------- schedule ---


def test_warmup_rises_then_cosine_decays_without_a_discontinuity():
    """The boundary is where an off-by-one shows, so it is checked directly."""

    values = [
        warmup_cosine_scale(step, warmup_steps=5, total_steps=100, min_lr_scale=0.0)
        for step in range(100)
    ]

    assert values[0] == pytest.approx(1 / 6)
    assert all(b > a for a, b in zip(values[:5], values[1:6])), "warmup must rise"
    assert values[5] == pytest.approx(1.0), "cosine starts at the full rate"
    assert all(b <= a for a, b in zip(values[5:], values[6:])), "then only decays"
    assert values[-1] < 0.01


def test_the_schedule_never_returns_zero_during_warmup():
    """A zero first step wastes a forward and a backward.

    At `warmup_steps=1` it would waste the only warmup step there is.
    """

    assert warmup_cosine_scale(0, warmup_steps=1, total_steps=10) > 0
    assert warmup_cosine_scale(0, warmup_steps=500, total_steps=20000) > 0


def test_steps_past_the_end_hold_the_floor_rather_than_turning_back_up():
    """A naive cosine rises again past total_steps; an overrun must not retrain hot."""

    beyond = warmup_cosine_scale(150, warmup_steps=5, total_steps=100, min_lr_scale=0.1)

    assert beyond == pytest.approx(0.1)


def test_apply_learning_rate_preserves_the_per_group_ratios():
    """The encoder group runs at a tenth of the decoder's, by design.

    A schedule that wrote one rate across all groups would erase the ratio the
    freeze presets depend on, silently and with no error.
    """

    parameter = nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW(
        [{"params": [parameter], "lr": 1e-5}, {"params": [nn.Parameter(torch.zeros(1))], "lr": 1e-6}]
    )
    base = capture_base_learning_rates(optimizer)

    applied = apply_learning_rate(optimizer, base, 0.25)

    assert applied == [pytest.approx(2.5e-6), pytest.approx(2.5e-7)]
    assert applied[0] / applied[1] == pytest.approx(10.0)


# -------------------------------------------------------------- trainer state ---


def test_the_resume_payload_survives_weights_only_and_stays_a_temporal_patch():
    """Measured hazard: `weights_only=True` rejects every numpy object.

    `np.random.get_state()` returns a uint32 ndarray, and one ndarray anywhere in
    the payload does not merely lose that field — it makes the whole file
    unreadable by `load_temporal_tracking_checkpoint`, i.e. it stops being a
    temporal patch at all. The decomposition to plain types is what prevents that,
    and this asserts the patch reader still parses the superset.
    """

    from arc.training.checkpoint import read_temporal_patch_metadata

    model = nn.Linear(4, 3)
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-5}])
    model(torch.randn(2, 4)).sum().backward()
    optimizer.step()

    state = build_trainer_state(
        step=17,
        optimizer=optimizer,
        base_learning_rates=[1e-5],
        settings={"stride": 2},
    )
    payload = {
        "freeze_mode": "temporal_tracking",
        "state_dict": {"weight": model.weight.detach().cpu()},
        **state,
    }

    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = save_atomically(payload, Path(directory) / "train_state.pt")
        restored = read_trainer_state(path)
        assert restored["step"] == 17
        # The reason the decomposition exists: this call is weights_only=True.
        assert read_temporal_patch_metadata(path)["freeze_mode"] == "temporal_tracking"


def test_rng_state_round_trips_across_all_four_streams():
    """A resume that restarts the data order is not a resume."""

    import random

    random.seed(3)
    np.random.seed(3)
    torch.manual_seed(3)
    state = build_trainer_state(
        step=0,
        optimizer=torch.optim.AdamW([{"params": [nn.Parameter(torch.zeros(1))], "lr": 1e-5}]),
        base_learning_rates=[1e-5],
    )

    first = (random.random(), float(np.random.rand()), float(torch.rand(1)))
    restore_rng_state(state["rng"])
    second = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    assert first == second


def write_damaged_torch_file(path: Path, damage: str) -> Path:
    """A file torch.load cannot read, damaged as ``damage`` says: text, an
    empty file, a zip's magic with no central directory, a directory, a
    text the weights-only unpickler reads as a memo lookup (KeyError) or an
    empty stack (IndexError), or a real zip whose pickle record is that text."""

    import zipfile

    if damage == "directory":
        path.mkdir()
        return path
    if damage == "bad_record":
        whole = path.with_name(path.name + ".whole")
        torch.save({"trainer_state_version": 1, "step": 2, "t": torch.ones(4)}, whole)
        with zipfile.ZipFile(whole) as source, zipfile.ZipFile(path, "w") as target:
            for info in source.infolist():
                data = source.read(info.filename)
                if info.filename.endswith("/data.pkl"):
                    data = b"hello world\n"
                target.writestr(info, data)
        whole.unlink()
        return path
    path.write_bytes(
        {
            "text": b"not a checkpoint\n",
            "empty": b"",
            "no_directory": b"PK\x03\x04" + bytes(1000),
            "hello": b"hello world\n",
            "log": b"step 1 loss 0.5\nstep 2 loss 0.4\n",
        }[damage]
    )
    return path


@pytest.mark.parametrize(
    "damage", ["text", "empty", "no_directory", "directory", "hello", "log", "bad_record"]
)
def test_an_unreadable_checkpoint_is_refused_naming_the_file(tmp_path, damage):
    """torch raises any of several classes for a file it cannot read --
    UnpicklingError, EOFError, RuntimeError, an OSError, and from the
    weights-only unpickler KeyError or IndexError, which of them depending on
    the torch version -- naming neither the file nor what it was read as;
    under mmap a text file gets advice to re-save it with the zip format. Both
    readers name the file and torch's class instead, with torch's error as the
    cause, whatever the class."""

    path = write_damaged_torch_file(tmp_path / "train_state.pt", damage)

    for reader in (read_trainer_state, read_trainer_settings):
        with pytest.raises(
            ValueError, match=f"{re.escape(str(path))} cannot be read as a trainer checkpoint: "
        ) as refused:
            reader(path)
        cause = refused.value.__cause__
        assert cause is not None, reader.__name__
        assert f": {type(cause).__name__}: " in str(refused.value), reader.__name__


def test_the_settings_read_maps_the_tensors_and_the_state_read_loads_them(
    tmp_path, monkeypatch
):
    """main()'s pre-check reads only the step and the settings, so its read
    maps the optimizer state (several GB at production) instead of loading it;
    run_training's restore loads it. Pinned by the arguments torch.load gets."""

    import arc.training.trainer_state as trainer_state

    path = tmp_path / "train_state.pt"
    save_atomically(
        build_trainer_state(
            step=2,
            optimizer=torch.optim.AdamW(_toy_model().parameters()),
            base_learning_rates=[1e-3],
        ),
        path,
    )
    calls = []
    load = torch.load

    def recording_load(*args, **kwargs):
        calls.append(kwargs)
        return load(*args, **kwargs)

    monkeypatch.setattr(trainer_state.torch, "load", recording_load)

    assert read_trainer_settings(path)["step"] == 2
    assert read_trainer_state(path)["step"] == 2
    assert calls == [
        {"map_location": "cpu", "weights_only": True, "mmap": True},
        {"map_location": "cpu", "weights_only": True},
    ]


def test_a_bare_temporal_patch_is_refused_as_a_resume_source():
    """It has no optimizer and no step, so resuming from it restarts training.

    Silently, while reporting that it continued — which is the failure this
    message exists to prevent.
    """

    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "patch.pt"
        torch.save({"freeze_mode": "temporal_tracking", "state_dict": {}}, path)

        with pytest.raises(RuntimeError, match="carries no trainer_state_version"):
            read_trainer_state(path)


# ---------------------------------------------------------------- the loop ---


@dataclass
class _Recorded:
    step: int
    scene_id: int
    lr: float


def _loop_args(tmp_path, **overrides):
    args = SimpleNamespace(
        observation_budget=48,
        stride=2,
        num_steps=8,
        warmup_steps=2,
        min_lr_scale=0.0,
        grad_clip=1.0,
        huber_delta_m=0.05,
        precision="32",
        save_every=0,
        resume=None,
        max_device_fraction=0.97,
        scene_cache=1,
        # Present so a val_plans-carrying run reaches the eval instead of dying on
        # a missing attribute; 0 keeps every existing test's behaviour unchanged.
        eval_every=0,
        max_scene_skip_fraction=0.02,
        max_consecutive_scene_skips=10,
        # Read by the loop's skip branch for a scene that loaded but no anchor
        # could supervise; 0.02 is the parser's default. A guard threshold, so
        # NOT stored by _checkpoint_settings, like the two above.
        max_unsupervisable_fraction=0.02,
        # _checkpoint_settings reads these at every checkpoint write and resume.
        min_views=2,
        max_time_indices=32,
        exclude_data_root=[],
        kubric_max_depth=24.0,
        # The canonical anchor spec: _checkpoint_settings stores it and the
        # eval call site records it. The default is the single-anchor spec
        # every existing test's behaviour assumes.
        query_anchors=["0:0"],
        # The spec's other half, stored alongside it: off is the per-run
        # contract every existing test assumes.
        adaptive_query_anchors=False,
        # The held-out window's cameras, the parser's default. Stored and
        # refused on resume like the spec, and run_training reads it to work out
        # which slots that window seats; every loop test needs it present.
        val_cameras=[0, 1, 2, 3],
        # The window's other dimension: the clip length its times are clamped
        # to. _checkpoint_settings stores it and _validate_args/_val_plans derive
        # the held-out window from it, so every loop test needs it present; 24
        # is the parser's default and the loader's evaluation clip.
        val_seq_len=24,
        # Where the time-index table started. _checkpoint_settings stores both
        # and check_resume_settings refuses a change, so every loop test needs
        # them present; these are the parser's defaults.
        time_embedding_init="orthogonal",
        time_embedding_init_scale=0.3,
        # Read by seed_time_index_embedding, which draws the orthogonal rows
        # from its own generator rather than the global stream.
        seed=0,
        # Which objective the run descends. Every weight at 0 is the
        # position-only contract every existing test assumes;
        # _checkpoint_settings stores all four and check_resume_settings refuses
        # a change, so every loop test needs them present. `confidence_alpha` is
        # post-_validate_args here -- a float or None, never the flag's "auto"
        # string.
        confidence_weight=0.0,
        sync_weight=0.0,
        velocity_weight=0.0,
        # The point term and the preset: weight 0, the contract every existing
        # test assumes, under the temporal_tracking preset every test model
        # carries (a resume refuses a checkpoint trained under another preset,
        # before anything is restored). point_weight is stored and refused like
        # the weights above; _validate_args reads all three for the coupling,
        # and main's build_optimizer reads the rate.
        point_weight=0.0,
        freeze_mode="temporal_tracking",
        geometry_lr=None,
        # Head geometry: per-slot, the contract every existing test assumes.
        # _checkpoint_settings stores it and check_resume_settings refuses a
        # change, so every loop test needs it present.
        merge_synchronized_slots=False,
        confidence_alpha=None,
        # The run's frozen alpha, which run_training pins after the first step
        # and _checkpoint_settings carries. None until something resolves it.
        resolved_confidence_alpha=None,
        # Memory, not objective. _checkpoint_settings stores it and
        # check_resume_settings warns -- rather than refuses -- on a change, so
        # every loop test needs it present. Off is the parser's default and the
        # behaviour every existing test assumes.
        encoder_local_checkpointing=False,
        # How many micro-steps average into one optimizer step. run_training
        # derives its window arithmetic from it and _checkpoint_settings stores
        # it; 1 is the parser's default and the every-step-is-a-window contract
        # every existing test assumes.
        grad_accum=1,
        # How many processes train the run, one per GPU: derived from the
        # WORLD_SIZE launch variable by _validate_args, read by run_training and
        # _plan_summary, and stored by _checkpoint_settings (REFUSED tier, absent
        # default 1), so every loop test needs it present. 1 is the
        # single-process run every existing test assumes; tests/test_data_parallel.py
        # drives 2 over a gloo group.
        world_size=1,
        # The query anchor every step's loss composes on: stream-defining
        # (REFUSED tier, absent default "predicted"), read by
        # _checkpoint_settings, _plan_summary and run_training's step and eval
        # calls, so every loop test needs it present. The model's own anchor
        # is the parser's default and today's step.
        query_anchor_source="predicted",
        # The eval's own anchor flag. Changes no gradient, so NOT stored by
        # _checkpoint_settings and in neither resume tier, like the guard
        # thresholds; _eval_query_anchor_source resolves it for run_training
        # and _plan_summary, so every loop test needs it present. None is the
        # parser's default: the eval follows the training source.
        eval_query_anchor_source=None,
        # The geometry-input training flags: stream-defining (REFUSED tier,
        # absent-default False), read by _checkpoint_settings and
        # _plan_summary, so every loop test needs them present. Off is the
        # parser's default and the behaviour every existing test assumes.
        depth_input=False,
        camera_input=False,
        # The refinement pair: stream-defining (REFUSED tier, absent defaults
        # 1 and the parser's gamma), read by _checkpoint_settings,
        # _plan_summary, _validate_args and run_training's step and eval
        # calls, so every loop test needs them present. One pass at the
        # parser's gamma is today's behaviour and what every existing test
        # assumes; at one pass gamma is inert.
        refine_iters=1,
        refine_gamma=0.8,
        # The eval-only visual dump: NOT stored by _checkpoint_settings and in
        # no resume tier, like the anchor diagnostics. run_training resolves the
        # scenes at its preflight and threads both into evaluate_held_out, and
        # _validate_args reads both, so every loop test needs them present.
        # Empty is the parser's default and writes nothing, the behaviour every
        # existing test assumes.
        eval_visual_scenes=[],
        eval_visual_stride=4,
        # The eval's extra anchors and its benchmark clip set: eval-only too, so
        # NOT stored by _checkpoint_settings and in no resume tier. run_training
        # resolves the anchors for every eval; _validate_args reads both, and
        # _has_held_out and _open_benchmark the clip set, so every loop test needs
        # them present. None is the parser's default: no extra anchor, no benchmark.
        eval_query_anchors=None,
        eval_benchmark_clips=None,
        # Where the stream came from, read by _plan_summary's scene_source
        # block and by nothing in the loop: a manifest, the mode every existing
        # test assumes.
        manifest="manifest.jsonl",
        # The sampled stream's identity (REFUSED tier, absent default None),
        # read by _checkpoint_settings and _plan_summary, so every loop test
        # needs it present. None is manifest mode, the behaviour every existing
        # test assumes; main() fills it in only under --scene_pool.
        scene_sampler=None,
        # The second pool, read by _plan_summary, _scene_source and the loop's
        # pool labels, guards and history rows. None is a single-source run, the
        # behaviour every existing test assumes.
        extra_pool=None,
        # What the loader, the plan and the model are built from, stored by
        # _checkpoint_settings (REFUSED tier, warned when a checkpoint predates
        # them), so every loop test needs them present: the parser's defaults,
        # and base_weights None because main() fills it in only from a real
        # --checkpoint_dir, which no loop test loads. manifest_records is
        # stored too but compared by check_resume_manifest, in neither tier;
        # None because main() fills it in only from a manifest it planned.
        size=512,
        dataset_name="kubric-multiview-v3",
        min_shared_queries=64,
        max_records=None,
        base_weights=None,
        manifest_records=None,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _plans(count):
    return [
        plan_record(_record(step=i, seq_name=f"{i % 3:04d}"), budget=48, stride=2)
        for i in range(count)
    ]


def _toy_model():
    model = nn.Linear(3, 2)
    model.freeze = "temporal_tracking"
    return model


def _recording_step(recorded):
    def step_fn(*, model, scene, plan, optimizer, scaler, learning_rates, step, **_):
        # A real gradient so the optimizer state actually advances; without one,
        # resume equality would hold trivially.
        loss = model(torch.ones(1, 3)).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        recorded.append(_Recorded(step=step, scene_id=id(scene), lr=learning_rates[0]))
        return train_cli.StepOutcome(
            step=step,
            seq_name=plan.seq_name,
            loss=float(loss.item()),
            metric_error_m=0.0,
            sample_count=1,
            alignment_scale=1.0,
            alignment_residual_m=0.0,
            learning_rates=list(learning_rates),
            gradient_norms={},
        )

    return step_fn


def _run(tmp_path, args, recorded, plans=None):
    model = _toy_model()
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    return model, train_cli.run_training(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        plans=plans or _plans(4),
        args=args,
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=_recording_step(recorded),
        output_dir=tmp_path,
    )


def test_resume_reproduces_an_uninterrupted_run_at_every_step(tmp_path):
    """Work-order test 4, asserted per step rather than only at the end.

    The bug it exists for compounds: capturing `base_lrs` after
    `optimizer.load_state_dict` restarts the cosine from the decayed rate, so the
    effective rate decays as scale(N)**segments across requeues. On a short run
    the final weights barely differ, which is exactly why the final value is not
    what gets compared here.
    """

    train_cli._STOP_REQUESTED.clear()
    torch.manual_seed(0)
    whole: list[_Recorded] = []
    reference_model, _ = _run(tmp_path / "whole", _loop_args(tmp_path, num_steps=8), whole)

    # Interrupt an *8-step* run after 4 rather than running a 4-step one: the
    # cosine denominator is total_steps, so a shorter run is a different schedule
    # and would not be the same first half at all.
    torch.manual_seed(0)
    first: list[_Recorded] = []
    base_step = _recording_step(first)

    def interrupted_step(**kwargs):
        outcome = base_step(**kwargs)
        if kwargs["step"] == 3:
            train_cli._request_stop(signal.SIGUSR1, None)
        return outcome

    model = _toy_model()
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    train_cli.run_training(
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=8),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=interrupted_step,
        output_dir=tmp_path / "b",
    )
    train_cli._STOP_REQUESTED.clear()
    checkpoint = tmp_path / "b" / "train_state.pt"
    assert checkpoint.is_file()
    assert len(first) == 4, "the interrupt must land after exactly four steps"

    second: list[_Recorded] = []
    resumed_model, _ = _run(
        tmp_path / "c",
        _loop_args(tmp_path, num_steps=8, resume=str(checkpoint)),
        second,
    )

    assert [r.step for r in first + second] == list(range(8))
    # The LR at every resumed step must match the uninterrupted run's.
    for whole_step, resumed_step in zip(whole[4:], second):
        assert resumed_step.step == whole_step.step
        assert resumed_step.lr == pytest.approx(whole_step.lr), (
            f"step {resumed_step.step}: resumed lr {resumed_step.lr} != "
            f"uninterrupted {whole_step.lr}; the cosine restarted"
        )
    for name, parameter in resumed_model.named_parameters():
        torch.testing.assert_close(
            parameter, dict(reference_model.named_parameters())[name],
            rtol=1e-6, atol=1e-6, msg=f"{name} diverged across the resume",
        )


def test_a_resume_that_changes_the_replayed_stream_is_refused(tmp_path):
    """A changed budget or stride re-plans a different stream under a continued
    step counter; the loop must refuse before restoring any state."""

    train_cli._STOP_REQUESTED.clear()
    _run(tmp_path / "a", _loop_args(tmp_path, num_steps=4), [])
    checkpoint = tmp_path / "a" / "train_state.pt"
    assert checkpoint.is_file()

    with pytest.raises(RuntimeError, match="stride") as excinfo:
        _run(
            tmp_path / "b",
            _loop_args(tmp_path, num_steps=4, resume=str(checkpoint), stride=4),
            [],
        )
    assert "stride=2" in str(excinfo.value) and "stride=4" in str(excinfo.value)


def test_a_resume_that_extends_the_run_warns_and_continues(tmp_path, capsys):
    """Raising num_steps is how a finished run is extended; it must proceed,
    but say so, because the cosine's denominator changes with it."""

    train_cli._STOP_REQUESTED.clear()
    _run(tmp_path / "a", _loop_args(tmp_path, num_steps=4), [])
    checkpoint = tmp_path / "a" / "train_state.pt"

    second: list[_Recorded] = []
    _run(
        tmp_path / "b",
        _loop_args(tmp_path, num_steps=6, resume=str(checkpoint)),
        second,
    )

    error_output = capsys.readouterr().err
    assert "num_steps=4" in error_output and "num_steps=6" in error_output
    assert [r.step for r in second] == [4, 5]


def test_a_resume_reports_the_checkpoints_rates_it_trained_under(tmp_path, capsys):
    """A changed rate flag does not take effect on a resume: the checkpoint's
    base rates win, with a warning. So the rates the run reports -- which main
    names into run_summary.json, where it used to write the flags' -- must be
    the checkpoint's, and every resumed step must have run at them."""

    train_cli._STOP_REQUESTED.clear()
    _, first = _run(tmp_path / "a", _loop_args(tmp_path, num_steps=4), [])
    assert first["base_learning_rates"] == [1e-3]

    model = _toy_model()
    steps: list[_Recorded] = []
    second = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 5e-4}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(
            tmp_path, num_steps=6, resume=str(tmp_path / "a" / "train_state.pt")
        ),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=_recording_step(steps),
        output_dir=tmp_path / "b",
    )

    assert second["base_learning_rates"] == [1e-3]
    assert "the flag change has NOT taken effect" in capsys.readouterr().err
    assert [record.step for record in steps] == [4, 5]
    for record in steps:
        assert record.lr == pytest.approx(
            1e-3 * warmup_cosine_scale(record.step, warmup_steps=2, total_steps=6)
        )


def test_a_checkpoint_without_stored_settings_is_refused(tmp_path):
    """A refused-tier key absent from the checkpoint refuses the resume.

    The tolerance this replaces let a pre-field checkpoint resume under a
    different anchor spec -- or budget, or stride -- unchecked. A key whose
    absence resolves to one value (_RESUME_SETTINGS_ABSENT_DEFAULTS) or names
    none (_RESUME_SETTINGS_UNVERIFIABLE_WHEN_ABSENT) is the exception, tested
    with its flag; every other absent key refuses, naming it.
    """

    with pytest.raises(RuntimeError, match="carries no stored"):
        train_cli.check_resume_settings({}, _loop_args(tmp_path))

    # A partial dict is refused too, naming the specific missing key.
    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del stored["query_anchors"]
    with pytest.raises(RuntimeError, match="query_anchors"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path))

    # Warned-tier keys stay tolerant when absent: they only reshape the
    # remaining schedule.
    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del stored["num_steps"]
    train_cli.check_resume_settings(stored, _loop_args(tmp_path))


def test_the_settings_refusal_names_both_values(tmp_path):
    stored = train_cli._checkpoint_settings(_loop_args(tmp_path, precision="bf16-mixed"))
    with pytest.raises(RuntimeError) as excinfo:
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, precision="32"))
    assert "bf16-mixed" in str(excinfo.value)
    assert "'32'" in str(excinfo.value)


def test_the_refusal_covers_the_mapped_and_coerced_settings(tmp_path):
    """excluded_data_roots is stored under the plan summary's name rather than
    the args attribute, and kubric_max_depth as a float; both are as
    stream-defining as stride, so both must still be compared."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path, exclude_data_root=["/old"]))
    with pytest.raises(RuntimeError) as excinfo:
        train_cli.check_resume_settings(
            stored, _loop_args(tmp_path, exclude_data_root=["/new"])
        )
    assert "/old" in str(excinfo.value) and "/new" in str(excinfo.value)

    # 1000 is what MVTracker's loader defaults to when built without training
    # args -- exactly the silent drift the flag exists to prevent.
    stored = train_cli._checkpoint_settings(_loop_args(tmp_path, kubric_max_depth=1000.0))
    with pytest.raises(RuntimeError, match="kubric_max_depth"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path))


def test_a_resume_that_changes_the_anchor_spec_is_refused(tmp_path):
    """The spec is stream-defining: it decides which observations each step
    supervises and how the loss reduces over them, so a changed -- or reordered
    -- spec under a continued step counter is a different run. Order matters:
    the first anchor owns the Sim(3) and assignment tiebreaks on anchor index."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    with pytest.raises(RuntimeError) as excinfo:
        train_cli.check_resume_settings(
            stored, _loop_args(tmp_path, query_anchors=["0:0", "1:0"])
        )
    assert "['0:0']" in str(excinfo.value)
    assert "['0:0', '1:0']" in str(excinfo.value)

    reordered = train_cli._checkpoint_settings(
        _loop_args(tmp_path, query_anchors=["1:0", "0:0"])
    )
    with pytest.raises(RuntimeError, match="query_anchors"):
        train_cli.check_resume_settings(
            reordered, _loop_args(tmp_path, query_anchors=["0:0", "1:0"])
        )

    # The matching spec continues.
    train_cli.check_resume_settings(
        train_cli._checkpoint_settings(_loop_args(tmp_path, query_anchors=["0:0", "1:0"])),
        _loop_args(tmp_path, query_anchors=["0:0", "1:0"]),
    )


def test_a_resume_that_changes_the_held_out_cameras_is_refused(tmp_path):
    """--val_cameras stopped being only the window's shape.

    Under --adaptive_query_anchors the window drops every slot it cannot seat,
    so this count IS the eval's anchor count: a second segment run under fewer
    cameras would keep extending one held-out curve while measuring something
    narrower, with the step counter continuing and nothing saying so. Order is
    refused too, because the first surviving slot owns the eval's Sim(3).
    """

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    assert stored["val_cameras"] == [0, 1, 2, 3]

    with pytest.raises(RuntimeError, match="val_cameras") as excinfo:
        train_cli.check_resume_settings(
            stored, _loop_args(tmp_path, val_cameras=[0, 1])
        )
    assert "[0, 1, 2, 3]" in str(excinfo.value) and "[0, 1]" in str(excinfo.value)

    with pytest.raises(RuntimeError, match="val_cameras"):
        train_cli.check_resume_settings(
            stored, _loop_args(tmp_path, val_cameras=[3, 2, 1, 0])
        )

    # The same window continues.
    train_cli.check_resume_settings(stored, _loop_args(tmp_path))


@pytest.mark.parametrize(
    "key, before, after",
    [
        ("huber_delta_m", 0.05, 0.1),
        ("grad_clip", 1.0, 0.5),
        ("size", 512, 448),
        ("dataset_name", "kubric-multiview-v3", "kubric-multiview-v3-noise1cm"),
        ("min_shared_queries", 64, 32),
        ("base_weights", "sha256:" + "a" * 64, "sha256:" + "b" * 64),
    ],
)
def test_a_resume_that_changes_a_newly_stored_setting_is_refused(tmp_path, key, before, after):
    """Each changes what trains under a continued step counter: the knee the
    objective and the reported `loss` itself, the clip every update, size,
    dataset_name and min_shared_queries what the loader hands the plans,
    base_weights the frozen weights the patch trains against -- a hash, so its
    refusal names the files rather than a flag to restore. The same value
    continues with nothing to say."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path, **{key: before}))
    assert stored[key] == before
    with pytest.raises(RuntimeError, match=re.escape(f"carries {key}={before!r}")) as refused:
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, **{key: after}))
    remedy = (
        "pass a --checkpoint_dir holding the config.json and weights the run "
        "trained from"
        if key == "base_weights"
        else "pass " + " ".join(train_cli._flag_tokens(key, before))
    )
    # The way out is a new run in a directory of its own: in this one, a run
    # without --resume is refused as a used directory.
    assert (
        f"one run; {remedy}, or start a fresh run without --resume, in another --output_dir"
        in str(refused.value)
    )
    assert train_cli.check_resume_settings(stored, _loop_args(tmp_path, **{key: before})) == []


# One non-default value per refused flag, with the companion flags it needs
# to validate, so a remedy's argv is parsed back under the real parser.
_NON_DEFAULT_SETTINGS = {
    "observation_budget": (24, []),
    "stride": (3, []),
    "min_views": (3, []),
    "max_time_indices": (16, []),
    "query_anchors": (["0:0", "1:0"], []),
    "adaptive_query_anchors": (True, []),
    "val_cameras": ([0, 1], []),
    "val_seq_len": (12, []),
    "kubric_max_depth": (12.0, []),
    "size": (448, []),
    "dataset_name": ("kubric-multiview-v3-noise1cm", []),
    "min_shared_queries": (32, []),
    "time_embedding_init": ("zeros", []),
    "time_embedding_init_scale": (0.5, []),
    "confidence_weight": (0.1, []),
    "sync_weight": (0.1, []),
    "velocity_weight": (0.1, []),
    "point_weight": (
        0.1, ["--freeze_mode", "temporal_tracking_global_attention_geometry"]
    ),
    "huber_delta_m": (0.1, []),
    "merge_synchronized_slots": (True, []),
    "depth_input": (True, []),
    "camera_input": (True, []),
    "refine_iters": (2, []),
    "refine_gamma": (0.5, []),
    "query_anchor_source": ("gt_depth", []),
    "confidence_alpha": (1.5, ["--confidence_weight", "0.1"]),
    "precision": ("32", []),
    "grad_accum": (2, []),
    "grad_clip": (0.5, []),
}


def test_every_refused_key_names_a_remedy_the_parser_reads_back():
    """A refusal tells the operator what to pass to continue the run, and that
    has to be right: every refused key is one of the four no flag names (the
    base weights, WORLD_SIZE, --exclude_data_root's repeats and the sampled
    stream's identity) or a flag whose remedy argv, parsed by the real parser
    and validated, gives back the stored value -- the parser's default and one
    other value, under the companion flags it needs."""

    special = {"base_weights", "world_size", "excluded_data_roots", "scene_sampler"}
    parser = train_cli.build_arg_parser()
    options = {option for action in parser._actions for option in action.option_strings}
    flags = [key for key in train_cli._RESUME_SETTINGS_REFUSED if key not in special]
    assert set(flags) == set(_NON_DEFAULT_SETTINGS)

    def round_trip(key, value, extra):
        args = parser.parse_args(
            ["--manifest", "m.jsonl", *extra, *train_cli._flag_tokens(key, value)]
        )
        train_cli._validate_args(args)
        return train_cli._checkpoint_settings(args)[key]

    plain = parser.parse_args(["--manifest", "m.jsonl"])
    train_cli._validate_args(plain)
    defaults = train_cli._checkpoint_settings(plain)
    for key in flags:
        assert f"--{key}" in options, key
        assert round_trip(key, defaults[key], []) == defaults[key], key
        value, extra = _NON_DEFAULT_SETTINGS[key]
        assert value != defaults[key], key
        assert round_trip(key, value, extra) == value, key
        remedy = train_cli._resume_remedy(key, value, defaults[key])
        tokens = train_cli._flag_tokens(key, value)
        assert remedy == (f"pass {' '.join(tokens)}" if tokens else f"drop --{key}")


def test_the_keys_no_flag_names_get_their_own_remedy():
    """A pool index rebuilt in place changes only the stream's index hash, and
    no flag restores it; a WORLD_SIZE change is a launch; the roots repeat a
    flag; and a manifest/pool switch names the flag to swap. None of them may
    say 'restore the flag'."""

    from arc.training.scene_sampler import SAMPLER_IDENTITY_SOURCES

    trained = {
        "pool": "/pool",
        "index_hash": "a" * 64,
        "sampler_seed": 7,
        "view_count_weights": "2:1",
        "transform_probability": 1.0,
    }
    rebuilt = train_cli._resume_remedy("scene_sampler", trained, {**trained, "index_hash": "b" * 64})
    assert rebuilt.startswith("restore the pool_index.json the run sampled (content hash aaaaaaaaaaaa")
    assert "new stream no resume continues" in rebuilt
    reseeded = train_cli._resume_remedy("scene_sampler", trained, {**trained, "sampler_seed": 8})
    assert reseeded == "restore --sampler_seed 7"
    with_extra = {**trained, "extra_pool": "/clips", "extra_pool_index_hash": "c" * 64, "extra_pool_weight": 0.2}
    assert set(with_extra) == set(SAMPLER_IDENTITY_SOURCES)
    assert "drop --extra_pool" in train_cli._resume_remedy("scene_sampler", trained, with_extra)
    assert "--manifest in place of --scene_pool" in train_cli._resume_remedy(
        "scene_sampler", None, trained
    )
    assert "--scene_pool /pool in place of --manifest" in train_cli._resume_remedy(
        "scene_sampler", trained, None
    )
    assert "WORLD_SIZE=1" in train_cli._resume_remedy("world_size", 1, 2)
    assert train_cli._resume_remedy("excluded_data_roots", ["/a", "/b"], []) == (
        "pass --exclude_data_root /a --exclude_data_root /b and no other"
    )
    assert train_cli._resume_remedy("excluded_data_roots", [], ["/a"]) == (
        "drop every --exclude_data_root"
    )


@pytest.mark.parametrize("key", sorted(train_cli._RESUME_SETTINGS_ABSENT_DEFAULTS))
def test_a_changed_value_against_an_absent_key_names_its_own_remedy(tmp_path, key):
    """A checkpoint from before a key resolves it to the one value it could
    have had; another value is refused with that key's remedy -- not with the
    loss-term story every such key used to get, which fit four of fifteen."""

    implied = train_cli._RESUME_SETTINGS_ABSENT_DEFAULTS[key]
    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del stored[key]
    if key == "scene_sampler":
        changed = {"scene_sampler": {"pool": "/pool", "index_hash": "a" * 64}}
    elif key == "world_size":
        changed = {"world_size": 2}
    else:
        value, _ = _NON_DEFAULT_SETTINGS[key]
        changed = {key: value}

    with pytest.raises(RuntimeError, match=f"predates '{key}'") as refused:
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, **changed))

    message = str(refused.value)
    assert "loss term" not in message
    assert train_cli._resume_remedy(key, implied, changed[key]) in message


def test_a_checkpoint_predating_the_newly_stored_settings_resumes_with_one_warning(tmp_path):
    """Before the checkpoint stored them, each of these flags could take any
    value, so their absence names none, and refusing would strand every live run
    at its next requeue. The resume continues at whatever this invocation
    passes -- non-default values too -- and one returned line names each key the
    comparison could not check, with its value; a key stored all along is still
    compared, and a refusal returns no line at all."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    for key in train_cli._RESUME_SETTINGS_UNVERIFIABLE_WHEN_ABSENT:
        del stored[key]
    current = _loop_args(
        tmp_path, huber_delta_m=0.1, size=448, base_weights="sha256:" + "b" * 64
    )

    (line,) = train_cli.check_resume_settings(stored, current)
    assert line.startswith("WARNING --resume checkpoint predates storing these settings")
    assert line.endswith(
        "size=448, dataset_name='kubric-multiview-v3', "
        "min_shared_queries=64, huber_delta_m=0.1, base_weights='sha256:"
        + "b" * 64
        + "', grad_clip=1.0"
    )

    # Only the absent ones are named.
    partial = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del partial["grad_clip"]
    (line,) = train_cli.check_resume_settings(partial, _loop_args(tmp_path))
    assert line.endswith("from this segment on: grad_clip=1.0")

    with pytest.raises(RuntimeError, match="carries precision="):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, precision="bf16-mixed"))

    unverifiable = set(train_cli._RESUME_SETTINGS_UNVERIFIABLE_WHEN_ABSENT)
    assert unverifiable <= set(train_cli._RESUME_SETTINGS_REFUSED)
    assert not unverifiable & set(train_cli._RESUME_SETTINGS_ABSENT_DEFAULTS)


def _manifest_plans(records, **plan_kwargs):
    from arc.training.manifest_plan import plan_manifest

    return plan_manifest(records, **{"budget": 48, "stride": 2, **plan_kwargs}).planned


def _manifest_args(directory, records, plan_kwargs=None, **overrides):
    """Loop args as main() leaves them for a manifest holding ``records``: the
    file, and the identity of the steps the planner makes of them."""

    from arc.training.manifest_plan import plan_identity
    from test_manifest_plan import _write_manifest

    directory.mkdir(parents=True)
    path = _write_manifest(directory / "manifest.jsonl", records)
    plans = _manifest_plans(records, **(plan_kwargs or {}))
    return _loop_args(
        directory,
        manifest=str(path),
        manifest_records={"records": len(records), **plan_identity(plans)},
        **overrides,
    )


def test_a_resume_checks_the_manifest_steps_against_the_step_it_stopped_at(tmp_path):
    """Every replayed step is plans[step % len(plans)], and MVTracker appends
    to its manifest while its run goes on. So the planned steps are compared
    against the step the checkpoint stopped at: the same steps resume silently
    -- a moved copy, or a row field no plan carries, edited -- and steps
    planned after the run's resume with a warning while the run has not
    wrapped past the old end (or when there are none). A changed planned step
    -- an edit, a reorder, a removed row, the same rows planned differently --
    or new steps under a wrapped run are refused."""

    rows = [_record(step=i, seq_name=f"{i:04d}") for i in range(5)]
    grown = [*rows, _record(step=5, seq_name="0005"), _record(step=6, seq_name="0006")]
    unplannable = [*rows, _record(step=5, views=[1]), _record(step=6, views=[1])]
    stored = train_cli._checkpoint_settings(_manifest_args(tmp_path / "trained", rows))
    assert stored["manifest_records"]["records"] == 5
    assert stored["manifest_records"]["planned"] == 5
    variants = iter(range(100))

    def check(records, step, **plan_kwargs):
        args = _manifest_args(tmp_path / f"variant{next(variants)}", records, plan_kwargs)
        plans = _manifest_plans(records, **plan_kwargs)
        return train_cli.check_resume_manifest(stored, args, step=step, plans=plans)

    assert check(rows, step=9) == []
    assert check([rows[0], {**rows[1], "dataset_seed": 99}, *rows[2:]], step=9) == []
    (line,) = check(grown, step=5)
    assert line == (
        "WARNING the manifest rows this run reads have changed since the "
        "checkpoint was written (5 -> 7 rows, 5 -> 7 planned steps), but its "
        "first 5 planned steps are the run's, so every step it trained plans the "
        "same and it continues as one uninterrupted replay of the current manifest"
    )
    with pytest.raises(RuntimeError, match="stops at step 6, past the 5 steps"):
        check(grown, step=6)
    (line,) = check(unplannable, step=9)
    assert "(5 -> 7 rows, 5 -> 5 planned steps)" in line

    edited = [*rows[:2], _record(step=2, seq_name="0002", frame_start=2), *rows[3:]]
    for records, plan_kwargs in (
        (edited, {}),
        ([*edited, *grown[5:]], {}),
        ([rows[1], rows[0], *rows[2:]], {}),
        (rows[:4], {}),
        (rows, {"budget": 8}),
        (grown, {"budget": 8}),
    ):
        with pytest.raises(RuntimeError, match="planned steps do not start with the 5"):
            check(records, step=1, **plan_kwargs)


def test_a_manifest_with_skipped_rows_resumes_by_its_planned_steps(tmp_path):
    """The paired run's manifests skip about a fifth of their rows, so a
    stored identity's row and step counts differ, and the check must read the
    step count where it means steps. Seven rows plan five steps here: an
    append warns at step 5 and is refused at step 6, naming the stored row
    count as the --max_records that resumes, and the first seven rows of the
    grown manifest resume silently."""

    skipped = {"views": [1]}
    rows = [
        _record(step=0, seq_name="0000"),
        _record(step=1, **skipped),
        _record(step=2, seq_name="0002"),
        _record(step=3, seq_name="0003"),
        _record(step=4, **skipped),
        _record(step=5, seq_name="0005"),
        _record(step=6, seq_name="0006"),
    ]
    grown = [*rows, _record(step=7, seq_name="0007")]
    stored = train_cli._checkpoint_settings(_manifest_args(tmp_path / "trained", rows))
    assert {key: stored["manifest_records"][key] for key in ("records", "planned")} == {
        "records": 7,
        "planned": 5,
    }

    def check(records, step, name):
        args = _manifest_args(tmp_path / name, records)
        return train_cli.check_resume_manifest(
            stored, args, step=step, plans=_manifest_plans(records)
        )

    (line,) = check(grown, step=5, name="unwrapped")
    assert "(7 -> 8 rows, 5 -> 6 planned steps)" in line
    with pytest.raises(
        RuntimeError, match="replay only the 7 rows the run planned from, with --max_records 7"
    ):
        check(grown, step=6, name="wrapped")
    assert check(grown[:7], step=6, name="copy") == []


def test_a_record_cap_is_named_only_where_it_decides_and_every_remedy_resumes(tmp_path):
    """--max_records is compared only through the steps the kept rows plan.
    A cap cuts a plan short only at its end, so it is named in the prefix
    refusal only when it limits the rows read now and leaves fewer steps than
    the run trained; a raised or dropped cap beside an edited row gets the
    rows' own wording. Every rows-based refusal's remedy is the --max_records
    of the rows the run planned from, and passing it resumes -- whatever cap
    the run had, a stored cap that never limited the rows included. The
    append warning states the counts and the cap change, claiming no cause."""

    rows = [_record(step=i, seq_name=f"{i:04d}") for i in range(10)]
    edited = [rows[0], {**rows[1], "frame_start": 2}, *rows[2:]]
    variants = iter(range(1000))

    def trained_on(kept, cap):
        args = _manifest_args(tmp_path / f"trained{next(variants)}", rows[:kept], max_records=cap)
        return train_cli._checkpoint_settings(args)

    def check(stored, manifest, step, cap):
        kept = manifest if cap is None else manifest[:cap]
        args = _manifest_args(tmp_path / f"variant{next(variants)}", kept, max_records=cap)
        return train_cli.check_resume_manifest(
            stored, args, step=step, plans=_manifest_plans(kept)
        )

    def remedied(error):
        (count,) = re.findall(
            r"replay only the (\d+) rows the run planned from, with --max_records \1 or a "
            r"copy of the manifest's first \1 rows",
            str(error),
        )
        return int(count)

    capped = trained_on(6, 6)
    # A lowered cap that cuts the plan short is named, and its remedy resumes.
    with pytest.raises(RuntimeError) as refused:
        check(capped, rows, step=3, cap=4)
    assert (
        "--max_records 4 leaves 4 planned steps, fewer than the 6 the run's manifest planned"
        in str(refused.value)
    )
    assert check(capped, rows, step=3, cap=remedied(refused.value)) == []
    # A raised cap beside an edited row: the rows' wording, not the cap's.
    with pytest.raises(RuntimeError, match="An edited, inserted, reordered or removed row") as refused:
        check(capped, edited, step=3, cap=8)
    assert "--max_records 8 leaves" not in str(refused.value)
    # A manifest that lost rows plans fewer steps under a cap it does not
    # reach: the rows cut the plan short, not the cap.
    with pytest.raises(RuntimeError, match="An edited, inserted, reordered or removed row") as refused:
        check(capped, rows[:4], step=3, cap=8)
    assert "--max_records 8 leaves" not in str(refused.value)
    # A cap that keeps every row the run planned from, beside a row that now
    # plans nothing: the rows' wording -- restoring that cap could not help.
    unplanned = [rows[0], rows[1], {**rows[2], "data_root": None}, *rows[3:]]
    with pytest.raises(RuntimeError, match="An edited, inserted, reordered or removed row") as refused:
        check(capped, unplanned, step=3, cap=6)
    assert "--max_records 6 leaves" not in str(refused.value)
    # Wrapped: the remedy is the run's rows whatever the caps, and it resumes --
    # a stored cap of 10 that never limited six rows included.
    for stored, cap in ((capped, 8), (capped, None), (trained_on(6, 10), None), (trained_on(6, None), 8)):
        with pytest.raises(RuntimeError, match="the run wrapped") as refused:
            check(stored, rows, step=9, cap=cap)
        assert remedied(refused.value) == 6
        assert check(stored, rows, step=9, cap=6) == []
    # Not wrapped: a warning that states the counts and the cap change.
    (line,) = check(capped, rows, step=5, cap=8)
    assert line.startswith(
        "WARNING the manifest rows this run reads have changed since the checkpoint "
        "was written (6 -> 8 rows, 6 -> 8 planned steps; --max_records 6 -> 8), but "
        "its first 6 planned steps are the run's"
    )
    (line,) = check(trained_on(6, 10), rows, step=5, cap=None)
    assert "(6 -> 10 rows, 6 -> 10 planned steps; --max_records 10 -> None)" in line


def test_a_changed_planning_flag_is_refused_by_name_before_the_manifest_check(
    tmp_path,
):
    """A changed --observation_budget also changes every planned step, so the
    manifest check would refuse it too -- as a changed stream with no flag
    named. The settings check runs first and names the flag."""

    rows = [_record(step=i, seq_name=f"{i:04d}") for i in range(4)]
    stored = train_cli._checkpoint_settings(_manifest_args(tmp_path / "trained", rows))
    args = _manifest_args(
        tmp_path / "resumed", rows, {"budget": 8}, observation_budget=8
    )
    payload = {"step": 2, "settings": stored, "freeze_mode": "temporal_tracking"}

    with pytest.raises(
        RuntimeError, match="carries observation_budget=48 but this invocation has observation_budget=8"
    ):
        train_cli.check_resume_payload(
            payload, args, plans=_manifest_plans(rows, budget=8)
        )


def test_a_resume_across_manifest_and_pool_mode_or_from_before_the_steps_were_stored(
    tmp_path,
):
    """A checkpoint from before the steps were stored resumes with a warning
    in manifest mode, and silently in pool mode, which has no manifest to
    check. Switching between the modes is refused."""

    rows = [_record(step=i, seq_name=f"{i:04d}") for i in range(3)]
    manifest = _manifest_args(tmp_path / "manifest", rows)
    plans = _manifest_plans(rows)
    pool = _loop_args(tmp_path)

    predating = train_cli._checkpoint_settings(manifest)
    del predating["manifest_records"]
    (line,) = train_cli.check_resume_manifest(predating, manifest, step=1, plans=plans)
    assert line.startswith("WARNING --resume checkpoint predates storing the steps")
    assert line.endswith(f"manifest_records={manifest.manifest_records!r}")
    assert train_cli.check_resume_manifest(predating, pool, step=1, plans=plans) == []

    for stored, current in (
        (train_cli._checkpoint_settings(pool), manifest),
        (train_cli._checkpoint_settings(manifest), pool),
    ):
        with pytest.raises(RuntimeError, match="one replays a manifest"):
            train_cli.check_resume_manifest(stored, current, step=1, plans=plans)


def test_a_resumed_run_checks_its_manifest_before_restoring_anything(
    tmp_path, capsys
):
    """Through run_training, from a real checkpoint round trip, with the plans
    run_training replays: an append under an unwrapped run trains on and
    prints its warning before the first step; an append under a wrapped run is
    refused before the model, optimizer or RNG streams are touched, and prints
    nothing."""

    train_cli._STOP_REQUESTED.clear()
    rows = [_record(step=i, seq_name=f"{i:04d}") for i in range(4)]
    grown = [*rows, _record(step=4, seq_name="0004")]

    def checkpoint(step):
        model = _toy_model()
        return str(
            train_cli._write_checkpoint(
                model,
                torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
                torch.amp.GradScaler("cuda", enabled=False),
                [1e-3],
                step=step,
                output_dir=tmp_path / f"saved-{step}",
                args=_manifest_args(tmp_path / f"trained-{step}", rows, num_steps=6),
            )
        )

    def resume(model, path, name):
        train_cli.run_training(
            model=model,
            optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            plans=_manifest_plans(grown),
            args=_manifest_args(tmp_path / name, grown, num_steps=6, resume=path),
            scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
            step_fn=_recording_step([]),
            output_dir=tmp_path / f"out-{name}",
        )

    wrapped = checkpoint(5)
    model = _toy_model()
    before = [parameter.detach().clone() for parameter in model.parameters()]
    rng = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="stops at step 5, past the 4 steps"):
        resume(model, wrapped, "wrapped")
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert torch.equal(rng, torch.get_rng_state())
    assert "WARNING" not in capsys.readouterr().err

    resume(_toy_model(), checkpoint(4), "unwrapped")
    assert "WARNING the manifest rows this run reads have changed since the checkpoint" in (
        capsys.readouterr().err
    )


def _base_directory(path, *, weights=b"weights" * 1000, config='{"freeze": "none"}'):
    path.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(weights)
    if config is not None:
        (path / "config.json").write_text(config)
    return path


def test_the_base_weights_identity_hashes_what_the_load_reads(tmp_path, monkeypatch):
    """--checkpoint_dir is compared by content: the config and weights files
    Arc.from_pretrained reads from a directory, not the path. A moved copy
    keeps its identity and a file the load never reads changes nothing; a
    changed byte, a changed config or a missing one is another base. A Hub id
    is hashed over the snapshot it resolves to, so it equals the directory
    staged from it; one the Hub cannot resolve, and a directory without the
    weights file, are refused before the load would be."""

    import arc.training.checkpoint as checkpoint_module
    from arc.training.checkpoint import base_weights_identity
    from huggingface_hub.errors import HFValidationError, LocalEntryNotFoundError

    identity = base_weights_identity(_base_directory(tmp_path / "base"))
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", identity)

    moved = _base_directory(tmp_path / "moved" / "copy")
    (moved / "notes.txt").write_text("not read by the load")
    assert base_weights_identity(moved) == identity

    for other in (
        _base_directory(tmp_path / "byte", weights=b"weights" * 999 + b"weightS"),
        _base_directory(tmp_path / "config", config='{"freeze": "temporal_tracking"}'),
        _base_directory(tmp_path / "no_config", config=None),
    ):
        assert base_weights_identity(other) != identity
    # Without a config the weights still decide: two bare bases a byte apart.
    assert base_weights_identity(
        _base_directory(tmp_path / "bare", config=None)
    ) != base_weights_identity(
        _base_directory(
            tmp_path / "bare_byte", weights=b"weights" * 999 + b"weightS", config=None
        )
    )

    # The whole file, not its first read: a fine-tuned base differs from the
    # released one past the header, so two 17 MiB files apart only in their
    # last byte -- past the 16 MiB read chunk -- are two bases.
    zeros = b"\0" * (17 << 20)
    assert base_weights_identity(
        _base_directory(tmp_path / "large", weights=zeros)
    ) != base_weights_identity(
        _base_directory(tmp_path / "large_tail", weights=zeros[:-1] + b"\1")
    )

    asked = []

    def snapshot(repo_id, *, allow_patterns):
        asked.append((repo_id, sorted(allow_patterns)))
        return str(moved)

    monkeypatch.setattr(checkpoint_module, "snapshot_download", snapshot)
    assert base_weights_identity("org/released-4rc") == identity
    assert asked == [("org/released-4rc", ["config.json", "model.safetensors"])]
    for error in (
        LocalEntryNotFoundError("offline, and the snapshot is not cached"),
        HFValidationError("Repo id must be in the form 'repo_name'"),
        # A transport error is not an OSError under every client version.
        RuntimeError("the Hub client's transport failed"),
    ):

        def unresolved(repo_id, *, allow_patterns, error=error):
            raise error

        monkeypatch.setattr(checkpoint_module, "snapshot_download", unresolved)
        with pytest.raises(FileNotFoundError, match="the Hub cannot resolve it"):
            base_weights_identity("org/missing")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError, match="holds no model.safetensors"):
        base_weights_identity(tmp_path / "empty")


def test_a_hub_repo_without_safetensors_is_hashed_over_its_pickled_weights(
    tmp_path, monkeypatch
):
    """The Hub mixin falls back to pytorch_model.bin for a Hub id whose repo
    ships no model.safetensors -- never for a directory -- so the identity does
    too: the pickled weights are fetched only when the safetensors file is
    missing, and a repo with neither is refused like a directory without
    weights."""

    import hashlib

    import arc.training.checkpoint as checkpoint_module
    from arc.training.checkpoint import base_weights_identity

    def hub(name, files, *, cached=()):
        """A Hub repo holding ``files``: each call copies the requested
        patterns' files into one snapshot directory, as snapshot_download
        does, and the requested patterns are recorded. ``cached`` files are
        in the snapshot already, as an earlier full download leaves them."""

        snapshot = tmp_path / name
        snapshot.mkdir()
        for cached_name in cached:
            (snapshot / cached_name).write_bytes(files[cached_name])
        asked = []

        def download(repo_id, *, allow_patterns):
            asked.append(sorted(allow_patterns))
            for pattern in allow_patterns:
                if pattern in files:
                    (snapshot / pattern).write_bytes(files[pattern])
            return str(snapshot)

        monkeypatch.setattr(checkpoint_module, "snapshot_download", download)
        return asked

    asked = hub("bin_only", {"config.json": b"{}", "pytorch_model.bin": b"pickled"})
    expected = hashlib.sha256()
    for name, data in (("config.json", b"{}"), ("pytorch_model.bin", b"pickled")):
        expected.update(f"{name}\0{len(data)}\0".encode() + data)
    assert base_weights_identity("org/bin-only") == f"sha256:{expected.hexdigest()}"
    assert asked == [["config.json", "model.safetensors"], ["pytorch_model.bin"]]

    # A repo with both is the safetensors file's, as the load reads it, even
    # when an earlier full download left the pickled copy in the snapshot.
    both = {"model.safetensors": b"weights", "pytorch_model.bin": b"pickled"}
    asked = hub("both", both, cached=["pytorch_model.bin"])
    unpickled = base_weights_identity("org/both")
    assert asked == [["config.json", "model.safetensors"]]
    assert unpickled == base_weights_identity(
        _base_directory(tmp_path / "staged", weights=b"weights", config=None)
    )

    hub("neither", {"config.json": b"{}"})
    with pytest.raises(
        FileNotFoundError, match="holds no model.safetensors or pytorch_model.bin"
    ):
        base_weights_identity("org/neither")

    directory = tmp_path / "pickled_directory"
    directory.mkdir()
    (directory / "pytorch_model.bin").write_bytes(b"pickled")
    with pytest.raises(FileNotFoundError, match="holds no model.safetensors, the"):
        base_weights_identity(directory)


@pytest.mark.parametrize("owner", [True, False], ids=["rank0", "rank1"])
def test_main_hashes_the_base_weights_before_loading_them(
    tmp_path, monkeypatch, capsys, owner
):
    """The hash is what _checkpoint_settings stores and run_summary.json
    records, and main() is the only place that sets it -- from the same
    --checkpoint_dir the load reads, before that load. Executed up to the
    load, which is stubbed to stop the run; the signal handlers are stubbed
    and the seeding is undone afterwards. The line naming the hash is a
    run-level line, so rank 0 prints it and no other rank does."""

    import random

    from test_manifest_plan import _write_manifest

    manifest = _write_manifest(tmp_path / "manifest.jsonl", [_record(step=0)])
    base = _base_directory(tmp_path / "base")
    hashed = []
    identity = train_cli.base_weights_identity

    def hash_base(checkpoint_dir):
        hashed.append(checkpoint_dir)
        return identity(checkpoint_dir)

    loads = []

    def load(checkpoint_dir, *args, **kwargs):
        loads.append((checkpoint_dir, list(hashed)))
        raise _ModelLoad

    _stub_mvtracker(monkeypatch, scenes=["0000"])
    monkeypatch.setattr(train_cli, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(train_cli, "is_main_process", lambda: owner)
    monkeypatch.setattr(train_cli, "base_weights_identity", hash_base)
    monkeypatch.setattr(train_cli.Arc, "from_pretrained", load)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--manifest", str(manifest),
            "--checkpoint_dir", str(base),
            "--output_dir", str(tmp_path / "out"),
        ],
    )

    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        with pytest.raises(_ModelLoad):
            train_cli.main()
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])

    # Hashed once, from the path the load then read, before that load.
    assert loads == [(str(base), [str(base)])]
    printed = f"base_weights={identity(base)} ({base})"
    assert (printed in capsys.readouterr().out) is owner


# ------------------------------------------------- time-index embedding seed ---
#
# The trainer trained a zero-filled table for a full run: the constructor
# zero-fills it, the released checkpoint carries no key to overwrite it, and the
# lookup is additive, so every index contributed nothing and the index-reversal
# readout measured only backward nondeterminism.  main() is .to("cuda")-gated, so
# these drive seed_time_index_embedding directly -- that seam existing is the
# point, since an inline block in main() is what the CPU suite could not reach.


def _seedable_model(*, zero_filled=True, max_time_indices=7):
    """A duck-typed stand-in for a freshly built Arc, on CPU.

    seed_time_index_embedding reads only ``consumed_legacy_missing_keys`` and
    ``backbone.pretrained``, so the real encoder is needed but the rest of Arc is
    not -- and neither is a checkpoint or a GPU.  ``zero_filled`` picks which
    provenance the loader reported: True is the released checkpoint (the key was
    missing and got zeros), False is a checkpoint that already carried a table.
    """

    from test_time_indexing import _configured_time_transformer

    return SimpleNamespace(
        backbone=SimpleNamespace(
            pretrained=_configured_time_transformer(max_time_indices)
        ),
        consumed_legacy_missing_keys=(
            frozenset({Arc.TIME_EMBEDDING_KEY}) if zero_filled else frozenset()
        ),
    )


def test_the_default_flags_seed_the_table_orthogonally_at_scale(tmp_path):
    """An unflagged run must leave step 0 with distinguishable indices.

    This is the regression: with the table at zeros the whole temporal mechanism
    is a no-op that nothing downstream reports, because the gradient guard sees a
    live gradient on a zero row just the same.
    """

    model = _seedable_model()
    encoder = model.backbone.pretrained
    assert torch.count_nonzero(encoder.time_index_embedding.weight) == 0

    assert train_cli.seed_time_index_embedding(model, _loop_args(tmp_path)) is True

    weight = encoder.time_index_embedding.weight
    assert torch.count_nonzero(weight) > 0
    # Calibrated to this checkpoint's own time token, not an absolute constant.
    expected_row_norm = 0.3 * encoder.time_token.detach().float().norm()
    torch.testing.assert_close(
        weight.norm(dim=1),
        expected_row_norm.expand(7),
        atol=1e-5,
        rtol=1e-5,
    )
    gram = weight @ weight.T
    off_diagonal = gram - torch.diag(torch.diagonal(gram))
    assert off_diagonal.abs().max() < 1e-4
    assert weight.requires_grad


def test_the_seed_is_reproducible_from_the_run_seed_alone(tmp_path):
    """Two invocations at one --seed must place the same rows.

    And the global stream must be untouched: the loop's per-step determinism and
    the RNG capture/restore across a resume both assume this call consumes
    nothing from it.
    """

    # Built first: constructing the encoder draws from the global stream, and
    # the claim under test is about the seeding call alone.
    first = _seedable_model()
    torch.manual_seed(1234)
    undisturbed = torch.rand(4)

    torch.manual_seed(1234)
    train_cli.seed_time_index_embedding(first, _loop_args(tmp_path, seed=7))
    assert torch.equal(torch.rand(4), undisturbed)

    second = _seedable_model()
    with torch.no_grad():
        second.backbone.pretrained.time_token.copy_(
            first.backbone.pretrained.time_token
        )
    train_cli.seed_time_index_embedding(second, _loop_args(tmp_path, seed=7))
    assert torch.equal(
        second.backbone.pretrained.time_index_embedding.weight.detach(),
        first.backbone.pretrained.time_index_embedding.weight.detach(),
    )

    third = _seedable_model()
    with torch.no_grad():
        third.backbone.pretrained.time_token.copy_(first.backbone.pretrained.time_token)
    train_cli.seed_time_index_embedding(third, _loop_args(tmp_path, seed=8))
    assert not torch.equal(
        third.backbone.pretrained.time_index_embedding.weight.detach(),
        first.backbone.pretrained.time_index_embedding.weight.detach(),
    )


def test_the_zeros_init_keeps_the_constructor_state(tmp_path):
    """The escape hatch has to actually opt out, not merely rename the init."""

    model = _seedable_model()
    assert train_cli.seed_time_index_embedding(
        model, _loop_args(tmp_path, time_embedding_init="zeros")
    ) is False
    assert torch.count_nonzero(
        model.backbone.pretrained.time_index_embedding.weight
    ) == 0


def test_seeding_a_checkpoint_loaded_table_is_refused(tmp_path):
    """Overwriting a trained table would discard a finetune without saying so.

    The provenance comes from the loader, not from a flag: a table absent from
    the checkpoint is recorded in consumed_legacy_missing_keys, and its absence
    from that set means the weights came from the file.
    """

    model = _seedable_model(zero_filled=False)
    with pytest.raises(RuntimeError, match="loaded from the checkpoint"):
        train_cli.seed_time_index_embedding(model, _loop_args(tmp_path))

    # Named in the message, because it is the only way to proceed.
    train_cli.seed_time_index_embedding(
        model, _loop_args(tmp_path, time_embedding_init="zeros")
    )


def test_a_resume_is_never_re_seeded(tmp_path):
    """--resume restores a trained table; re-seeding it would discard the run.

    Not merely harmless-because-overwritten: run_training refuses a mismatched
    resume *before* restoring any state, on the promise that the model is still
    exactly as built, so a seed applied here would survive a refusal it was
    supposed to be rolled back by.
    """

    model = _seedable_model()
    assert train_cli.seed_time_index_embedding(
        model, _loop_args(tmp_path, resume=str(tmp_path / "train_state.pt"))
    ) is False
    assert torch.count_nonzero(
        model.backbone.pretrained.time_index_embedding.weight
    ) == 0

    # The resume short-circuits before the provenance guard, so a resume whose
    # table came from a checkpoint does not trip the loaded-table refusal either.
    loaded = _seedable_model(zero_filled=False)
    assert train_cli.seed_time_index_embedding(
        loaded, _loop_args(tmp_path, resume=str(tmp_path / "train_state.pt"))
    ) is False


def test_a_resume_that_changes_the_time_embedding_init_is_refused(tmp_path):
    """The only thing tying a restored table to the run that trained it.

    seed_time_index_embedding deliberately does not re-seed on a resume, so
    nothing else compares the init the stream started from against the one this
    invocation declares.
    """

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    assert stored["time_embedding_init"] == "orthogonal"
    assert stored["time_embedding_init_scale"] == 0.3

    with pytest.raises(RuntimeError) as excinfo:
        train_cli.check_resume_settings(
            stored, _loop_args(tmp_path, time_embedding_init="zeros")
        )
    assert "'orthogonal'" in str(excinfo.value)
    assert "'zeros'" in str(excinfo.value)

    with pytest.raises(RuntimeError, match="time_embedding_init_scale"):
        train_cli.check_resume_settings(
            stored, _loop_args(tmp_path, time_embedding_init_scale=0.2)
        )

    # Unchanged flags continue, which is what a requeue-resume runs with.
    train_cli.check_resume_settings(stored, _loop_args(tmp_path))

    # And the refused tier still rejects a checkpoint that predates the key.
    partial = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del partial["time_embedding_init"]
    with pytest.raises(RuntimeError, match="time_embedding_init"):
        train_cli.check_resume_settings(partial, _loop_args(tmp_path))


def test_main_seeds_the_table_between_the_freeze_and_the_optimizer():
    """Every test above passes on a main() that never calls the seeder.

    Which is exactly what shipped: reinitialize_time_index_embedding existed and
    was tested, but nothing in the trainer called it, so the multi-scene
    trainer ran a full job on a zero table. Inspected rather than executed
    because main() cannot run without a GPU and a checkpoint -- the same reason
    nothing covered the gap in the first place.
    """

    main_def = next(
        node
        for node in ast.walk(ast.parse(Path(train_cli.__file__).read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    ordered = ("set_freeze", "seed_time_index_embedding", "build_optimizer")
    found = {name: [] for name in ordered}
    for node in ast.walk(main_def):
        if not isinstance(node, ast.Call):
            continue
        name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
        if name in found:
            found[name].append(node.lineno)

    for name in ordered:
        assert len(found[name]) == 1, f"expected exactly one {name} call in main()"

    # The order is the contract: after set_freeze so the table is the one the
    # freeze mode will train, and before build_optimizer, which selects the
    # embedding into its own --embedding_lr group.
    assert [found[name][0] for name in ordered] == sorted(
        found[name][0] for name in ordered
    )


def test_main_records_the_rates_the_run_trained_under():
    """run_summary.json's learning_rates are the base rates run_training
    trained under -- the checkpoint's on a resume -- named as build_optimizer
    names them, not the flags' rates main printed before the resume replaced
    them. Inspected rather than executed, like the seeding test above: main()
    cannot run without a GPU. The two halves it joins are tested executed:
    run_training's result in the resume test, the naming in test_runtime."""

    summary = _main_summary_literal()
    entries = {
        key.value: value
        for key, value in zip(summary.keys, summary.values)
        if isinstance(key, ast.Constant)
    }
    assert ast.unparse(entries["learning_rates"]) == (
        "learning_rates_in_effect(learning_rates, result['base_learning_rates'])"
    )


def _main_summary_literal() -> ast.Dict:
    """main()'s run_summary.json dict literal, the file's only writer."""

    main_def = next(
        node
        for node in ast.walk(ast.parse(Path(train_cli.__file__).read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    (summary,) = [
        node.value
        for node in ast.walk(main_def)
        if isinstance(node, ast.Assign)
        and any(getattr(target, "id", None) == "summary" for target in node.targets)
        and isinstance(node.value, ast.Dict)
    ]
    return summary


def test_run_summary_json_keeps_its_keys_in_order(tmp_path):
    """run_summary.json's key list, pinned as metrics.json's is. main() cannot
    run on CPU, so its literal is read instead: the constant keys in order, each
    conditional splat with its condition and keys, and the two helper splats,
    whose own keys must not collide with the literal's -- a colliding key keeps
    its first position and takes the later value, silently."""

    summary = _main_summary_literal()
    entries = []
    for key, value in zip(summary.keys, summary.values):
        if key is not None:
            entries.append(key.value)
        elif isinstance(value, ast.Call):
            entries.append(f"**{ast.unparse(value.func)}")
        else:
            assert isinstance(value, ast.IfExp), ast.unparse(value)
            assert isinstance(value.orelse, ast.Dict) and not value.orelse.keys
            entries.append((ast.unparse(value.test), [entry.value for entry in value.body.keys]))
    assert entries == [
        "**_plan_summary", "start_step", "completed_steps", "resumed_from", "interrupted_by",
        "scene_cache", "scene_load_skips",
        ("'scene_load_skips_by_pool' in result", ["scene_load_skips_by_pool"]),
        "unsupervisable_steps", "eligibility_totals", "realized_anchor_counts",
        "confidence_dropped_totals", "velocity_term_totals", "evaluations",
        "trainable_tensor_count", "trainable_parameter_count", "learning_rates",
        "kubric_max_depth", "manifest", "manifest_records", "checkpoint_dir",
        "base_weights", "dataset_name", "size", "min_shared_queries",
        "val_scenes_file", "val_data_root", "eval_every", "huber_delta_m",
        "grad_clip", "num_steps", "warmup_steps", "seed", "freeze_mode", "precision",
        "gpu_name", "peak_gpu_memory_bytes",
        ("args.world_size > 1", ["collective_timeout_minutes", "replicas_identical", "replica_checks"]),
        "**_gate_verdicts",
    ]

    # The identities are the values the checkpoint stores, not a path.
    values = {
        key.value: ast.unparse(value)
        for key, value in zip(summary.keys, summary.values)
        if key is not None
    }
    assert values["base_weights"] == "args.base_weights"
    assert values["manifest_records"] == "args.manifest_records"
    assert values["min_shared_queries"] == "args.min_shared_queries"

    gates = train_cli._gate_verdicts(
        {"interrupted_by": None, "completed_steps": 1, "target_steps": 1}
    )
    assert list(gates) == ["gates", "gates_evaluated", "gates_passed"]
    tally = SimpleNamespace(
        planned=[], skipped=[], skip_counts={}, considered=0, threshold_skip_fraction=0.0
    )
    planned = train_cli._plan_summary(tally, _validator_args(tmp_path, manifest="m.jsonl"))
    literal = {
        name
        for entry in entries
        if not (isinstance(entry, str) and entry.startswith("**"))
        for name in ([entry] if isinstance(entry, str) else entry[1])
    }
    assert not literal & set(planned)
    assert not literal & set(gates)
    assert not set(planned) & set(gates)


def test_the_trainer_wires_the_geometry_flags_to_freeze_assert_and_loader():
    """The fed-but-frozen pin, inspected rather than executed.

    The seeding test above records the shipped precedent: a helper with no
    caller in the trainer let it run a full job on a zero table. The
    identical class here: a trainer that wires the loader but not the freeze
    runs a control arm that records depth_input=true, and no gradient guard
    can see it -- frozen parameters receive no gradient. So every set_freeze,
    assert_trainable_parameter_set and loader-construction call in the
    trainer must read the same args attributes.
    """

    def flag_reads(call):
        pairs = set()
        for keyword in call.keywords:
            value = keyword.value
            candidates = [value]
            if isinstance(value, ast.IfExp):
                # A conditional keyword (x if args.depth_input else None)
                # carries the flag in its test.
                candidates.append(value.test)
            for node in candidates:
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id == "args"
                    and node.attr in ("depth_input", "camera_input")
                ):
                    pairs.add((keyword.arg, node.attr))
        return pairs

    found = {}
    for node in ast.walk(ast.parse(Path(train_cli.__file__).read_text())):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            found.setdefault(name, []).append(node)

    both = {("depth_input", "depth_input"), ("camera_input", "camera_input")}
    for name in ("set_freeze", "assert_trainable_parameter_set"):
        assert found.get(name), f"trainer has no {name} call"
        for call in found[name]:
            assert both <= flag_reads(call), name
    loader_pairs = {
        ("input_depth", "depth_input"),
        ("input_camera_vectors", "camera_input"),
    }
    # Both training loaders: the extra pool's clips must be built with the
    # same geometry inputs as the Kubric scenes they are mixed with.
    for loader in ("MVTrackerSceneProvider", "DumpClipSceneProvider"):
        assert found.get(loader), f"trainer has no {loader} call"
        for call in found[loader]:
            assert loader_pairs <= flag_reads(call), loader


def test_the_trainer_wires_the_refinement_flags_to_freeze_assert_step_and_eval():
    """The fed-but-frozen pin for the refiner, inspected rather than executed
    (test_the_trainer_wires_the_geometry_flags_to_freeze_assert_and_loader is
    the precedent; main() is .to("cuda") unconditionally). A driver that
    threads refine_iters into the step but not refine=args.refine_iters > 1
    into set_freeze runs K iterations through a FROZEN zero-init refiner --
    bit-identical to K=1, reported as a refinement arm; one that unfreezes it
    but leaves refine_iters off evaluate_held_out scores a K-iteration model
    at one iteration; one that drops refine_gamma from the step trains at the
    default whatever the flag says. Every such call in the trainer must read
    the args attribute, and the freeze predicate must be exactly
    `args.refine_iters > 1` so the two call sites cannot disagree."""

    calls = {}
    for node in ast.walk(ast.parse(Path(train_cli.__file__).read_text())):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            calls.setdefault(name, []).append(node)

    def keyword(call, name):
        return next((item.value for item in call.keywords if item.arg == name), None)

    def reads_args(node, attribute):
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "args"
            and node.attr == attribute
        )

    def is_refine_predicate(node):
        return (
            isinstance(node, ast.Compare)
            and reads_args(node.left, "refine_iters")
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.Gt)
            and len(node.comparators) == 1
            and isinstance(node.comparators[0], ast.Constant)
            and type(node.comparators[0].value) is int
            and node.comparators[0].value == 1
        )

    for name in ("set_freeze", "assert_trainable_parameter_set"):
        assert calls.get(name), f"trainer has no {name} call"
        for call in calls[name]:
            assert is_refine_predicate(keyword(call, "refine")), name
    assert calls.get("step_fn"), "run_training has no step_fn call"
    for call in calls["step_fn"]:
        assert reads_args(keyword(call, "refine_iters"), "refine_iters")
        assert reads_args(keyword(call, "refine_gamma"), "refine_gamma")
    assert calls.get("evaluate_held_out"), "run_training has no evaluate_held_out call"
    for call in calls["evaluate_held_out"]:
        assert reads_args(keyword(call, "refine_iters"), "refine_iters")


def test_the_trainer_wires_the_visual_dump_flags_into_the_eval():
    """Inspected rather than executed, as the refinement pin above is. A loop
    that resolved --eval_visual_scenes but handed the eval a constant, or read
    the stride off anything but its own flag, would dump the wrong scenes or
    at the wrong density while every flag-off test passed. The eval call must
    pass the stride flag itself and the scene set and run identity the
    preflight resolved, and the resolution must read the scene flag."""

    tree = ast.parse(Path(train_cli.__file__).read_text())
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
            calls.setdefault(name, []).append(node)

    def keyword(call, name):
        return next((item.value for item in call.keywords if item.arg == name), None)

    def reads_args(node, attribute):
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "args"
            and node.attr == attribute
        )

    assert calls.get("evaluate_held_out"), "run_training has no evaluate_held_out call"
    for call in calls["evaluate_held_out"]:
        assert reads_args(keyword(call, "visual_stride"), "eval_visual_stride")
        for name in ("visual_scenes", "run_identity"):
            value = keyword(call, name)
            assert isinstance(value, ast.Name) and value.id == name, name
    assert len(calls.get("_resolve_visual_scenes", [])) == 1
    assert reads_args(calls["_resolve_visual_scenes"][0].args[0], "eval_visual_scenes")
    bound = {
        target.id: node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
        and target.id in ("visual_scenes", "run_identity")
    }
    assert getattr(bound["visual_scenes"].func, "id", None) == "_resolve_visual_scenes"
    assert isinstance(bound["run_identity"], ast.IfExp)


def test_the_refinement_flags_default_to_one_iteration_at_mvtrackers_gamma():
    """One iteration is exactly today's step; 0.8 is MVTracker's gamma
    (configs/train.yaml:38, sequence_loss_3d's default at losses.py:49) and
    the value _RESUME_SETTINGS_ABSENT_DEFAULTS resolves a pre-flag checkpoint
    to. Both keys must sit in the refused tier for that map to be read at
    all; test_every_absent_default_is_the_parsers_own_default then checks the
    agreement itself."""

    args = train_cli.build_arg_parser().parse_args(["--manifest", "m.jsonl"])
    assert args.refine_iters == 1 and type(args.refine_iters) is int
    assert args.refine_gamma == train_cli.DEFAULT_REFINE_GAMMA == 0.8
    assert isinstance(args.refine_gamma, float)
    assert train_cli._RESUME_SETTINGS_ABSENT_DEFAULTS["refine_iters"] == 1
    assert (
        train_cli._RESUME_SETTINGS_ABSENT_DEFAULTS["refine_gamma"]
        == train_cli.DEFAULT_REFINE_GAMMA
    )
    assert "refine_iters" in train_cli._RESUME_SETTINGS_REFUSED
    assert "refine_gamma" in train_cli._RESUME_SETTINGS_REFUSED
    assert "refine_iters" not in train_cli._RESUME_SETTINGS_WARNED
    assert "refine_gamma" not in train_cli._RESUME_SETTINGS_WARNED

    override = train_cli.build_arg_parser().parse_args(
        ["--manifest", "m.jsonl", "--refine_iters", "4", "--refine_gamma", "0.5"]
    )
    assert (override.refine_iters, override.refine_gamma) == (4, 0.5)


def test_the_init_flags_default_to_the_swept_band_and_reach_the_artifacts():
    """The default is deliberately 0.3, not the retired one-scene driver's 0.1."""

    args = train_cli.build_arg_parser().parse_args(["--manifest", "m.jsonl"])
    assert args.time_embedding_init == "orthogonal"
    assert args.time_embedding_init_scale == 0.3
    assert isinstance(args.time_embedding_init_scale, float)

    override = train_cli.build_arg_parser().parse_args(
        ["--manifest", "m.jsonl", "--time_embedding_init", "zeros"]
    )
    assert override.time_embedding_init == "zeros"


def test_the_init_is_recorded_in_the_plan_summary_settings(tmp_path):
    """run_summary.json's settings come from _plan_summary, not the checkpoint.

    Without this an archived summary cannot say whether its readout was
    structural -- which is exactly the question job 19852617 left open.
    """

    args = _validator_args(tmp_path, manifest="m.jsonl")
    tally = SimpleNamespace(planned=[], skipped=[], skip_counts={}, considered=0,
                            threshold_skip_fraction=0.0)
    settings = train_cli._plan_summary(tally, args)["settings"]

    assert settings["time_embedding_init"] == "orthogonal"
    assert settings["time_embedding_init_scale"] == 0.3


def test_the_validator_rejects_an_unusable_init_scale_or_rate(tmp_path):
    """Parse time, before a cluster node burns a full model load on the flag."""

    for bad in (0, -0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="time_embedding_init_scale"):
            train_cli._validate_args(
                _validator_args(tmp_path, time_embedding_init_scale=bad)
            )

    # --embedding_lr 0 reproduces the same structurally zero readout by a
    # different route: the table stays at its init and nothing raises.
    for bad in (0, -1e-5, float("nan")):
        with pytest.raises(ValueError, match="embedding_lr"):
            train_cli._validate_args(_validator_args(tmp_path, embedding_lr=bad))
        with pytest.raises(ValueError, match="encoder_lr"):
            train_cli._validate_args(_validator_args(tmp_path, encoder_lr=bad))

    # None is the parser default and means "follow --lr"; it must stay allowed.
    train_cli._validate_args(
        _validator_args(tmp_path, embedding_lr=None, encoder_lr=None)
    )
    train_cli._validate_args(
        _validator_args(tmp_path, embedding_lr=2e-5, encoder_lr=3e-6)
    )


@pytest.mark.parametrize("flag", ["lr", "grad_clip"])
@pytest.mark.parametrize("bad", [0.0, -1e-5, float("nan"), float("inf")])
def test_the_validator_rejects_an_unusable_rate_or_clip(tmp_path, flag, bad):
    """AdamW checks only its own default rate, never a group's, and
    clip_grad_norm_ takes any threshold: at 0 a run trains nothing, below 0 it
    ascends (the clip flips every gradient's sign), and NaN passes the
    finite-gradient guard before it poisons the step. inf would silently mean
    "no clip"; the flag says "largest norm", so it is refused with the rest."""

    with pytest.raises(ValueError, match=re.escape(f"--{flag} must be finite and positive")):
        train_cli._validate_args(_validator_args(tmp_path, **{flag: bad}))
    train_cli._validate_args(_validator_args(tmp_path, **{flag: 0.5}))


_NAN, _INF = float("nan"), float("inf")


@pytest.mark.parametrize(
    "overrides, message",
    [
        *[({"huber_delta_m": v}, "--huber_delta_m must be finite and positive") for v in (0.0, -0.05, _NAN, _INF)],
        *[({"min_lr_scale": v}, "--min_lr_scale must be in [0, 1]") for v in (-0.1, 1.5, _NAN)],
        *[({"num_steps": v}, "--num_steps must be at least 1") for v in (0, -1)],
        ({"warmup_steps": -1, "grad_accum": 8}, "--warmup_steps must be non-negative"),
        *[({"max_device_fraction": v}, "--max_device_fraction must be in (0, 1]") for v in (0.0, -0.5, 1.5, _NAN)],
        *[({"max_scene_skip_fraction": v}, "--max_scene_skip_fraction must be in [0, 1]") for v in (-0.1, 1.5, _NAN)],
        *[({"max_consecutive_scene_skips": v}, "--max_consecutive_scene_skips must be at least 1") for v in (0, -3)],
        ({"scene_cache": 0}, "--scene_cache must be at least 1"),
        ({"min_shared_queries": -1}, "--min_shared_queries must be non-negative"),
        ({"eval_every": -500}, "--eval_every must be non-negative"),
        ({"save_every": -1000}, "--save_every must be non-negative"),
        *[({"seed": v}, "is outside [0, 2**32 - 1]") for v in (-1, 2**32)],
        ({"size": 0}, "--size must be positive, got 0"),
        ({"size": 256}, "--size 256 crops a square frame to 256 x 256"),
        ({"size": 518}, "--size 518: The square-image crop is not integral"),
        ({"size": 100}, "--size 100 crops a square frame to 100 x 100"),
        ({"size": 1}, "--size 1 crops a square frame to 0 x 0"),
        *[({"kubric_max_depth": v}, "--kubric_max_depth must be finite and positive") for v in (0.0, -1.0, _NAN, _INF)],
        *[({"val_cameras": v}, "--val_cameras must be distinct non-negative") for v in ([0, 0, 1, 2], [-1, 0, 1, 2])],
        ({"val_seq_len": 0}, "--val_seq_len must be at least 1"),
        ({"max_time_indices": 1537}, "--max_time_indices 1537 is more rows than the 1536"),
    ],
)
def test_the_validator_refuses_by_flag_name_what_used_to_fail_late(
    tmp_path, overrides, message
):
    """Each of these failed late or never. Most failed after the
    1.5B-parameter load: at the first loss, the first loop iteration, the scene
    cache, the table's seeding, the held-out preflight or the first failed
    scene load. A bad --seed failed just before it, as numpy's traceback, and a
    non-positive --num_steps under --warmup_steps' name unless the warmup was
    negative. Some never failed: a NaN headroom fraction switches that guard
    off, a negative cadence acts as its absolute value, a zero-step manifest
    run passes every gate it reports. Now each is refused at parse time, by its
    own flag name."""

    with pytest.raises(ValueError, match=re.escape(message)):
        train_cli._validate_args(_validator_args(tmp_path, **overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"max_device_fraction": 1.0},
        {"num_steps": 1, "warmup_steps": 0},
        {"max_consecutive_scene_skips": 1},
        {"max_scene_skip_fraction": 0.0},
        {"max_scene_skip_fraction": 1.0},
        {"eval_every": 0},
        {"save_every": 0},
        {"warmup_steps": 0},
        {"min_shared_queries": 0},
        {"min_lr_scale": 1.0},
        {"seed": 2**32 - 1},
        {"size": 56},
        {"size": 448},
        {"kubric_max_depth": 1000.0},
        {"max_time_indices": 1536},
        {"max_time_indices": 4000, "time_embedding_init": "zeros"},
    ],
)
def test_the_validator_keeps_every_boundary_a_run_uses(tmp_path, overrides):
    """The values the new checks must not refuse: 4I4's --max_device_fraction 1
    (the guard off), the documented 0s of the cadences and of the skip fraction,
    the smallest and largest seeds, sizes whose square crop is whole patches
    (56 is the clip-set test's), and a table wider than the encoder under the
    zeros init, which seeds nothing."""

    train_cli._validate_args(_validator_args(tmp_path, **overrides))


def test_a_held_out_window_longer_than_the_loaders_clip_is_refused(tmp_path):
    """MVTracker's Kubric loader gives a held-out scene 24 frames, so a longer
    --val_seq_len dies at the preflight once the window reaches frame 24, and
    otherwise records a length no scene has."""

    held_out = {"val_scenes_file": "val.json", "val_data_root": str(tmp_path)}
    with pytest.raises(ValueError, match=re.escape("--val_seq_len 25 exceeds the 24 frames")):
        train_cli._validate_args(_validator_args(tmp_path, **held_out, val_seq_len=25))
    train_cli._validate_args(_validator_args(tmp_path, **held_out, val_seq_len=24))
    # Without a --val_scenes_file set there is no such clip to bound it.
    train_cli._validate_args(_validator_args(tmp_path, val_seq_len=25))
    # A benchmark clip set replaces the Kubric scenes: it bounds the length by
    # its own clips and reads only the cameras' count, so neither the 24-frame
    # cap nor the camera-id check applies beside it -- the shape of 4I4's
    # eval-only benchmark resume, which passes both sets.
    benchmark = {**held_out, "eval_benchmark_clips": "/clips", "eval_every": 1}
    train_cli._validate_args(_validator_args(tmp_path, **benchmark, val_seq_len=25))
    train_cli._validate_args(
        _validator_args(tmp_path, **benchmark, val_cameras=[0, 0, 1, 2])
    )


def test_a_training_run_refuses_a_missing_resume_or_held_out_root_before_the_load(tmp_path):
    """The trainer state is first read by the resume check, the held-out root
    by the pool scan, both before the model load, where a missing path would end
    in a traceback. So main() checks both first -- the root only where it is
    read: not when a benchmark replaces the list, and not at --eval_every 0.
    Not at parse time: a --plan_only pass loads no model and reads neither."""

    def paths(resume=None, root=None, **held_out):
        return SimpleNamespace(
            resume=resume,
            # A directory no run has used: the used-directory refusal is
            # test_main_refuses_a_bad_training_path_before_the_model_loads's.
            output_dir=str(tmp_path / "out"),
            val_data_root=root,
            **{
                "val_scenes_file": "val.json" if root is not None else None,
                "eval_benchmark_clips": None,
                "eval_every": 500,
                **held_out,
            },
        )

    train_cli._check_training_paths(paths())
    (tmp_path / "train_state.pt").write_bytes(b"")
    (tmp_path / "val").mkdir()
    # Missing, or the wrong kind: the run directory for its train_state.pt,
    # a file for the directory the held-out scenes sit under.
    for resume in (tmp_path / "missing.pt", tmp_path / "val"):
        with pytest.raises(ValueError, match="is not a file"):
            train_cli._check_training_paths(paths(resume=str(resume)))
    for root in (tmp_path / "missing", tmp_path / "train_state.pt"):
        with pytest.raises(ValueError, match="is not a directory"):
            train_cli._check_training_paths(paths(root=str(root)))
        # Read by nothing: a benchmark replaces the list, or no eval runs.
        train_cli._check_training_paths(paths(root=str(root), eval_benchmark_clips="/clips"))
        train_cli._check_training_paths(paths(root=str(root), eval_every=0))
    train_cli._check_training_paths(
        paths(resume=str(tmp_path / "train_state.pt"), root=str(tmp_path / "val"))
    )

    main_def = next(
        node
        for node in ast.walk(ast.parse(Path(train_cli.__file__).read_text()))
        if isinstance(node, ast.FunctionDef) and node.name == "main"
    )
    (check,) = [
        node
        for node in ast.walk(main_def)
        if isinstance(node, ast.Call) and ast.unparse(node) == "_check_training_paths(args)"
    ]
    (plan_only,) = [
        node
        for node in ast.walk(main_def)
        if isinstance(node, ast.If) and ast.unparse(node.test) == "args.plan_only"
    ]
    (load,) = [
        node
        for node in ast.walk(main_def)
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "Arc.from_pretrained"
    ]
    # After the whole plan-only branch, not inside it ahead of its return.
    assert plan_only.end_lineno < check.lineno < load.lineno


@pytest.mark.parametrize(
    "case, message",
    [
        ("resume", "is not a file"),
        ("val_data_root", "is not a directory"),
        ("checkpoint_dir", "holds no model.safetensors"),
        ("unreadable_weights", "Permission denied"),
        ("used_output_dir", "already holds train_state.pt, another run's resume point"),
        ("used_history", "already holds a history.jsonl from a run that left no checkpoint"),
    ],
)
def test_main_refuses_a_bad_training_path_before_the_model_loads(
    tmp_path, monkeypatch, capsys, case, message
):
    """Executed, not inspected: main() runs on CPU up to the model load, which
    is stubbed to fail the test. A missing --resume, a missing --val_data_root,
    a --checkpoint_dir without the weights file and one whose weights this user
    cannot read each end at the command line with the parser's exit code,
    before any load. So does a run without --resume into an --output_dir that
    holds another run: its train_state.pt, which the run would overwrite at
    its first save (the refusal names the --resume to pass), or the
    history.jsonl of a run that left no checkpoint."""

    from test_manifest_plan import _write_manifest

    manifest = _write_manifest(tmp_path / "manifest.jsonl", [_record(step=0)])
    base = tmp_path / "base"
    base.mkdir()
    if case != "checkpoint_dir":
        (base / "model.safetensors").write_bytes(b"weights")
    if case == "unreadable_weights":
        (base / "model.safetensors").chmod(0)
    (tmp_path / "val.json").write_text(json.dumps(["0000"]))
    extra = {
        "resume": ["--resume", str(tmp_path / "missing.pt")],
        "val_data_root": [
            "--val_scenes_file", str(tmp_path / "val.json"),
            "--val_data_root", str(tmp_path / "missing"),
        ],
        "checkpoint_dir": [],
        "unreadable_weights": [],
        "used_output_dir": [],
        "used_history": [],
    }[case]
    if case == "used_output_dir":
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "train_state.pt").write_bytes(b"another run")
    if case == "used_history":
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "history.jsonl").write_text('{"step": 0}\n')
    monkeypatch.setattr(
        train_cli.Arc,
        "from_pretrained",
        lambda *args, **kwargs: pytest.fail("the model loaded before the refusal"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--manifest", str(manifest),
            "--checkpoint_dir", str(base),
            "--output_dir", str(tmp_path / "out"),
            *extra,
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        train_cli.main()

    assert exit_info.value.code == 2
    error = capsys.readouterr().err
    assert message in error
    if case == "used_output_dir":
        assert f"pass --resume {tmp_path / 'out' / 'train_state.pt'} to continue that run" in error


def test_a_fresh_run_reaches_the_load_in_an_output_dir_without_another_run(
    tmp_path, monkeypatch
):
    """What the used-directory refusal leaves alone: a directory holding only
    what a plan pass writes (plan.json) and an empty history.jsonl reaches the
    model load, and a --resume into its own run's directory, train_state.pt
    and history.jsonl included, passes the path check."""

    import random

    from test_manifest_plan import _write_manifest

    manifest = _write_manifest(tmp_path / "manifest.jsonl", [_record(step=0)])
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    out = tmp_path / "out"
    out.mkdir()
    (out / "plan.json").write_text("{}")
    (out / "history.jsonl").write_text("")
    _stub_mvtracker(monkeypatch, scenes=["0000"])
    monkeypatch.setattr(train_cli, "install_signal_handlers", lambda: None)

    def load(*args, **kwargs):
        raise _ModelLoad

    monkeypatch.setattr(train_cli.Arc, "from_pretrained", load)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--manifest", str(manifest),
            "--checkpoint_dir", str(base),
            "--output_dir", str(out),
        ],
    )
    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        with pytest.raises(_ModelLoad):
            train_cli.main()
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])

    (out / "train_state.pt").write_bytes(b"this run")
    (out / "history.jsonl").write_text('{"step": 0}\n')
    train_cli._check_training_paths(
        SimpleNamespace(
            resume=str(out / "train_state.pt"),
            output_dir=str(out),
            val_scenes_file=None,
            eval_benchmark_clips=None,
            eval_every=500,
            val_data_root=None,
        )
    )


# What MVTracker's loader raises building a pool it cannot read, for the stub
# to raise over a root laid out to match: the int() error of an entry that is
# not a scene number (a split root's kubric-multiview/, a stray directory) or of
# a view folder it cannot number, a scene present both as a directory and as an
# archive, and a damaged archive.
_SPLIT_ROOT_ERROR = "invalid literal for int() with base 10: 'kubric-multiview'"
_DUPLICATE_SCENE_ERROR = "Scene '0001' exists both as a directory and as an archive"
_VIEW_NAME_ERROR = "invalid literal for int() with base 10: '3.bak'"
# The held-out test's cases whose root the stub loader refuses.
_LOADER_REFUSED = ("split_root", "stray_entry", "duplicate_scene", "view_name", "bad_zip")


def _stub_mvtracker(monkeypatch, scenes, *, refused=None, view_counts=None):
    """MVTracker's Kubric loader as main() reaches it before the model load: a
    name parser that refuses by assert, as from_name does, and a pool holding
    ``scenes`` at ``view_counts`` (four views each by default), whose
    constructor raises ``refused[root]`` (an exception) for each root in
    ``refused``, the way MVTracker's does on a pool it cannot read. Returns the
    data_root of every build, in order."""

    import types

    builds = []

    class _Dataset:
        def __init__(self, **kwargs):
            builds.append(kwargs["data_root"])
            if kwargs["data_root"] in (refused or {}):
                raise refused[kwargs["data_root"]]
            self.seq_names = list(scenes)
            self.seq_view_counts = list(view_counts or [4] * len(scenes))

        @staticmethod
        def from_name(name, dataset_root, just_return_kwargs=False):
            prefix = "kubric-multiview-v3"
            assert name == prefix, (
                f"Unparsed part of the dataset name: {name.replace(prefix, '', 1)}"
            )
            return {}

    module = types.ModuleType("mvtracker.datasets.kubric_multiview_dataset")
    module.KubricMultiViewDataset = _Dataset
    datasets = types.ModuleType("mvtracker.datasets")
    datasets.kubric_multiview_dataset = module
    root = types.ModuleType("mvtracker")
    root.datasets = datasets
    monkeypatch.setitem(sys.modules, "mvtracker", root)
    monkeypatch.setitem(sys.modules, "mvtracker.datasets", datasets)
    monkeypatch.setitem(sys.modules, "mvtracker.datasets.kubric_multiview_dataset", module)
    return builds


class _ModelLoad(Exception):
    """The stubbed model load: main() passed every check before it."""


@pytest.mark.parametrize(
    "case, message",
    [
        ("accepted", None),
        (
            "dataset_name",
            "--dataset_name 'kubric-multiview-v3-nosie1cm' is not a name MVTracker's "
            "Kubric loader can parse: Unparsed part of the dataset name: -nosie1cm",
        ),
        ("not_json", "cannot be read as JSON"),
        (
            "not_a_list",
            "must hold a non-empty JSON list of non-empty scene-name strings, got "
            "{'0000': 1}",
        ),
        ("numbers", "got [0, 1]"),
        ("empty", "got []"),
        ("repeated", "names ['0001'] more than once"),
        ("missing", "val.json cannot be read as JSON"),
        ("blank", "non-empty scene-name strings, got ['0000', '']"),
        ("absent", "scene(s) ['0009'] are not in the pool at"),
        ("split_root", "scene name(s) ['kubric-multiview'] under"),
        ("stray_entry", "scene name(s) ['lost+found'] under"),
        ("duplicate_scene", "scene '0001' exists both as a directory and as an archive"),
        ("view_name", "MVTracker's loader refused it: scene '0001' at"),
        ("bad_zip", "MVTracker's loader refused it: scene '0001' at"),
        ("visual", "--eval_visual_scenes names ['0007'], which are not held-out scenes"),
    ],
)
def test_main_refuses_a_bad_loader_or_held_out_flag_before_the_model_loads(
    tmp_path, monkeypatch, capsys, case, message
):
    """Executed, like the path refusals above: --dataset_name is parsed by
    MVTracker's own parser, --val_scenes_file read and its names looked up in
    the pool at --val_data_root, and --eval_visual_scenes checked against them,
    all before the seeding and the load. An accepted configuration gets as far
    as the load, having scanned the held-out pool once for the preflight to
    reuse; the RNGs main() seeds on the way are restored."""

    import random

    from test_manifest_plan import _write_manifest

    manifest = _write_manifest(tmp_path / "manifest.jsonl", [_record(step=0)])
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    val_root = tmp_path / "val"
    val_root.mkdir()
    # What the root holds when the loader refuses it: a split root's
    # kubric-multiview/, numbered scenes beside a stray directory, a scene both
    # as a directory and an archive, a scene with a view folder that is not
    # numbered, or a damaged archive -- each laid out on disk, as the
    # refusal's own scan reads it.
    entries = {
        "split_root": ["kubric-multiview"],
        "stray_entry": ["0000", "0001", "lost+found"],
        "view_name": ["0000", "0001", "0001/view_0", "0001/view_3.bak"],
    }.get(case, ["0000", "0001"])
    for entry in entries:
        (val_root / entry).mkdir()
    if case == "duplicate_scene":
        (val_root / "0001.zip").write_bytes(b"PK")
    if case == "bad_zip":
        (val_root / "0001").rmdir()
        (val_root / "0001.zip").write_bytes(b"not a zip")
    val_scenes = tmp_path / "val.json"
    if case != "missing":
        val_scenes.write_text(
            {
                "not_json": '["0000",',
                "not_a_list": json.dumps({"0000": 1}),
                "numbers": json.dumps([0, 1]),
                "empty": json.dumps([]),
                "repeated": json.dumps(["0001", "0000", "0001"]),
                "absent": json.dumps(["0000", "0009"]),
                "blank": json.dumps(["0000", ""]),
            }.get(case, json.dumps(["0000", "0001"]))
        )
    builds = _stub_mvtracker(
        monkeypatch,
        scenes=["0000", "0001"],
        refused={
            str(val_root): {
                "split_root": ValueError(_SPLIT_ROOT_ERROR),
                "stray_entry": ValueError("invalid literal for int() with base 10: 'lost+found'"),
                "duplicate_scene": ValueError(_DUPLICATE_SCENE_ERROR),
                "view_name": ValueError(_VIEW_NAME_ERROR),
                "bad_zip": zipfile.BadZipFile("File is not a zip file"),
            }[case]
        }
        if case in _LOADER_REFUSED
        else None,
    )

    def load(*args, **kwargs):
        raise _ModelLoad

    monkeypatch.setattr(train_cli.Arc, "from_pretrained", load)
    monkeypatch.setattr(train_cli, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--manifest", str(manifest),
            "--checkpoint_dir", str(base),
            "--output_dir", str(tmp_path / "out"),
            "--val_scenes_file", str(val_scenes),
            "--val_data_root", str(val_root),
            "--dataset_name",
            "kubric-multiview-v3-nosie1cm" if case == "dataset_name" else "kubric-multiview-v3",
            "--eval_visual_scenes", "0007" if case == "visual" else "0001",
        ],
    )

    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        if message is None:
            with pytest.raises(_ModelLoad):
                train_cli.main()
        else:
            with pytest.raises(SystemExit) as exit_info:
                train_cli.main()
            assert exit_info.value.code == 2
            error = capsys.readouterr().err
            assert message in error
            # The root's listing names the entries it refuses; a refusal from
            # inside a scene names the scene and what reading it raised. Every
            # one names the flag and the root.
            assert ("are not integers" in error) is (case in ("split_root", "stray_entry"))
            if case in _LOADER_REFUSED:
                assert f"--val_data_root {val_root}: " in error
            if case == "view_name":
                assert f"(ValueError: {_VIEW_NAME_ERROR})" in error
            if case == "bad_zip":
                assert "(BadZipFile: File is not a zip file)" in error
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])

    scanned = case in ("accepted", "absent", "visual", *_LOADER_REFUSED)
    assert builds == ([str(val_root)] if scanned else [])


@pytest.mark.parametrize(
    "stale", [False, True, "unreadable"], ids=["indexed", "repacked", "unreadable"]
)
def test_main_checks_the_pool_against_its_index_before_the_model_loads(
    tmp_path, monkeypatch, capsys, stale
):
    """Executed in pool mode: the pool the loader lists against the index the
    stream was drawn from, before the load. A scene re-packed with a view
    fewer is refused naming it, and an archive damaged since, on which the
    loader's scan dies with a BadZipFile, naming --scene_pool and the scene;
    a pool its index describes reaches the load, scanned once for the steps
    to reuse."""

    import random

    from arc.training.scene_sampler import build_pool_index, write_pool_index
    from test_scene_sampler import write_pool

    pool = write_pool(tmp_path / "pool", {"0001": 4, "0002": 4})
    write_pool_index(pool, build_pool_index(pool)[0])
    if stale == "unreadable":
        # Damaged after it was indexed: the loader's scan dies inside it.
        (pool / "0002.zip").write_bytes(b"not a zip")
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    builds = _stub_mvtracker(
        monkeypatch,
        scenes=["0001", "0002"],
        view_counts=[4, 3] if stale is True else None,
        refused={str(pool): zipfile.BadZipFile("File is not a zip file")}
        if stale == "unreadable"
        else None,
    )

    def load(*args, **kwargs):
        raise _ModelLoad

    monkeypatch.setattr(train_cli.Arc, "from_pretrained", load)
    monkeypatch.setattr(train_cli, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--scene_pool", str(pool),
            "--num_steps", "4", "--warmup_steps", "1",
            "--checkpoint_dir", str(base),
            "--output_dir", str(tmp_path / "out"),
        ],
    )

    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        if stale:
            with pytest.raises(SystemExit) as exit_info:
                train_cli.main()
            assert exit_info.value.code == 2
            assert (
                "0002: index 4 views, pool 3"
                if stale is True
                else f"--scene_pool {pool}: MVTracker's loader refused it: scene '0002' "
                f"at {pool / '0002.zip'} cannot be read (BadZipFile: File is not a zip file)"
            ) in capsys.readouterr().err
        else:
            with pytest.raises(_ModelLoad):
                train_cli.main()
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])
    assert builds == [str(pool)]


@pytest.mark.parametrize("stale", [False, True], ids=["indexed", "clip_removed"])
def test_main_checks_the_extra_pool_against_its_index_before_the_model_loads(
    tmp_path, monkeypatch, capsys, stale
):
    """The clip pool's index by name, like the Kubric pool's by name and view
    count: a clip removed since the index was built is refused, naming it and
    the command that rebuilds the index; an index that still describes the
    pool reaches the load."""

    import random
    import shlex
    import shutil

    from arc.training.scene_sampler import (
        build_clip_pool_index,
        build_pool_index,
        write_pool_index,
    )
    from test_extra_pool import DEFAULT_WEIGHTS, _clip
    from test_scene_sampler import write_pool

    pool = write_pool(tmp_path / "pool", {"0001": 4, "0002": 4})
    write_pool_index(pool, build_pool_index(pool)[0])
    clips = tmp_path / "clips"
    for name in ("a__0", "b__0"):
        _clip(clips, name)
    write_pool_index(clips, build_clip_pool_index(clips, weights=DEFAULT_WEIGHTS))
    if stale:
        shutil.rmtree(clips / "b__0")
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    _stub_mvtracker(monkeypatch, scenes=["0001", "0002"])

    def load(*args, **kwargs):
        raise _ModelLoad

    monkeypatch.setattr(train_cli.Arc, "from_pretrained", load)
    monkeypatch.setattr(train_cli, "install_signal_handlers", lambda: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--scene_pool", str(pool),
            "--extra_pool", str(clips), "--extra_pool_weight", "0.5",
            "--view_count_weights", "3:1.0",
            "--num_steps", "4", "--warmup_steps", "1",
            "--checkpoint_dir", str(base),
            "--output_dir", str(tmp_path / "out"),
        ],
    )

    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        if stale:
            with pytest.raises(SystemExit) as exit_info:
                train_cli.main()
            assert exit_info.value.code == 2
            error = capsys.readouterr().err
            assert f"the pool at {str(clips)!r} no longer matches its pool_index.json" in error
            assert "b__0: in the index, not in the pool" in error
            assert f"--extra_pool {shlex.quote(str(clips))} --build_pool_index" in error
        else:
            with pytest.raises(_ModelLoad):
                train_cli.main()
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


@pytest.mark.parametrize(
    "case, message",
    [
        ("accepted", None),
        ("stride", "carries stride=2 but this invocation has stride=3"),
        ("preset", "trained under --freeze_mode temporal_tracking but this invocation"),
        ("bare_patch", "is not a trainer checkpoint"),
        ("empty", "cannot be read as a trainer checkpoint"),
        ("text", "cannot be read as a trainer checkpoint"),
        ("window", "is not a window boundary at --grad_accum 2"),
        ("history", "history.jsonl:2: not a step record"),
    ],
)
def test_main_refuses_a_resume_before_the_model_loads(
    tmp_path, monkeypatch, capsys, case, message
):
    """Executed: every resume check that needs no model runs in main() before
    the load, on a read that maps the optimizer state instead of loading it --
    a changed setting, a changed preset, a file that is no trainer checkpoint,
    a step inside an accumulation window -- so a refused resume costs seconds
    and exits with the parser's code. A matching resume reaches the load."""

    import random

    from arc.training.checkpoint import base_weights_identity
    from arc.training.manifest_plan import plan_identity, plan_manifest
    from test_manifest_plan import _write_manifest

    records = [_record(step=i, seq_name=f"{i:04d}") for i in range(4)]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    common = [
        "--manifest", str(manifest),
        "--checkpoint_dir", str(base),
        "--output_dir", str(tmp_path / "out"),
        "--freeze_mode", "temporal_tracking",
        "--num_steps", "8", "--warmup_steps", "1",
    ]
    parser = train_cli.build_arg_parser()
    trained = parser.parse_args([*common, "--grad_accum", "2"])
    train_cli._validate_args(trained)
    trained.base_weights = base_weights_identity(base)
    plans = plan_manifest(records, budget=48, stride=2).planned
    trained.manifest_records = {"records": len(records), **plan_identity(plans)}
    model = _toy_model()
    checkpoint = train_cli._write_checkpoint(
        model,
        torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        torch.amp.GradScaler("cuda", enabled=False),
        [1e-3],
        step=3 if case == "window" else 2,
        output_dir=tmp_path / "saved",
        args=trained,
    )
    if case == "bare_patch":
        torch.save({"freeze_mode": "temporal_tracking", "state_dict": {}}, checkpoint)
    elif case in ("empty", "text"):
        checkpoint.write_bytes(b"" if case == "empty" else b"not a checkpoint\n")
    elif case == "history":
        # An accepted resume into a run whose history was edited mid-file.
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "history.jsonl").write_text(
            '{"step": 0}\nnot a record\n{"step": 1}\n'
        )
    resumed = {
        "stride": ["--grad_accum", "2", "--stride", "3"],
        "preset": ["--grad_accum", "2"],
    }.get(case, ["--grad_accum", "2"])
    argv = [*common, *resumed, "--resume", str(checkpoint)]
    if case == "preset":
        argv[argv.index("temporal_tracking")] = "temporal_tracking_global_attention"
    _stub_mvtracker(monkeypatch, scenes=["0000"])
    monkeypatch.setattr(train_cli, "install_signal_handlers", lambda: None)
    # Before the load main() reads the settings with the optimizer state
    # mapped, never loaded.
    monkeypatch.setattr(
        train_cli,
        "read_trainer_state",
        lambda *args, **kwargs: pytest.fail("main() loaded the optimizer state"),
    )

    def load(*args, **kwargs):
        if message is not None:
            pytest.fail("the model loaded before the refusal")
        raise _ModelLoad

    monkeypatch.setattr(train_cli.Arc, "from_pretrained", load)
    monkeypatch.setattr(sys, "argv", ["train_temporal_tracking.py", *argv])

    states = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    try:
        if message is None:
            with pytest.raises(_ModelLoad):
                train_cli.main()
            # And released before the run starts: a run resuming in place
            # replaces this file at its first save, and a mapping held for the
            # segment would keep the old file allocated on disk.
            if sys.platform.startswith("linux"):
                assert str(checkpoint) not in Path("/proc/self/maps").read_text()
        else:
            with pytest.raises(SystemExit) as exit_info:
                train_cli.main()
            assert exit_info.value.code == 2
            assert message in capsys.readouterr().err
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


def test_main_refuses_an_unparseable_dataset_name_without_a_held_out_set(
    tmp_path, monkeypatch, capsys
):
    """No held-out list means no pool lookup to parse the name on the way, so
    the parse is main()'s own call, and it still ends before the load."""

    from test_manifest_plan import _write_manifest

    manifest = _write_manifest(tmp_path / "manifest.jsonl", [_record(step=0)])
    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    import random

    _stub_mvtracker(monkeypatch, scenes=["0000"])
    monkeypatch.setattr(
        train_cli.Arc,
        "from_pretrained",
        lambda *args, **kwargs: pytest.fail("the model loaded before the refusal"),
    )
    monkeypatch.setattr(
        train_cli,
        "install_signal_handlers",
        lambda: pytest.fail("signal handlers installed before the refusal"),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--manifest", str(manifest),
            "--checkpoint_dir", str(base),
            "--output_dir", str(tmp_path / "out"),
            "--dataset_name", "kubric-multiview-v3-nosie1cm",
            "--seed", "7",
        ],
    )
    states = (random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state())

    with pytest.raises(SystemExit) as exit_info:
        train_cli.main()

    assert exit_info.value.code == 2
    assert "Unparsed part of the dataset name: -nosie1cm" in capsys.readouterr().err
    # Refused before the seeding: no generator was touched.
    assert random.getstate() == states[0]
    assert (np.random.get_state()[1] == states[1]).all()
    assert torch.equal(torch.get_rng_state(), states[2])


@pytest.mark.parametrize(
    "mode", ["none", "temporal_tracking_late_global", "temporal_tracking_global"]
)
def test_the_parser_refuses_a_freeze_mode_the_trainer_cannot_run(mode, capsys):
    """Without choices, a typo passed parsing and died only after the
    1.5B-parameter checkpoint had loaded -- at set_freeze, or for 'none', which
    set_freeze accepts, at the trainable-set lookup. The retired late-global
    mode is refused the same way."""

    with pytest.raises(SystemExit):
        train_cli.build_arg_parser().parse_args(
            ["--manifest", "m.jsonl", "--freeze_mode", mode]
        )
    assert "invalid choice" in capsys.readouterr().err


def test_the_freeze_mode_choices_are_the_presets_with_a_trainable_set():
    """One list, read rather than copied: the presets Arc.set_freeze names,
    which are exactly the ones whose trainable set the trainer asserts."""

    from arc.training.runtime import EXPECTED_TRAINABLE_SETS

    parser = train_cli.build_arg_parser()
    (action,) = [action for action in parser._actions if action.dest == "freeze_mode"]
    assert action.choices is Arc.TEMPORAL_FREEZE_MODES
    assert set(action.choices) == set(EXPECTED_TRAINABLE_SETS)
    for mode in action.choices:
        args = parser.parse_args(["--manifest", "m.jsonl", "--freeze_mode", mode])
        assert args.freeze_mode == mode


def _stub_scene(name, *, times=(0, 2), geometry=False):
    """A scene carrying the view keys the cache fingerprints."""

    views = []
    for index in range(len(times)):
        view = {
            "img": torch.zeros(1, 3, 4, 4),
            "time_index": torch.tensor([index]),
            "track_query_idx": torch.tensor([0]),
        }
        if geometry:
            view["depth_map"] = torch.zeros(1, 2, 4, 4)
            view["camera_vector"] = torch.zeros(1, 11)
        views.append(view)
    return SimpleNamespace(name=name, views=views)


def test_a_cache_hit_returns_the_same_scene_object_and_reloads_are_counted(tmp_path):
    """The efficiency half: a repeat window must not reload."""

    loads: list[tuple] = []

    def loader(plan):
        loads.append(train_cli.SceneCache.key(plan))
        return _stub_scene(plan.seq_name)

    cache = train_cli.SceneCache(loader, size=1)
    same = plan_record(_record(seq_name="0001"), budget=48, stride=2)
    other = plan_record(_record(seq_name="0002"), budget=48, stride=2)

    first = cache.get(same)
    again = cache.get(same)
    assert first is again, "a repeat window must not reload"
    assert cache.hits == 1 and cache.misses == 1
    assert len(loads) == 1

    cache.get(other)
    assert len(loads) == 2
    # And coming back evicts, because the cache holds one window.
    cache.get(same)
    assert len(loads) == 3


def test_the_fingerprint_notices_a_depth_rebind(tmp_path):
    """Identity-fingerprinted, like img: a rebind trips the guard while an
    in-place write must NOT. The converse arm is what actually pins the
    branch -- a rebind changes identity and values alike, so without it a
    value-fingerprinted map would pass and then list a full-resolution map
    on every cache get, against the docstring's promise of "without touching
    a pixel"."""

    cache = train_cli.SceneCache(
        lambda plan: _stub_scene(plan.seq_name, geometry=True), size=2
    )
    plan = plan_record(_record(seq_name="0001"), budget=48, stride=2)
    scene = cache.get(plan)

    scene.views[0]["depth_map"][0, 0, 0, 0] = 9.0
    assert cache.get(plan) is scene

    scene.views[0]["depth_map"] = scene.views[0]["depth_map"].clone()
    with pytest.raises(RuntimeError, match="was mutated in place"):
        cache.get(plan)


def test_the_fingerprint_notices_a_written_camera_vector(tmp_path):
    """Value-fingerprinted, like the index tensors: eleven entries are cheap
    and an in-place write must trip the guard."""

    cache = train_cli.SceneCache(
        lambda plan: _stub_scene(plan.seq_name, geometry=True), size=2
    )
    plan = plan_record(_record(seq_name="0001"), budget=48, stride=2)
    scene = cache.get(plan)

    scene.views[1]["camera_vector"][0, 0] = 9.0
    with pytest.raises(RuntimeError, match="was mutated in place"):
        cache.get(plan)


def test_a_step_that_mutates_a_cached_scene_is_caught_at_the_next_visit(tmp_path):
    """Work-order test 7's real content: a cache hit must not differ from a reload.

    Returning the identical object is what makes the cache worth having and is
    also exactly how an in-place mutation reaches the next step — so the two
    properties are only compatible if mutation is prevented or detected. A
    defensive copy per hit would cost the transfer the cache exists to avoid, and
    silently repairing the damage would hide it, so the fingerprint detects it and
    the run fails loudly at the next visit.

    The `_move_views_to_cuda` framing the work order used is vacuous here: on CPU
    that call is either skipped or a no-op, so it can never demonstrate the
    hazard. Rebinding a view tensor, which is what it does on a GPU, can.
    """

    plan = plan_record(_record(seq_name="0001"), budget=48, stride=2)
    cache = train_cli.SceneCache(lambda p: _stub_scene(p.seq_name), size=1)

    scene = cache.get(plan)
    assert cache.get(plan) is scene, "unmutated repeats stay cheap"

    # Exactly what move_views_to_cuda does on a real device: rebind the tensor.
    scene.views[0]["img"] = torch.ones(1, 3, 4, 4)

    with pytest.raises(RuntimeError, match="was mutated in place"):
        cache.get(plan)


def test_a_run_ending_on_a_save_boundary_does_not_write_the_same_step_twice(
    tmp_path, monkeypatch
):
    """The final write is a multi-GB write to shared storage; it must earn itself.

    Content-identical through an atomic replace, so repeating it is harmless —
    but it happens at the end of every run whose length is a multiple of
    --save_every, which is the common case for a scheduled job.
    """

    written: list[int] = []
    real = train_cli._write_checkpoint

    def counting(*args, **kwargs):
        written.append(kwargs["step"])
        return real(*args, **kwargs)

    monkeypatch.setattr(train_cli, "_write_checkpoint", counting)

    model = _toy_model()
    train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=8, save_every=4),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=_recording_step([]),
        output_dir=tmp_path,
    )

    assert written == [4, 8], f"expected one write per boundary, got {written}"


def test_a_run_ending_off_a_save_boundary_still_checkpoints_its_last_step(
    tmp_path, monkeypatch
):
    """The other half: skipping the duplicate must not skip a needed write."""

    written: list[int] = []
    real = train_cli._write_checkpoint
    monkeypatch.setattr(
        train_cli,
        "_write_checkpoint",
        lambda *a, **k: (written.append(k["step"]), real(*a, **k))[1],
    )

    model = _toy_model()
    train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=7, save_every=4),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=_recording_step([]),
        output_dir=tmp_path,
    )

    assert written == [4, 7]


def test_the_fingerprint_notices_a_written_index_not_only_a_rebind(tmp_path):
    """An in-place write leaves the object identity alone.

    `view["time_index"][0] = ...` rebinds nothing, so an identity-only check would
    miss it — and the time index is precisely what decides which embedding row an
    observation reads.
    """

    plan = plan_record(_record(seq_name="0001"), budget=48, stride=2)
    cache = train_cli.SceneCache(lambda p: _stub_scene(p.seq_name), size=1)

    scene = cache.get(plan)
    scene.views[1]["time_index"][0] = 99

    with pytest.raises(RuntimeError, match="was mutated in place"):
        cache.get(plan)


def test_the_cache_key_separates_two_windows_on_one_scene(tmp_path):
    """Scene name alone is not a key.

    Cameras and times vary per step and the correspondences derive from them, so
    two windows on one scene are different objects. Keying on the name would hand
    the second step the first's window with the right scene name attached.
    """

    wide = plan_record(_record(views=[0, 1, 2, 3]), budget=48, stride=2)
    narrow = plan_record(_record(views=[0, 1]), budget=48, stride=2)

    assert wide.seq_name == narrow.seq_name
    assert train_cli.SceneCache.key(wide) != train_cli.SceneCache.key(narrow)


# ------------------------------------------------------------- the real step ---


class _FakeArc(nn.Module):
    """The submodule surface ``train_step`` reaches for, and nothing else.

    Every other loop test injects ``step_fn``, so the real ``train_step`` body was
    never executed -- which is how it shipped calling
    ``build_anchor_correspondences`` without unpacking its ``(correspondences,
    eligibility)`` tuple. A stub that produces a differentiable ``track_multi``
    from real parameters is enough to run the body end to end on CPU, gradient
    guards included.

    The step drives the decomposed surface (``_preprocess_input`` /
    ``encode_features`` / ``reconstruct`` / ``track_for_query``) while the eval
    drives ``forward``, so ``forward`` is composed from the pieces exactly the
    way ``Arc._forward`` composes them -- otherwise the two paths could drift
    apart inside this fake while both kept passing.
    """

    def __init__(self, observations, height, width, views_per_time=1):
        super().__init__()
        self.observations, self.height, self.width = observations, height, width
        # How many camera-major slots pool into one output row when a caller
        # asks for the merged head; 1, the default, keeps every pre-merge
        # test's behaviour unchanged.
        self.views_per_time = views_per_time
        self.head = nn.Linear(1, 1)
        self.cam_dec = nn.Linear(1, 1)
        self.motion_decoder = nn.Linear(1, 1)
        self.track_head = nn.Linear(1, 1)
        embedding = nn.Module()
        embedding.time_index_embedding = nn.Embedding(8, 2)
        pretrained = nn.Module()
        pretrained.pretrained = embedding
        self.backbone = pretrained
        # The reconstruction and camera heads are frozen under every temporal
        # preset but the geometry one, which trains them through the point
        # term this fake never feeds. Leaving them trainable here would trip
        # assert_trainable_gradients_finite on parameters the real model never
        # asks for a gradient on -- the guard is right, the fake was wrong.
        self.head.requires_grad_(False)
        self.cam_dec.requires_grad_(False)

    def _preprocess_input(self, views):
        images = torch.zeros(1, self.observations, 3, self.height, self.width)
        # The real preprocessor reads the anchor slot list off the views; the
        # fake mirrors that so a multi-anchor scene reaches the Q loop.
        return images, views[0]["track_query_idx"], None, None, None

    def encode_features(
        self,
        images,
        ref_view_strategy="first",
        time_indices=None,
        depth_maps=None,
        camera_vectors=None,
    ):
        # Every trainable parameter must receive a gradient or train_step's own
        # guards fire -- which is part of what is being tested, so the "taps"
        # touch biases as well as weights.
        scale = (
            self.motion_decoder.weight.sum()
            + self.motion_decoder.bias.sum()
            + self.track_head.weight.sum()
            + self.track_head.bias.sum()
            + self.backbone.pretrained.time_index_embedding.weight.sum()
        )
        return [scale]

    def reconstruct(self, feats, images):
        return {
            "depth": torch.ones(1, self.observations, self.height, self.width),
            "pose_enc": torch.zeros(1, self.observations, 9),
        }

    def track_for_query(self, feats, images, query_idx, views_per_time=1, merge=False):
        # (track, confidence) tuple, shaped (1,S,H,W,3) / (1,S,H,W) exactly as
        # the real head returns them -- anchor_tracks adds the Q=1 axis. Under
        # merge the axis is S // views_per_time rows, one per time, mirroring
        # the merged head; off, views_per_time is inert, as in the real one.
        rows = self.observations // views_per_time if merge else self.observations
        track = torch.ones(1, rows, self.height, self.width, 3) * feats[0]
        # Deliberately NOT constant. A flat confidence makes every occlusion test
        # vacuous: the fused (T,N) channel comes out uniform, so `occ` is all-True
        # or all-False whatever the threshold, and "occ is not ~gt_vis_any" passes
        # for the wrong reason. Four constraints hold it in place:
        #   * strictly > 1, mirroring `expp1`; `track_confidence_loss` takes
        #     log(conf) and a value at 0 would trip assert_trainable_gradients_finite
        #   * finite everywhere, so the confidence term still drops nothing
        #   * varying across (S,H,W), so distinct correspondences gather distinct
        #     values and the fused channel is non-degenerate
        #   * independent of `feats`, which carries the parameter sum -- a
        #     dependency would put confidence in the autograd graph and move the
        #     gradient norms every _weighted_step test reads
        # Varies over (H,W) and with the query slot, but NOT over S, so the eval's
        # max-over-cameras fusion is a value this file can predict: every covered
        # timestep's fused confidence spans the same [1+100q, 101+100q) that one
        # camera does. `expp1` output really does reach the low hundreds, so this
        # is the right order of magnitude for _EVAL_ALPHA to sit inside.
        pixels = torch.arange(self.height * self.width, dtype=torch.float32)
        confidence = 1.0 + 100.0 * (query_idx + pixels / pixels.numel())
        confidence = (
            confidence.reshape(1, 1, self.height, self.width)
            .expand(1, rows, self.height, self.width)
            .contiguous()
        )
        return track, confidence

    def forward(self, views, force_no_output_conversion=False, merge_synchronized_slots=False):
        images, track_query_idx, time_indices, _, _ = self._preprocess_input(views)
        feats = self.encode_features(images, time_indices=time_indices)
        output = self.reconstruct(feats, images)
        query_slots = [
            int(value)
            for value in torch.as_tensor(track_query_idx).flatten().tolist()
        ]
        views_per_time = self.views_per_time if merge_synchronized_slots else 1
        tracks, confidences = zip(
            *(
                self.track_for_query(
                    feats,
                    images,
                    slot,
                    views_per_time=views_per_time,
                    merge=merge_synchronized_slots,
                )
                for slot in query_slots
            )
        )
        output["track_multi"] = torch.stack(tracks, dim=1)
        output["conf_track_multi"] = torch.stack(confidences, dim=1)
        output["track_query_idx"] = torch.tensor(query_slots, dtype=torch.long)
        return output


def test_the_real_train_step_runs_end_to_end_on_cpu(monkeypatch):
    """Covers the body every other loop test injects past.

    Not a numerical check -- it asserts the step completes, produces a finite
    loss and reports the guards it ran. That is enough to catch the class of
    defect that actually occurred: an API on the `arc/training` side changing
    shape under a call site nothing executes.
    """

    import arc.training.sparse_tracking as sparse_module
    from scene_fixtures import fixture_scene

    scene = fixture_scene(
        time_count=4, view_count=2, cameras=(0, 1), times=(0, 1, 2, 3), size=56
    )

    # Identity alignment, the same lever the sparse-tracking tests use: hand
    # fit_scene_sim3 the scene's own metric pointmap so the fit is exact and the
    # step's arithmetic is what is under test, not the geometry fixture.
    target, _ = sparse_module._metric_pointmap_at_anchor(
        scene, scene.query_observation_slot
    )
    pointmaps = torch.from_numpy(target).float().expand(
        1, scene.num_observations, *target.shape
    ).contiguous()
    monkeypatch.setattr(sparse_module, "_predicted_pointmaps", lambda raw: pointmaps)

    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)
    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters()), "lr": 1e-3}]
    )
    plan = plan_record(_record(seq_name="0000"), budget=48, stride=2)

    outcome = train_cli.train_step(
        model=model,
        scene=scene,
        plan=plan,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        precision="32",
        huber_delta_m=0.05,
        grad_clip=1.0,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.0,
        velocity_weight=0.0,
        point_weight=0.0,
        learning_rates=[1e-3],
        step=0,
        accum_steps=1,
        window_start=True,
        window_end=True,
    )

    assert outcome.step == 0
    assert outcome.seq_name == "0000"
    assert np.isfinite(outcome.loss)
    assert outcome.sample_count > 0
    # The guards ran and found gradient on every trainable group.
    for group in ("time_embedding", "motion_decoder", "track_head"):
        assert outcome.gradient_norms[group] > 0, group
    assert "clipped_total" in outcome.gradient_norms
    # The step reports its eligibility split for the run-level aggregation.
    assert outcome.eligibility["total_query_count"] > 0
    assert (
        outcome.eligibility["eligible_query_count"]
        + sum(outcome.eligibility["rejected"].values())
        == outcome.eligibility["total_query_count"]
    )


# ----------------------------------------------------------------- signals ---


def test_a_stop_signal_checkpoints_and_leaves_the_loop_early(tmp_path):
    """SLURM sends USR1 at T-300s; the run must land a resumable file and exit 0.

    The handler only sets a flag — writing a multi-GB checkpoint from inside a
    signal context could land mid-backward.
    """

    train_cli._STOP_REQUESTED.clear()
    recorded: list[_Recorded] = []

    def stopping_step(**kwargs):
        outcome = _recording_step(recorded)(**kwargs)
        if kwargs["step"] == 2:
            train_cli._request_stop(signal.SIGUSR1, None)
        return outcome

    model = _toy_model()
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    result = train_cli.run_training(
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=50),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=stopping_step,
        output_dir=tmp_path,
    )
    train_cli._STOP_REQUESTED.clear()

    assert result["interrupted_by"] == "SIGUSR1"
    assert result["completed_steps"] == 3, "the step in flight completes, then it stops"
    assert (tmp_path / "train_state.pt").is_file()


def test_an_interrupted_run_reports_no_verdict_rather_than_a_pass():
    """`all([])` is True, so a tri-state is the only honest answer here.

    Without it a run stopped at step 3 of 100,000 writes `gates_passed: true` and
    downstream automation believes it.
    """

    interrupted = train_cli._gate_verdicts(
        {"interrupted_by": "SIGUSR1", "completed_steps": 3, "target_steps": 100}
    )
    finished = train_cli._gate_verdicts(
        {"interrupted_by": None, "completed_steps": 100, "target_steps": 100}
    )

    assert interrupted["gates_passed"] is None
    assert interrupted["gates_evaluated"] == 0
    assert finished["gates_passed"] is True


def test_the_gate_targets_num_steps_not_the_manifests_planned_count():
    """--num_steps below the planned count is the normal case (20k against a
    ~50k-record manifest): the loop targets range(start_step, num_steps), so a
    run that finished every step it was asked for must not report a failed gate.
    Regression: the gate compared completed_steps against planned_steps."""

    finished_short = train_cli._gate_verdicts(
        {"interrupted_by": None, "completed_steps": 20000, "target_steps": 20000}
    )
    unfinished = train_cli._gate_verdicts(
        {"interrupted_by": None, "completed_steps": 19999, "target_steps": 20000}
    )

    assert finished_short["gates_passed"] is True
    assert unfinished["gates_passed"] is False


# ------------------------------------------------------------ device guard ---


def test_the_headroom_guard_is_inert_without_cuda_and_names_the_step_with_it(monkeypatch):
    """At 94% occupancy the guard is the difference between a number and an OOM.

    On this CPU-only box it must not fire at all; the message is checked by
    faking a device so the assertion is not merely "it did nothing".
    """

    train_cli.check_device_headroom(10**12, step=7, max_fraction=0.5)  # no CUDA: inert

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    # The guard reads the CURRENT device -- a rank's own GPU above one rank --
    # so the fake answers only for the device current_device names.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(total_memory=100 * 2**30 if index == 3 else 0),
    )

    train_cli.check_device_headroom(50 * 2**30, step=7, max_fraction=0.9)
    with pytest.raises(RuntimeError, match=r"step 7: peak .* over --max_device_fraction"):
        train_cli.check_device_headroom(95 * 2**30, step=7, max_fraction=0.9)


# ------------------------------------------------------ the eval, end to end ---


def _cpu_eval_scene(monkeypatch, *, gauge="identity", **scene_kwargs):
    """A real two-camera window plus a planted alignment, ready for the eval.

    Two cameras is required rather than tidy: at one camera
    ``shuffled_index_views`` returns ``None`` early and the index-advantage arm
    never runs, which is where one of the two bugs this test exists for lives.

    ``gauge`` plants the fitted alignment. ``"identity"`` hands fit_scene_sim3
    the scene's own metric pointmap so the fit is exact and archived numerics
    stand -- every pre-existing caller. ``"scaled"`` plants the exact
    similarity preimage under scale 2.25, a 25-degree rotation about z and
    translation (0.3, -0.2, 1.1), so the fit recovers that gauge essentially
    exactly. Scale AND rotation AND translation are all non-trivial on
    purpose: apply_points and apply_vectors differ only by the translation
    term, so a t=0 gauge cannot discriminate the points-vs-vectors half of a
    composition bug. 2.25 discriminates; it is not representative of the live
    regime, whose fitted scale medians 18.94 (range 6.87-39.02).

    ``scene_kwargs`` override the window, as ``_step_scene``'s do; the planted
    pointmap is always the reference anchor's, at every slot.
    """

    import arc.training.sparse_tracking as sparse_module
    from scene_fixtures import fixture_scene

    scene = fixture_scene(
        **{
            "time_count": 4,
            "view_count": 2,
            "cameras": (0, 1),
            "times": (0, 1, 2, 3),
            "size": 56,
            **scene_kwargs,
        }
    )
    target, _ = sparse_module._metric_pointmap_at_anchor(
        scene, scene.query_observation_slot
    )
    if gauge == "identity":
        source = target
    elif gauge == "scaled":
        angle = np.deg2rad(25.0)
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        source = ((target - np.array([0.3, -0.2, 1.1])) @ rotation) / 2.25
    else:
        raise ValueError(f"gauge must be 'identity' or 'scaled', got {gauge!r}")
    pointmaps = torch.from_numpy(source).float().expand(
        1, scene.num_observations, *source.shape
    ).contiguous()
    monkeypatch.setattr(sparse_module, "_predicted_pointmaps", lambda raw: pointmaps)
    return scene


def test_the_real_held_out_eval_runs_end_to_end_on_cpu(tmp_path, monkeypatch):
    """The test that would have caught both eval-fatal bugs.

    ``evaluate_held_out`` had no test at all, and shipped calling an unimported
    ``capture_rng_state`` and passing two arguments to a one-argument
    ``shuffled_index_views``. Neither is subtle; both survived a 339-test suite
    because nothing ever executed the function. `main()` is `.to("cuda")`
    unconditionally, so no CPU test can reach it from above -- this calls the
    function directly, the way the train_step test does.
    """

    scene = _cpu_eval_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)
    plan = plan_record(_record(seq_name="0000"), budget=48, stride=2)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[plan],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=7,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
    )

    assert metrics["step"] == 7 and metrics["scenes"] == 1
    # Not None at two cameras: a None here would mean the index-advantage arm was
    # skipped, which is how the wrong-arity call could hide.
    assert metrics["position_loss_shuffled"] is not None
    assert metrics["per_scene"][0]["scene"] == "0000"

    directory = tmp_path / "out" / "eval" / "step-7"
    written = json.loads((directory / "metrics.json").read_text())
    assert written["scenes"] == 1
    # The spec the eval scored under, so a curve is never read against the
    # wrong supervision scheme.
    assert written["query_anchors"] == ["0:0"]
    loaded = np.load(directory / "pred" / "0000.npz")
    assert set(loaded.files) == set(PREDICTION_KEYS)
    # The threshold the step wrote at, readable without opening a single .npz.
    assert written["confidence_alpha"] == _EVAL_ALPHA
    assert written["confidence_tau"] == pytest.approx(_EVAL_TAU)
    assert written["confidence_nonfinite"] == 0
    assert written["per_scene"][0]["predicted_occluded_fraction"] is not None


def test_metrics_json_carries_exactly_its_keys_in_order(tmp_path, monkeypatch):
    """The written file's keys, pinned as a list. The eval-anchor aliases'
    booleans were deleted from it after fcea21c, and a mutant that wrote one
    back passed the whole suite: no test read the file's keys as a set. Order
    too, which evaluate_held_out keeps on purpose ("after per_scene so every
    key above keeps its position"). A --val_scenes_file eval without
    --eval_query_anchors, writing bundles at an operating point."""

    scene = _cpu_eval_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)
    train_cli.evaluate_held_out(
        model=model,
        plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=7,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
    )

    written = json.loads(
        (tmp_path / "out" / "eval" / "step-7" / "metrics.json").read_text()
    )
    assert list(written) == [
        "step",
        "query_anchors",
        "scenes",
        "position_loss",
        "iteration_position_losses",
        "metric_error_m",
        "position_loss_shuffled",
        "velocity_error_m",
        "velocity_error_shuffled_m",
        "confidence_alpha",
        "confidence_tau",
        "confidence_nonfinite",
        "skipped_scenes",
        "per_scene",
        "anchor_error_m",
        "anchor_error_m_by_camera",
        "base_ratio",
        "base_ratio_by_camera",
        "alignment_scale_over_baseline_scale",
        "relative_rotation_deg",
        "relative_center_error_m",
        "query_anchor_source",
        "eval_query_anchor_source",
        "eval_query_anchors",
        "eval_benchmark",
    ]
    assert list(written["per_scene"][0]) == [
        "scene",
        "position_loss",
        "metric_error_m",
        "sample_count",
        "alignment_scale",
        "confidence",
        "velocity_consistency",
        "iteration_position_losses",
        "position_loss_shuffled",
        "velocity_consistency_shuffled",
        "predicted_occluded_fraction",
        "drift",
        "anchor_error_m",
    ]


def test_the_merged_eval_runs_end_to_end_on_cpu(tmp_path, monkeypatch):
    """Every merged seam of the eval, executed once: the forward kwarg, the
    merged loss on both arms, and the writer's transpose path.

    This is the merge's counterpart of the end-to-end test above, and exists
    for the same reason: nothing else executes evaluate_held_out at all, so a
    seam mis-threaded only on the merged path -- the flag not reaching the
    second forward, the writer still trying to fuse T rows over S slots --
    would survive every unit test and die on the cluster.
    """

    scene = _cpu_eval_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width, views_per_time=2)
    plan = plan_record(_record(seq_name="0000"), budget=48, stride=2)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[plan],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=7,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
        merge_synchronized_slots=True,
    )

    assert metrics["scenes"] == 1
    assert np.isfinite(metrics["position_loss"])
    # The shuffled arm must survive the merge: the reversal permutes only the
    # time conditioning within a camera, and the positional pooling stays
    # physically correct.
    assert metrics["position_loss_shuffled"] is not None

    loaded = np.load(tmp_path / "out" / "eval" / "step-7" / "pred" / "0000.npz")
    assert set(loaded.files) == set(PREDICTION_KEYS)
    # Four times, not eight slots: the bundle's leading axis is the scorers'
    # T, emitted by the model directly rather than fused from cameras.
    assert loaded["pred"].shape[0] == 4
    assert loaded["conf"].shape[0] == 4
    assert loaded["gt_vis_any"].shape[0] == 4


@pytest.mark.parametrize("source", ("predicted", "query_position", "gt_depth"))
def test_each_anchor_source_reaches_the_eval_gather_and_the_step_gather(
    tmp_path, monkeypatch, source
):
    """Each source reaches the gather it names, in the eval and in the step.

    Both functions import ``gather_query_anchor_points`` from the package at
    call time, so the package namespace is the one interception point -- the
    same seam the sync-weight recorder uses. The eval is asserted on its
    recorded kwargs AND on the markers it writes, because the markers are what
    a later reader has. It scores on ``source`` for a run trained against
    ``gt_depth``, so the written training source and the eval's reading
    cannot both come from one value. With a
    ground-truth source the eval gathers a second time, bare: the anchor-error
    readout describes the model's own anchor, which the source replaced for
    scoring. train_step, at the same source, spells it on its one gather.
    """

    import arc.training as training_package

    seen: list[dict] = []
    raws: list = []
    real_gather = training_package.gather_query_anchor_points

    def recording(*args, **kwargs):
        seen.append(dict(kwargs))
        raws.append(args[0])
        return real_gather(*args, **kwargs)

    monkeypatch.setattr(training_package, "gather_query_anchor_points", recording)

    scene = _cpu_eval_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)
    plan = plan_record(_record(seq_name="0000"), budget=48, stride=2)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[plan],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=1,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="gt_depth",
        eval_query_anchor_source=source,
    )
    # One scoring gather per scene: both arms and the writer reuse its result.
    # A ground-truth source adds the readout's gather of the model's own,
    # spelling nothing.
    assert seen == [{"source": source}] + ([] if source == "predicted" else [{}])
    if source != "predicted":
        # The forward's own output, depth and pose_enc included: the fixture
        # plants the pointmaps, so only identity tells a stripped dict apart.
        assert raws[-1] is raws[-2]
    written = json.loads(
        (tmp_path / "out" / "eval" / "step-1" / "metrics.json").read_text()
    )
    for record in (metrics, written):
        assert record["query_anchor_source"] == "gt_depth"
        assert record["eval_query_anchor_source"] == source

    seen.clear()
    step_scene = _step_scene(monkeypatch)
    height, width = step_scene.views[0]["img"].shape[-2:]
    step_model = _FakeArc(step_scene.num_observations, height, width)
    train_cli.train_step(
        model=step_model,
        scene=step_scene,
        plan=plan,
        optimizer=torch.optim.AdamW(
            [{"params": list(step_model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        precision="32",
        huber_delta_m=0.05,
        grad_clip=1.0,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.0,
        velocity_weight=0.0,
        point_weight=0.0,
        learning_rates=[1e-3],
        step=0,
        accum_steps=1,
        window_start=True,
        window_end=True,
        query_anchor_source=source,
    )
    assert seen == [{"source": source}]


@pytest.mark.parametrize("gauge", ("identity", "scaled"))
@pytest.mark.parametrize("merge", (False, True))
def test_the_oracle_anchor_moves_only_the_predicted_track(
    tmp_path, monkeypatch, merge, gauge
):
    """Only ``pred`` moves, and by exactly the anchor's own error.

    The same displacement field re-anchored at ground truth shifts every
    timestep of a track by gt - alignment(predicted anchor): the corrected
    composition carries only the model-gauge displacement through the Sim(3),
    so the displacement cancels between the arms and what remains is the
    anchor's own error, measured in the world frame.  The archived
    apply_vectors(gt - anchor) spelling equals this only when gt is a fixed
    point of the Sim(3) -- the scaled gauge parametrization is where the two
    part, by O(|gt|).  The bundle's other arrays -- ``query_points`` above
    all, which was ground truth already -- are byte-identical.  Two mechanisms
    carry the delta through the writer, one per merge parametrization, and
    they are NOT the same one: on the per-slot path ``_prediction_columns``
    fuses each time's cameras by a confidence-weighted mean, and the delta is
    constant across a query's cameras, so a normalised weighted mean of it is
    the delta itself; under the merge there is no fusion at all -- the
    transpose branch passes the merged head's single per-time row straight
    through, so the delta arrives unweighted.
    """

    from arc.training import (
        build_anchor_correspondences,
        fit_scene_sim3,
        gather_query_anchor_points,
    )

    scene = _cpu_eval_scene(monkeypatch, gauge=gauge)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(
        scene.num_observations, height, width, views_per_time=2 if merge else 1
    )
    plan = plan_record(_record(seq_name="0000"), budget=48, stride=2)

    bundles = {}
    for step, enabled in ((1, False), (2, True)):
        train_cli.evaluate_held_out(
            model=model,
            plans=[plan],
            scene_provider=lambda _plan: scene,
            precision="32",
            huber_delta_m=0.05,
            step=step,
            output_dir=tmp_path / "out",
            query_anchors=["0:0"],
            confidence_alpha=_EVAL_ALPHA,
            query_anchor_source="predicted",
            merge_synchronized_slots=merge,
            eval_query_anchor_source="query_position" if enabled else "predicted",
        )
        bundles[enabled] = dict(
            np.load(tmp_path / "out" / "eval" / f"step-{step}" / "pred" / "0000.npz")
        )
    off, on = bundles[False], bundles[True]

    # The fixture patches _predicted_pointmaps, so {} serves the fit and the
    # predicted gather exactly as the eval's own raw output did.
    correspondences, _ = build_anchor_correspondences(scene)
    alignment, _ = fit_scene_sim3({}, scene)
    predicted_anchor, predicted_frame = gather_query_anchor_points(
        {}, scene, correspondences
    )
    assert predicted_frame == "model"
    if gauge == "scaled":
        # Non-identity on purpose: the fitted gauge is the planted similarity.
        assert alignment.scale.item() == pytest.approx(2.25, rel=1e-4)
    ground_truth = scene.trajectories_world[
        correspondences.query_times, correspondences.trajectory_indices
    ]
    expected = (
        (ground_truth - alignment.apply_points(predicted_anchor))
        * float(scene.track_upscaling_factor)
    ).numpy()

    # Not vacuous: the pointmap is read at the rounded pixel, so two of the
    # three fixture queries carry a nonzero anchor error.
    assert np.abs(expected).max() > 0
    np.testing.assert_allclose(
        on["pred"] - off["pred"],
        # Every timestep shifts by the same per-query delta.
        np.broadcast_to(expected[None], on["pred"].shape),
        # The scaled leg's off arm rides a 2.25-scale round trip in fp32.
        atol=1e-5 if gauge == "identity" else 1e-4,
    )
    for key in PREDICTION_KEYS:
        if key != "pred":
            assert np.array_equal(on[key], off[key]), key


def test_the_ground_truth_anchor_matches_an_exact_reconstruction(
    tmp_path, monkeypatch
):
    """gt-anchored equals off when the reconstruction is exact; oracle differs.

    The scaled fixture's pointmaps are the exact gauge image of the anchor's
    GT-depth unprojection, so the off curve's anchor contribution
    apply_points(pointmap[row, col]) IS the pixel's unprojection up to the
    fit residual, and the gt-anchor curve plants that unprojection directly;
    both arms then add the same transformed displacement.  The oracle curve
    stays away by the pixel quantisation, which proves the gt-equals-off
    identity is geometric and not the flag failing to reach the writer.  At
    scale 2.25 the pre-fix composition would push the world-frame gt anchor
    through apply_points and land scene magnitudes from the off curve.
    """

    scene = _cpu_eval_scene(monkeypatch, gauge="scaled")
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)
    plan = plan_record(_record(seq_name="0000"), budget=48, stride=2)

    bundles = {}
    metrics = {}
    for step, kwargs in (
        (1, {}),
        (2, {"eval_query_anchor_source": "gt_depth"}),
        (3, {"eval_query_anchor_source": "query_position"}),
    ):
        metrics[step] = train_cli.evaluate_held_out(
            model=model,
            plans=[plan],
            scene_provider=lambda _plan: scene,
            precision="32",
            huber_delta_m=0.05,
            step=step,
            output_dir=tmp_path / "out",
            query_anchors=["0:0"],
            confidence_alpha=_EVAL_ALPHA,
            query_anchor_source="predicted",
            **kwargs,
        )
        bundles[step] = dict(
            np.load(tmp_path / "out" / "eval" / f"step-{step}" / "pred" / "0000.npz")
        )
    off, gt, oracle = bundles[1], bundles[2], bundles[3]

    np.testing.assert_allclose(gt["pred"], off["pred"], atol=1e-4)
    assert not np.allclose(oracle["pred"], off["pred"], atol=1e-4)
    for key in PREDICTION_KEYS:
        if key != "pred":
            assert np.array_equal(gt[key], off[key]), key
            assert np.array_equal(oracle[key], off[key]), key

    # The bundle rides _prediction_columns' anchor_frame; these two ride the
    # loss calls' query_anchor_frame, one per eval arm. metric_error_m reduces
    # over the main arm alone and position_loss_shuffled is all the shuffled
    # arm feeds, so neither assertion covers the other. Not an equality: fp32
    # leaves a residual up to ~4e-6 at these magnitudes, and 1e-4 keeps an
    # order of magnitude of headroom.
    off_metrics, gt_metrics = metrics[1], metrics[2]
    assert abs(gt_metrics["metric_error_m"] - off_metrics["metric_error_m"]) < 1e-4
    assert (
        abs(
            gt_metrics["position_loss_shuffled"]
            - off_metrics["position_loss_shuffled"]
        )
        < 1e-4
    )


def test_the_written_occlusion_is_not_the_inverted_ground_truth(tmp_path, monkeypatch):
    """The end-to-end twin of the schema regression test.

    `occ` was `~visible_tn` and `gt_vis_any` was `visible_tn`, so every figure these
    bundles ever produced was scored with oracle visibility. Asserted through the
    real `evaluate_held_out` rather than the builder alone, because the defect lived
    in the trainer's call and not in the schema.
    """

    # Hidden in BOTH cameras, so `gt_vis_any` -- which reduces cameras with `any` --
    # is genuinely mixed; hiding it in one leaves the fused row True and the oracle
    # `occ` uniformly False, which would let the comparison below pass against the
    # very defect it exists to catch. At time 2, not at the anchor time, so the
    # query stays eligible and the track still reaches the bundle.
    scene = _step_scene(monkeypatch, invisible=((0, 2, 2), (1, 2, 2)))
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)

    train_cli.evaluate_held_out(
        model=model,
        plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=2,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
    )

    loaded = np.load(tmp_path / "out" / "eval" / "step-2" / "pred" / "0000.npz")
    occ, conf, tau = loaded["occ"], loaded["conf"], loaded["tau"]
    visible = loaded["gt_vis_any"]

    # Both sides non-degenerate, or the inequality could hold for the wrong reason.
    assert occ.any() and not occ.all(), "the fake's confidence must straddle tau"
    assert visible.any() and not visible.all(), "the fixture must occlude something"
    assert not np.array_equal(occ, ~visible)
    np.testing.assert_array_equal(occ, ~(conf >= tau))
    assert tau == pytest.approx(_EVAL_TAU)


def test_a_position_only_run_writes_a_sweepable_bundle_with_no_operating_point(
    tmp_path, monkeypatch
):
    """`--confidence_weight 0` resolves no alpha, so there is no threshold to write.

    The bundle must still be well formed and still carry the model's own confidence
    -- an unsupervised channel is a true measurement -- but it carries no `occ`,
    because an all-occluded array would be scored by the cluster's existing guards
    and would report a real-looking OA that means nothing.
    """

    scene = _cpu_eval_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=4,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=None,
        query_anchor_source="predicted",
    )

    assert metrics["confidence_alpha"] is None
    assert metrics["confidence_tau"] is None
    assert metrics["per_scene"][0]["predicted_occluded_fraction"] is None

    loaded = np.load(tmp_path / "out" / "eval" / "step-4" / "pred" / "0000.npz")
    assert set(loaded.files) == set(UNTHRESHOLDED_PREDICTION_KEYS)
    assert np.isnan(loaded["tau"]) and np.isnan(loaded["confidence_alpha"])
    # The artifact that makes the file worth keeping: a real, varying channel to
    # sweep a threshold over downstream.
    assert np.isfinite(loaded["conf"]).all() and loaded["conf"].std() > 0


def test_the_eval_writes_one_threshold_from_the_runs_own_alpha(tmp_path, monkeypatch):
    """tau belongs to the RUN, so every scene of a step is written at the same one.

    A per-scene threshold would make the scenes inside a single eval point
    incomparable with each other -- the finer-grained version of separating a figure
    from the threshold that produced it.
    """

    good = _cpu_eval_scene(monkeypatch)
    height, width = good.views[0]["img"].shape[-2:]
    model = _FakeArc(good.num_observations, height, width)

    train_cli.evaluate_held_out(
        model=model,
        plans=[
            plan_record(_record(seq_name="0000"), budget=48, stride=2),
            plan_record(_record(seq_name="0001"), budget=48, stride=2),
        ],
        scene_provider=lambda _plan: good,
        precision="32",
        huber_delta_m=0.05,
        step=6,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
    )

    directory = tmp_path / "out" / "eval" / "step-6" / "pred"
    first = np.load(directory / "0000.npz")
    second = np.load(directory / "0001.npz")

    assert first["tau"] == second["tau"] == np.float32(_EVAL_TAU)
    assert first["tau"] == first["confidence_alpha"] / first["tau_distance_m"]


def test_a_raw_prediction_without_a_confidence_channel_is_refused(monkeypatch):
    """The old `conf_track_multi is None -> ones_like` fallback wrote a fiction.

    An all-ones confidence thresholds to a bundle claiming the model called every
    point visible, indistinguishable in the file from a real saturated model.
    `Arc._forward` sets `track_multi` and `conf_track_multi` in the same branch, so
    the only caller the fallback could ever have served was a malformed one.
    """

    from arc.training import DetachedSim3, build_anchor_correspondences

    scene = _cpu_eval_scene(monkeypatch)
    correspondences, _ = build_anchor_correspondences(scene)
    height, width = scene.views[0]["img"].shape[-2:]
    raw = {
        "track_multi": torch.zeros(
            1, 1, scene.num_observations, height, width, 3
        ),
        "track_query_idx": scene.track_query_observation_slots.clone(),
    }

    with pytest.raises(KeyError, match="conf_track_multi"):
        train_cli._prediction_columns(
            raw,
            scene,
            correspondences,
            DetachedSim3(torch.tensor(1.0), torch.eye(3), torch.zeros(3)),
            torch.zeros(correspondences.count, 3),
        )


def test_the_eval_restores_rng_and_module_modes(tmp_path, monkeypatch):
    """Work-order test 5's mechanism, at the level it actually operates.

    The eval must leave no trace: it consumes randomness and calls
    ``model.eval()``, and the step loop deliberately leaves ``head``/``cam_dec``
    in eval() while the root trains. Restoring the root alone would silently
    re-enable the frozen heads' training behaviour for every step after the
    first eval.
    """

    scene = _cpu_eval_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)
    model.train()
    model.head.eval()
    model.cam_dec.eval()
    before = {name: module.training for name, module in model.named_modules()}
    torch.manual_seed(1234)
    state = torch.random.get_rng_state()

    train_cli.evaluate_held_out(
        model=model,
        plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=1,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
        emit_predictions=False,
    )

    assert {name: module.training for name, module in model.named_modules()} == before
    assert torch.equal(torch.random.get_rng_state(), state)


# ----------------------------------------------------- the held-out readouts ---


# The run-level readout keys, in the order the eval appends them after
# per_scene; only the two anchor-source keys follow them.
_READOUT_KEYS = (
    "anchor_error_m",
    "anchor_error_m_by_camera",
    "base_ratio",
    "base_ratio_by_camera",
    "alignment_scale_over_baseline_scale",
    "relative_rotation_deg",
    "relative_center_error_m",
)
# The live anchor count on a four-camera window, one anchor per camera at time
# 0, listed out of camera order so a readout re-sorted anywhere fails; the
# reference stays camera 0.
_FOUR_CAMERA_WINDOW = dict(
    view_count=4,
    cameras=(0, 1, 2, 3),
    query_anchors=((0, 0), (3, 0), (1, 0), (2, 0)),
)
_FOUR_ANCHOR_SPEC = ["0:0", "3:0", "1:0", "2:0"]


def _baseline_scaled_reconstruction(scene, factors):
    """Ground-truth depth and cameras, each camera's centres moved along its
    baseline from the reference anchor's by ``factors[camera]`` (1 if absent)."""

    raw = _ground_truth_raw_reconstruction(scene)
    pose_encoding = raw["pose_enc"].clone()
    reference = pose_encoding[0, scene.query_observation_slot, :3].clone()
    for observation in scene.observations:
        factor = factors.get(observation.camera, 1.0)
        pose_encoding[0, observation.slot, :3] = reference + factor * (
            pose_encoding[0, observation.slot, :3] - reference
        )
    return {"depth": raw["depth"], "pose_enc": pose_encoding}


class _GroundTruthPoseArc(_FakeArc):
    """_FakeArc reconstructing each scene's own depth and cameras.

    The base fake's zero quaternion turns every drift rotation NaN, which no
    readout assertion survives. This returns each scene's ground-truth
    reconstruction with its cameras moved along their baselines by that
    scene's factors, chosen by the views the forward receives -- and a rig
    moved three times as far for views that are no scene's own, which are the
    shuffled arm's copies, so a drift report read off that arm cannot equal
    the plain arm's.
    """

    def __init__(self, scenes, factors):
        height, width = scenes[0].views[0]["img"].shape[-2:]
        super().__init__(scenes[0].num_observations, height, width)
        self.reconstructions = {
            id(scene.views): _baseline_scaled_reconstruction(scene, scene_factors)
            for scene, scene_factors in zip(scenes, factors)
        }
        self.last_views = None

    def forward(self, views, **kwargs):
        self.last_views = views
        return super().forward(views, **kwargs)

    def reconstruct(self, feats, images):
        own = self.reconstructions.get(id(self.last_views))
        if own is None:
            own = next(iter(self.reconstructions.values()))
            pose_encoding = own["pose_enc"].clone()
            pose_encoding[0, :, :3] *= 3.0
            return {"depth": own["depth"].clone(), "pose_enc": pose_encoding}
        return {key: value.clone() for key, value in own.items()}


def _own_anchor_errors(scene):
    """The model's own anchor error per anchor, built as the oracle test builds it.

    The fixture plants the pointmaps, so ``{}`` serves the fit and the gather
    exactly as the eval's raw output does; float64 throughout, as the
    readout's contract states.
    """

    from arc.training import (
        build_anchor_correspondences,
        fit_scene_sim3,
        gather_query_anchor_points,
    )

    correspondences, _ = build_anchor_correspondences(scene)
    alignment, _ = fit_scene_sim3({}, scene)
    predicted, frame = gather_query_anchor_points({}, scene, correspondences)
    assert frame == "model"
    truth = scene.trajectories_world[
        correspondences.query_times, correspondences.trajectory_indices
    ].double()
    stored = alignment.to(device=torch.device("cpu"), dtype=torch.float64).apply_points(
        predicted.double()
    )
    distances = (
        torch.linalg.vector_norm(stored - truth, dim=-1)
        * float(scene.track_upscaling_factor)
    ).numpy()
    slots = correspondences.query_slots.numpy()
    return {
        f"{camera}:{time}": distances[slots == index]
        for index, (camera, time) in enumerate(scene.query_anchors)
    }


def _expected_summary(values):
    """The four fields the eval must report over ``values``; None-filled when empty."""

    if values.size == 0:
        return {"median": None, "mean": None, "p90": None, "count": 0}
    return {
        "median": pytest.approx(float(np.median(values)), rel=1e-9),
        "mean": pytest.approx(float(np.mean(values)), rel=1e-9),
        "p90": pytest.approx(float(np.percentile(values, 90.0)), rel=1e-9),
        "count": int(values.size),
    }


@pytest.mark.parametrize("emit_predictions", (True, False))
def test_the_eval_reports_the_camera_baseline_and_the_anchor_error(
    tmp_path, monkeypatch, emit_predictions
):
    """The readouts every arm is judged on, per scene and pooled, at four anchors.

    Two scenes at the live anchor count: one steers its rows onto cameras 1
    and 3 and leaves anchors 0:0 and 2:0 empty, the other leaves every row on
    the reference, so the pooled median is not the median of the per-scene
    medians. Each scene's cameras sit along their baselines at that scene's
    own factors, read through the scaled gauge's Sim(3), so every base_ratio
    is 2.25 times its factor; the shuffled arm sees a different rig. The spec
    is out of camera order, so every key order below is spec order and not a
    sort. Run with and without bundles: the readouts must not ride the
    writer's branch.
    """

    from arc.training import fit_scene_sim3, reconstruction_drift_report

    scenes = {
        "0000": _cpu_eval_scene(
            monkeypatch,
            gauge="scaled",
            invisible=_steered_to({0: 3, 1: 3, 2: 1}),
            **_FOUR_CAMERA_WINDOW,
        ),
        "0001": _cpu_eval_scene(monkeypatch, gauge="scaled", **_FOUR_CAMERA_WINDOW),
    }
    factors = ({1: 0.9, 2: 1.25, 3: 0.6}, {1: 1.1, 2: 0.8, 3: 0.7})
    model = _GroundTruthPoseArc(list(scenes.values()), factors)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[
            plan_record(_record(seq_name=name), budget=48, stride=2)
            for name in scenes
        ],
        scene_provider=lambda plan: scenes[plan.seq_name],
        precision="32",
        huber_delta_m=0.05,
        step=6,
        output_dir=tmp_path / "out",
        query_anchors=_FOUR_ANCHOR_SPEC,
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
        emit_predictions=emit_predictions,
    )

    rows = {}
    for entry, (name, scene), scene_factors in zip(
        metrics["per_scene"], scenes.items(), factors
    ):
        assert entry["scene"] == name
        # Appended last, so every field before them keeps its place.
        assert list(entry)[-2:] == ["drift", "anchor_error_m"]
        alignment, _ = fit_scene_sim3({}, scene)
        assert entry["drift"] == reconstruction_drift_report(
            model.reconstructions[id(scene.views)], scene, alignment
        )
        assert entry["drift"]["base_ratio"]["0:0"] is None
        for camera, factor in scene_factors.items():
            assert entry["drift"]["base_ratio"][f"{camera}:0"] == pytest.approx(
                2.25 * factor, rel=1e-5
            )
        rows[name] = _own_anchor_errors(scene)
        assert list(entry["anchor_error_m"]) == _FOUR_ANCHOR_SPEC
        assert entry["anchor_error_m"] == {
            key: _expected_summary(values) for key, values in rows[name].items()
        }

    # Not vacuous: two of the steered scene's anchors are empty, and pooling
    # the rows is far from taking the median of each scene's median.
    assert [rows["0000"][key].size for key in _FOUR_ANCHOR_SPEC] == [0, 2, 1, 0]
    assert [rows["0001"][key].size for key in _FOUR_ANCHOR_SPEC] == [3, 0, 0, 0]
    pooled = np.concatenate(
        [values for scene_rows in rows.values() for values in scene_rows.values()]
    )
    per_scene_medians = [
        np.median(np.concatenate(list(scene_rows.values())))
        for scene_rows in rows.values()
    ]
    assert abs(np.median(pooled) - np.median(per_scene_medians)) > 0.5

    # Appended after per_scene, and followed only by the two anchor-source
    # keys and then the two eval-only keys appended after them, so every
    # earlier key kept its position.
    assert list(metrics)[-len(_READOUT_KEYS) - 4 : -4] == list(_READOUT_KEYS)
    assert list(metrics)[-4:] == [
        "query_anchor_source",
        "eval_query_anchor_source",
        "eval_query_anchors",
        "eval_benchmark",
    ]
    # Null without either flag.
    assert metrics["eval_query_anchors"] is None
    assert metrics["eval_benchmark"] is None
    # Cameras in first-seen order, which is spec order.
    assert list(metrics["anchor_error_m_by_camera"]) == ["0", "3", "1", "2"]
    assert list(metrics["base_ratio_by_camera"]) == ["0", "3", "1", "2"]
    assert metrics["anchor_error_m"] == _expected_summary(pooled)
    assert metrics["anchor_error_m_by_camera"] == {
        str(camera): _expected_summary(
            np.concatenate([scene_rows[f"{camera}:0"] for scene_rows in rows.values()])
        )
        for camera in range(4)
    }
    ratios = {
        camera: [2.25 * scene_factors[camera] for scene_factors in factors]
        for camera in (1, 2, 3)
    }
    assert metrics["base_ratio"] == {
        "median": pytest.approx(
            float(np.median([ratio for values in ratios.values() for ratio in values])),
            rel=1e-5,
        ),
        "count": 6,
    }
    assert metrics["base_ratio_by_camera"] == {
        "0": None,
        **{
            str(camera): pytest.approx(float(np.median(values)), rel=1e-5)
            for camera, values in ratios.items()
        },
    }
    poses = [entry["drift"]["pose"] for entry in metrics["per_scene"]]
    assert metrics["alignment_scale_over_baseline_scale"] == pytest.approx(
        float(
            np.median(
                [
                    entry["alignment_scale"] / pose["baseline_scale"]
                    for entry, pose in zip(metrics["per_scene"], poses)
                ]
            )
        ),
        rel=1e-12,
    )
    # Exactly zero, not merely small: the ground-truth cameras share one
    # rotation, and a zero must still count as a scene's contribution.
    assert metrics["relative_rotation_deg"] == 0.0
    assert metrics["relative_center_error_m"] == pytest.approx(
        float(
            np.mean([pose["relative_center_error_m"]["cross_camera"]["mean"] for pose in poses])
        ),
        rel=1e-12,
    )
    written = json.loads(
        (tmp_path / "out" / "eval" / "step-6" / "metrics.json").read_text()
    )
    assert written == metrics


def test_the_anchor_readout_reads_the_models_own_anchor_under_either_diagnostic(
    tmp_path, monkeypatch
):
    """Ground truth may anchor the scored tracks; the readout stays the model's.

    On the steered window the model's own anchor at a camera-k pixel is the
    reference camera's planted pointmap, about k metres from the truth, while
    either ground-truth source's anchor is the truth to within a pixel, so a
    readout of the scored anchor would collapse toward zero. The scored loss
    must move, or the source never reached the scoring at all.
    """

    scene = _cpu_eval_scene(
        monkeypatch,
        gauge="scaled",
        invisible=_steered_to({0: 3, 1: 3, 2: 1}),
        **_FOUR_CAMERA_WINDOW,
    )
    model = _GroundTruthPoseArc([scene], ({1: 0.9, 2: 1.25, 3: 0.6},))
    plan = plan_record(_record(seq_name="0000"), budget=48, stride=2)

    entries = []
    for step, flags in enumerate(
        (
            {},
            {"eval_query_anchor_source": "query_position"},
            {"eval_query_anchor_source": "gt_depth"},
        )
    ):
        metrics = train_cli.evaluate_held_out(
            model=model,
            plans=[plan],
            scene_provider=lambda _plan: scene,
            precision="32",
            huber_delta_m=0.05,
            step=step,
            output_dir=tmp_path / "out",
            query_anchors=_FOUR_ANCHOR_SPEC,
            confidence_alpha=_EVAL_ALPHA,
            query_anchor_source="predicted",
            emit_predictions=False,
            **flags,
        )
        entries.append(metrics["per_scene"][0])

    plain = entries[0]
    assert plain["anchor_error_m"]["3:0"]["median"] > 2.0
    for entry in entries[1:]:
        assert entry["anchor_error_m"] == plain["anchor_error_m"]
        assert entry["drift"] == plain["drift"]
        assert entry["position_loss"] != plain["position_loss"]


def _inert_readouts(monkeypatch, calls):
    """Both readouts replaced by recording stubs returning empty, well-formed values."""

    import arc.training as training_package

    def drift(*args, **kwargs):
        calls.append("drift")
        return {
            "depth": {},
            "pose": {
                "baseline_scale": None,
                "relative_rotation_deg": {"cross_camera": None, "static_camera": None},
                "relative_center_error_m": {"cross_camera": None, "static_camera": None},
            },
            "base_ratio": {},
        }

    def anchor_errors(*args, **kwargs):
        calls.append("anchor_errors")
        return {}

    monkeypatch.setattr(training_package, "reconstruction_drift_report", drift)
    monkeypatch.setattr(training_package, "query_anchor_errors", anchor_errors)


@pytest.mark.parametrize(
    "arm", ("one_anchor", "two_anchors_oracle", "merged_ground_truth")
)
def test_the_readouts_leave_every_existing_eval_figure_unchanged(
    tmp_path, monkeypatch, arm
):
    """Both code paths in one test: the readouts change nothing they did not add.

    The eval runs as it is and again with both readouts stubbed inert; every
    key that predates them must match in value and in order, at the top level
    and in each scene's entry, and the bundle byte for byte. Each run must
    leave every RNG stream where it found it, which covers the pooled
    aggregates computed after the eval's own restore. The stubs record their
    calls, so the second run cannot pass by never reaching them.
    """

    if arm == "two_anchors_oracle":
        scene = _step_scene(
            monkeypatch, query_anchors=((0, 0), (1, 0)), invisible=((0, 0, 2),)
        )
        spec, views_per_time = ["0:0", "1:0"], 1
        flags = {"eval_query_anchor_source": "query_position"}
    elif arm == "merged_ground_truth":
        scene = _cpu_eval_scene(monkeypatch)
        spec, views_per_time = ["0:0"], 2
        flags = {"merge_synchronized_slots": True, "eval_query_anchor_source": "gt_depth"}
    else:
        scene = _cpu_eval_scene(monkeypatch)
        spec, flags, views_per_time = ["0:0"], {}, 1
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(
        scene.num_observations, height, width, views_per_time=views_per_time
    )
    plan = plan_record(_record(seq_name="0000"), budget=48, stride=2)

    def evaluate(directory):
        before = capture_rng_state()
        metrics = train_cli.evaluate_held_out(
            model=model,
            plans=[plan],
            scene_provider=lambda _plan: scene,
            precision="32",
            huber_delta_m=0.05,
            step=5,
            output_dir=tmp_path / directory,
            query_anchors=spec,
            confidence_alpha=_EVAL_ALPHA,
            query_anchor_source="predicted",
            **flags,
        )
        _assert_same_rng_state(capture_rng_state(), before)
        bundle = tmp_path / directory / "eval" / "step-5" / "pred" / "0000.npz"
        return metrics, bundle.read_bytes()

    def existing(metrics):
        kept = {key: value for key, value in metrics.items() if key not in _READOUT_KEYS}
        kept["per_scene"] = [
            {
                key: value
                for key, value in entry.items()
                if key not in ("drift", "anchor_error_m")
            }
            for entry in metrics["per_scene"]
        ]
        return kept

    real, real_bundle = evaluate("real")
    calls: list[str] = []
    _inert_readouts(monkeypatch, calls)
    stubbed, stubbed_bundle = evaluate("stubbed")

    assert calls == ["drift", "anchor_errors"]
    assert list(existing(real)) == list(existing(stubbed))
    assert [list(entry) for entry in existing(real)["per_scene"]] == [
        list(entry) for entry in existing(stubbed)["per_scene"]
    ]
    assert existing(real) == existing(stubbed)
    assert real_bundle == stubbed_bundle


def test_the_readout_aggregates_pool_rows_and_follow_the_none_rules():
    """Each run-level readout is its definition, and None when nothing fed it.

    Hand-built scenes, so every plausible alternative lands elsewhere: the
    pooled anchor-error median (10) is not the median of the per-scene
    medians (5), and no camera's median equals its mean; base_ratio pools
    camera 1's two anchors, counts a collapsed camera's 0.0, and keeps camera
    12 apart from camera 1; the scale ratio is alignment over baseline, keeps
    a mirrored rig's negative value and skips a missing or zero
    baseline_scale; and the pose figures average each scene's cross_camera
    MEAN -- never static_camera, never max -- over the scenes that have one,
    each figure on its own say. A one-anchor run, with rows but no ratio,
    still pools its rows; and a NaN row reaches every statistic rather than
    hiding inside a median.
    """

    aggregates = train_cli._readout_aggregates

    def scene(*, alignment_scale, baseline_scale, ratios, rotation, center):
        return {
            "alignment_scale": alignment_scale,
            "drift": {
                "pose": {
                    "baseline_scale": baseline_scale,
                    "relative_rotation_deg": rotation,
                    "relative_center_error_m": center,
                },
                "base_ratio": ratios,
            },
        }

    def figure(cross, static=None):
        return {"cross_camera": cross, "static_camera": static}

    nothing = dict.fromkeys(_READOUT_KEYS)
    assert list(aggregates([], [])) == list(_READOUT_KEYS)
    assert aggregates([], []) == nothing
    # Scored, but feeding nothing: no ratio, no baseline fit, no cross-camera
    # slot (a static one is no stand-in), and an anchor without rows.
    silent = scene(
        alignment_scale=2.0,
        baseline_scale=None,
        ratios={"0:0": None},
        rotation=figure(None, {"mean": 3.0, "max": 4.0}),
        center=figure(None),
    )
    assert aggregates([silent], [{"0:0": np.empty(0)}]) == nothing
    # A zero baseline_scale has no reciprocal: skipped, never divided by.
    zero = scene(
        alignment_scale=2.0,
        baseline_scale=0.0,
        ratios={"0:0": None},
        rotation=figure(None),
        center=figure(None),
    )
    assert aggregates([zero], [{"0:0": np.empty(0)}]) == nothing
    # A one-anchor run: rows but no ratio anywhere. Each readout keeps its own
    # gate, so the rows still pool and the ratios stay None.
    lone = aggregates([silent], [{"0:0": np.array([0.25, 0.5])}])
    assert lone["anchor_error_m"] == {
        "median": 0.375,
        "mean": 0.375,
        "p90": pytest.approx(0.475),
        "count": 2,
    }
    assert lone["anchor_error_m_by_camera"] == {"0": lone["anchor_error_m"]}
    assert lone["base_ratio"] is None
    assert lone["base_ratio_by_camera"] is None
    # A NaN row reaches every statistic, so a broken anchor cannot hide.
    summary = train_cli._distance_summary(np.array([1.0, np.nan, 3.0]))
    assert summary["count"] == 3
    assert all(np.isnan(summary[key]) for key in ("median", "mean", "p90"))

    entries = [
        scene(
            alignment_scale=2.0,
            baseline_scale=4.0,
            ratios={"0:0": None, "1:0": 0.5, "1:4": 0.9, "12:0": 1.5},
            rotation=figure({"mean": 1.0, "max": 7.0}, {"mean": 50.0, "max": 60.0}),
            center=figure({"mean": 0.1, "max": 0.9}, {"mean": 5.0, "max": 6.0}),
        ),
        scene(
            alignment_scale=3.0,
            baseline_scale=1.0,
            ratios={"0:0": None, "1:0": 0.7, "1:4": 0.0, "12:0": None},
            rotation=figure({"mean": 10.0, "max": 11.0}),
            center=figure({"mean": 0.2, "max": 0.3}),
        ),
        scene(
            alignment_scale=5.0,
            baseline_scale=0.5,
            ratios={"0:0": None, "1:0": 3.0, "1:4": 0.8, "12:0": 1.1},
            rotation=figure({"mean": 4.0, "max": 9.0}),
            center=figure({"mean": 0.9, "max": 1.0}),
        ),
        # A mirrored rig whose centres have no cross-camera figure while its
        # rotations do: the two pose figures each count the scenes they have.
        scene(
            alignment_scale=3.0,
            baseline_scale=-2.0,
            ratios={"0:0": None},
            rotation=figure({"mean": 2.0, "max": 2.5}),
            center=figure(None),
        ),
        zero,
    ]
    rows = [
        {
            "0:0": np.array([1.0]),
            "1:0": np.array([2.0, 10.0]),
            "1:4": np.array([8.0]),
            "12:0": np.empty(0),
        },
        {
            "0:0": np.array([20.0, 30.0, 100.0]),
            "1:0": np.empty(0),
            "1:4": np.empty(0),
            "12:0": np.array([40.0]),
        },
        {
            "0:0": np.empty(0),
            "1:0": np.array([5.0]),
            "1:4": np.empty(0),
            "12:0": np.empty(0),
        },
        {"0:0": np.empty(0)},
        {"0:0": np.empty(0)},
    ]

    assert aggregates(entries, rows) == {
        "anchor_error_m": {
            "median": 10.0,
            "mean": 24.0,
            "p90": pytest.approx(52.0),
            "count": 9,
        },
        "anchor_error_m_by_camera": {
            "0": {"median": 25.0, "mean": 37.75, "p90": pytest.approx(79.0), "count": 4},
            "1": {"median": 6.5, "mean": 6.25, "p90": pytest.approx(9.4), "count": 4},
            "12": {"median": 40.0, "mean": 40.0, "p90": 40.0, "count": 1},
        },
        # Eight ratios, the collapsed camera's 0.0 among them.
        "base_ratio": {"median": pytest.approx(0.85), "count": 8},
        "base_ratio_by_camera": {
            "0": None,
            "1": pytest.approx(0.75),
            "12": pytest.approx(1.3),
        },
        # 0.5, 3, 10 and the mirrored -1.5; the zero-baseline scene is skipped.
        "alignment_scale_over_baseline_scale": 1.75,
        "relative_rotation_deg": 4.25,
        "relative_center_error_m": pytest.approx(0.4),
    }


# ---------------------------------------------------------- the device seam ---


def test_the_cuda_wrapper_moves_the_views_when_cuda_is_present(monkeypatch):
    """F3 was "a function is never called", so this asserts a call, not a device.

    Asserting tensor placement would be vacuous on a CPU box, where cpu == cpu
    passes whether or not the move happened.
    """

    moved = []
    monkeypatch.setattr(train_cli, "move_views_to_cuda", moved.append)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    scene = SimpleNamespace(views=[{"img": torch.zeros(1)}])

    loaded = train_cli.cuda_scene_provider(lambda plan: scene)(object())

    assert loaded is scene, "the cache stores and fingerprints whatever this returns"
    assert len(moved) == 1 and moved[0] is scene.views


def test_the_cuda_wrapper_is_a_no_op_without_cuda(monkeypatch):
    """Which is what keeps every CPU test working once the wrap is wired in."""

    moved = []
    monkeypatch.setattr(train_cli, "move_views_to_cuda", moved.append)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    scene = SimpleNamespace(views=[{"img": torch.zeros(1)}])

    assert train_cli.cuda_scene_provider(lambda plan: scene)(object()) is scene
    assert moved == []


def test_run_training_wraps_its_provider(tmp_path, monkeypatch):
    """The wiring, which the two tests above cannot see.

    If ``run_training`` stopped wrapping, both of them would still pass -- the
    move is skipped on CPU either way. Faking availability is what makes the
    branch reachable here, so this pins the call site rather than arguing about
    it.
    """

    moved = []
    monkeypatch.setattr(train_cli, "move_views_to_cuda", moved.append)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    model = _toy_model()
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    # A distinct views list per scene, so the count below cannot be satisfied by
    # one scene being moved repeatedly.
    train_cli.run_training(
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=4),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name, views=[]),
        step_fn=_recording_step([]),
        output_dir=tmp_path,
    )

    assert len(moved) == 4, "one move per scene load, through the loop's own cache"


# ------------------------------------------------- scene-load failure policy ---


def _failing_provider(bad_names):
    def load(plan):
        if plan.seq_name in bad_names:
            raise SceneProviderError(
                f"scene {plan.seq_name!r} is not in the pool at '/root' (0 scenes)"
            )
        return SimpleNamespace(name=plan.seq_name, views=[])

    return load


def test_one_unloadable_scene_skips_its_step_without_ending_the_run(tmp_path):
    """Over 4956 scenes a single bad one must not end a two-day allocation.

    And the step counter still ADVANCES: the whole premise is a curve that
    overlays MVTracker's step for step, so putting the next plan's scene at this
    step would desynchronise the two runs permanently. Losing one sample does not.
    """

    recorded = []
    model = _toy_model()
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    plans = _plans(4)

    result = train_cli.run_training(
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=plans,
        args=_loop_args(tmp_path, num_steps=4),
        scene_provider=_failing_provider({plans[1].seq_name}),
        step_fn=_recording_step(recorded),
        output_dir=tmp_path,
    )

    assert result["completed_steps"] == 4, "the run reaches its full step count"
    assert result["scene_load_skips"] == {"scene_absent": 1}
    # The surviving steps keep their ORIGINAL numbers -- 1 is missing, not
    # backfilled by what would otherwise have been step 2.
    assert [entry.step for entry in recorded] == [0, 2, 3]


def test_a_wholly_unloadable_pool_aborts_with_the_tally(tmp_path):
    """Skipping must not become "silently do nothing for two days".

    This is the shape a wrong --data_root takes, and the shape an inherited
    max_videos=30 cap took: every step advancing, no gradients, a summary that
    reads as a completed run.
    """

    plans = _plans(4)
    model = _toy_model()
    with pytest.raises(RuntimeError, match=r"consecutive steps could not load"):
        train_cli.run_training(
            model=model,
            optimizer=torch.optim.AdamW(
                [{"params": list(model.parameters()), "lr": 1e-3}]
            ),
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            plans=plans,
            args=_loop_args(tmp_path, num_steps=4, max_consecutive_scene_skips=3),
            scene_provider=_failing_provider({plan.seq_name for plan in plans}),
            step_fn=_recording_step([]),
            output_dir=tmp_path,
        )


def test_the_skip_causes_are_distinguished(tmp_path):
    """A single "failed" count reports a broken root and a bad scene alike."""

    absent = SceneProviderError("scene '0001' is not in the pool at '/root' (0 scenes)")
    small = SceneProviderError("scene '0002': only 3 eligible tracks, below ...")

    assert train_cli.scene_skip_cause(absent) == "scene_absent"
    assert train_cli.scene_skip_cause(small) == "pool_too_small"
    assert train_cli.scene_skip_cause(SceneProviderError("unrecognised")) == "other"


def test_val_scenes_without_a_val_root_is_refused_at_parse_time(tmp_path, monkeypatch, capsys):
    """Refused through the CLI, not just by the function that would have raised.

    Two things this pins that a direct call on the helper cannot. It must be a
    clean ``parser.error`` -- exit 2 with a message -- rather than an unhandled
    traceback, which is what it was when the check lived where the plans are
    built, outside main()'s ValueError handler. And it must fire BEFORE
    ``Arc.from_pretrained(...).to("cuda")``, or a cluster job burns a full model
    load to be told a flag is missing. Reaching that load would need a manifest,
    a checkpoint dir and a GPU, none of which exist here -- so the SystemExit
    arriving at all is the proof that nothing downstream ran.
    """

    scenes = tmp_path / "val.json"
    scenes.write_text(json.dumps(["0000"]))
    monkeypatch.setattr(
        sys, "argv",
        ["train_temporal_tracking.py", "--manifest", str(tmp_path / "m.jsonl"),
         "--val_scenes_file", str(scenes)],
    )

    with pytest.raises(SystemExit) as exit_info:
        train_cli.main()

    assert exit_info.value.code == 2
    assert "--val_scenes_file needs --val_data_root" in capsys.readouterr().err


def test_the_val_flag_pair_is_checked_by_the_argument_validator(tmp_path):
    """And the unit underneath, so the message itself is pinned."""

    args = _validator_args(tmp_path, val_scenes_file="val.json", val_data_root=None)

    with pytest.raises(ValueError, match="--val_scenes_file needs --val_data_root"):
        train_cli._validate_args(args)

    args.val_data_root = "/held/out/dir"
    train_cli._validate_args(args)


def test_the_depth_clip_defaults_to_the_paired_runs_value_and_is_a_float():
    """The flag exists so the mirrored value is visible, not buried in a dict.

    24 is not this project's number -- it is configs/train.yaml's
    datasets.train.kubric_max_depth in the mvtracker checkout. A run that has to
    match a different paired run needs to say so on the command line, and a run
    that matched should be able to prove it from its own artifacts.
    """

    args = train_cli.build_arg_parser().parse_args(["--manifest", "m.jsonl"])
    assert args.kubric_max_depth == 24.0
    assert isinstance(args.kubric_max_depth, float)

    override = train_cli.build_arg_parser().parse_args(
        ["--manifest", "m.jsonl", "--kubric_max_depth", "12.5"]
    )
    assert override.kubric_max_depth == 12.5


def test_the_held_out_set_is_proved_reachable_before_the_first_step(tmp_path):
    """A bad held-out root must die at step 0, not at the first eval.

    evaluate_held_out loads through its own call, outside the step loop's skip
    policy, so an unreachable val scene ends the run -- at --eval_every 500 that
    is hours into a two-day allocation. The preflight also exercises the CUDA
    move against the real provider before any training time is spent.
    """

    loaded = []

    def provider(plan):
        loaded.append(plan.seq_name)
        if plan.seq_name == "val-bad":
            raise SceneProviderError(f"scene {plan.seq_name!r} is not in the pool")
        return SimpleNamespace(name=plan.seq_name, views=[])

    val = [
        StepPlan(
            step=-1, seq_name=name, data_root="/val", cameras=(0, 1), times=(0, 2),
            frame_start=0, seq_len=4, stride=2, time_bound="budget",
            track_indices=(), scene_transform=None, depth_type=None,
            real_len=None,
        )
        for name in ("val-bad",)
    ]
    model = _toy_model()

    with pytest.raises(SceneProviderError, match="not in the pool"):
        train_cli.run_training(
            model=model,
            optimizer=torch.optim.AdamW(
                [{"params": list(model.parameters()), "lr": 1e-3}]
            ),
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            plans=_plans(4),
            args=_loop_args(tmp_path, num_steps=4),
            scene_provider=provider,
            step_fn=_recording_step([]),
            output_dir=tmp_path,
            held_out=train_cli.HeldOut(
                plans=val, scene_provider=provider, benchmark=None
            ),
        )

    # Before any training step ran, which is the whole point.
    assert loaded == ["val-bad"]


def test_a_scene_failing_on_an_eval_boundary_still_produces_its_curve_point(
    tmp_path, monkeypatch
):
    """The hole S4 could have punched in the thing it was protecting.

    Skipping a step must not skip that step's *boundaries*. The whole deliverable
    is a held-out curve that overlays MVTracker's every --eval_every steps, so a
    scene failing to load exactly on a boundary would drop that point silently --
    a gap in the one output that carries the result, with nothing saying why. The
    eval scores the model against held-out scenes and does not depend on the
    training scene that failed, so there is no reason to lose it.

    The earlier skip tests assert step numbers and would all pass with the
    boundary skipped; this puts the failure on the boundary deliberately, and
    drives the REAL evaluate_held_out rather than a stub, so the point it
    produces is a real one.
    """

    scene = _cpu_eval_scene(monkeypatch)
    plans = _plans(4)
    failing = plans[1].seq_name

    def provider(plan):
        if plan.seq_name == failing:
            raise SceneProviderError(f"scene {plan.seq_name!r} is not in the pool")
        return scene

    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=plans,
        # The distinctive spec pins that the loop hands the eval THE RUN'S
        # spec rather than a constant: the eval records it verbatim, and the
        # scene's own anchors are the provider's business, so the mismatch
        # with this test's single-anchor scenes is deliberate. 3:1 fits the
        # held-out window whole (4 cameras x 12 times), so what seated equals
        # what was asked for and this assertion is the same as before the
        # window learned to drop.
        args=_loop_args(tmp_path, num_steps=4, eval_every=2, query_anchors=["3:1"]),
        scene_provider=provider,
        # The model here is a _FakeArc, for the real eval; the recording step_fn
        # expects the toy model, so this test supplies its own no-op step. What
        # is under test is which boundaries fire, not what a step computes.
        step_fn=lambda *, step, plan, **_: train_cli.StepOutcome(
            step=step, seq_name=plan.seq_name, loss=0.0, metric_error_m=0.0,
            sample_count=1, alignment_scale=1.0, alignment_residual_m=0.0,
            learning_rates=[1e-3], gradient_norms={},
        ),
        output_dir=tmp_path,
        held_out=train_cli.HeldOut(
            plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
            scene_provider=provider,
            benchmark=None,
        ),
    )

    # Step 1 failed to load, and completed == 2 is an eval boundary.
    assert result["scene_load_skips"] == {"scene_absent": 1}
    assert [entry["step"] for entry in result["evaluations"]] == [2, 4], (
        "the boundary at 2 must survive its own step's skip"
    )
    written = json.loads(
        (tmp_path / "eval" / "step-2" / "metrics.json").read_text()
    )
    assert written["query_anchors"] == ["3:1"], (
        "the loop must record the run's own spec, not a constant"
    )


def test_the_eval_records_the_anchors_the_held_out_window_actually_seated(
    tmp_path, monkeypatch
):
    """Reason (b), discharged where it lives.

    Letting the held-out window drop a slot is only safe because the curve stops
    being labelled with supervision the eval never applied. A 6-slot spec against
    a 4-camera window must land in metrics.json as the four that seated -- and
    the same run under a spec the window holds whole must record exactly what it
    records today, which is the other half of the same guarantee.
    """

    scene = _cpu_eval_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    val = [plan_record(_record(seq_name="0000"), budget=48, stride=2)]
    wide = ["0:0", "1:0", "2:0", "3:0", "4:0", "5:0"]

    def run(directory, **overrides):
        model = _FakeArc(scene.num_observations, height, width)
        train_cli.run_training(
            model=model,
            optimizer=torch.optim.AdamW(
                [{"params": list(model.parameters()), "lr": 1e-3}]
            ),
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            plans=_plans(4),
            args=_loop_args(directory, num_steps=4, eval_every=4, **overrides),
            scene_provider=lambda _plan: scene,
            step_fn=lambda *, step, plan, **_: train_cli.StepOutcome(
                step=step, seq_name=plan.seq_name, loss=0.0, metric_error_m=0.0,
                sample_count=1, alignment_scale=1.0, alignment_residual_m=0.0,
                learning_rates=[1e-3], gradient_norms={},
            ),
            output_dir=directory,
            held_out=train_cli.HeldOut(
                plans=val, scene_provider=lambda _plan: scene, benchmark=None
            ),
        )
        return json.loads(
            (directory / "eval" / "step-4" / "metrics.json").read_text()
        )

    written = run(
        tmp_path / "wide", query_anchors=wide, adaptive_query_anchors=True
    )
    assert written["query_anchors"] == ["0:0", "1:0", "2:0", "3:0"], (
        "the four the 4-camera window seated, not the six that were asked for"
    )

    # A spec the window holds whole records identically under both modes, which
    # is what keeps every non-adaptive run's artifacts where they were.
    fits = ["0:0", "1:0"]
    for name, adaptive in (("strict", False), ("ceiling", True)):
        written = run(
            tmp_path / name, query_anchors=fits, adaptive_query_anchors=adaptive
        )
        assert written["query_anchors"] == fits, name


# ----------------------------------------- multi-anchor query supervision ---


def _step_scene(monkeypatch, *, query_anchors=None, **scene_kwargs):
    """A real fixture scene with identity alignment, for the real step."""

    import arc.training.sparse_tracking as sparse_module
    from scene_fixtures import fixture_scene

    scene = fixture_scene(
        time_count=4,
        view_count=2,
        cameras=(0, 1),
        times=(0, 1, 2, 3),
        size=56,
        query_anchors=query_anchors,
        **scene_kwargs,
    )
    target, _ = sparse_module._metric_pointmap_at_anchor(
        scene, scene.query_observation_slot
    )
    pointmaps = torch.from_numpy(target).float().expand(
        1, scene.num_observations, *target.shape
    ).contiguous()
    monkeypatch.setattr(sparse_module, "_predicted_pointmaps", lambda raw: pointmaps)
    return scene


def test_the_restructured_step_matches_the_combined_forward_at_one_anchor(monkeypatch):
    """The default-spec invariant, pinned: same loss, same post-step weights.

    The per-anchor step decomposes the forward into encode -> reconstruct ->
    track_for_query and skips the cut at one active anchor, which is claimed to
    be the exact pre-multi-anchor graph. This drives the real ``train_step``
    against an in-test replica of the old combined pipeline on an identically
    initialized copy, and requires equality -- not closeness -- of the loss and
    of every parameter after the optimizer step.
    """

    import copy

    scene = _step_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    torch.manual_seed(0)
    stepped = _FakeArc(scene.num_observations, height, width)
    reference = copy.deepcopy(stepped)

    outcome = _micro_step(
        stepped,
        scene,
        torch.optim.AdamW([{"params": list(stepped.parameters()), "lr": 1e-3}]),
        step=0,
        accum_steps=1,
        index=0,
        last=True,
    )

    # The combined pipeline exactly as the step ran it before multi-anchor.
    reference.train()
    reference.head.eval()
    reference.cam_dec.eval()
    reference_optimizer = torch.optim.AdamW(
        [{"params": list(reference.parameters()), "lr": 1e-3}]
    )
    reference_optimizer.zero_grad(set_to_none=True)
    result = _combined_reference_loss(reference, scene)
    result.total_loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in reference.parameters() if p.requires_grad], 1.0
    )
    reference_optimizer.step()

    assert outcome.loss == float(result.loss.item())
    assert outcome.sample_count == int(result.sample_count)
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in stepped.named_parameters():
        assert torch.equal(parameter, reference_parameters[name]), name


def _micro_step(model, scene, optimizer, *, step, accum_steps, index, last):
    """One real train_step micro-step at the default position-only weights."""

    return train_cli.train_step(
        model=model,
        scene=scene,
        plan=plan_record(_record(seq_name="0000"), budget=48, stride=2),
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        precision="32",
        huber_delta_m=0.05,
        grad_clip=1.0,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.0,
        velocity_weight=0.0,
        point_weight=0.0,
        learning_rates=[1e-3],
        step=step,
        accum_steps=accum_steps,
        window_start=(index == 0),
        window_end=last,
    )


def _combined_reference_loss(reference, scene):
    """One draw of the pre-accumulation combined pipeline, loss kept alive."""

    from arc.training import (
        build_anchor_correspondences,
        fit_scene_sim3,
        gather_query_anchor_points,
        sparse_tracking_loss,
    )
    from arc.training.runtime import tracking_only

    correspondences, _ = build_anchor_correspondences(scene)
    raw = reference(scene.views, force_no_output_conversion=True)
    alignment, _ = fit_scene_sim3(raw, scene)
    anchors, anchor_frame = gather_query_anchor_points(raw, scene, correspondences)
    return sparse_tracking_loss(
        tracking_only(raw),
        scene,
        correspondences,
        alignment,
        anchors,
        query_anchor_frame=anchor_frame,
        huber_delta_m=0.05,
        collect_diagnostics=False,
    )


def test_grad_accum_one_is_bit_identical_to_the_pre_accumulation_step(monkeypatch):
    """The governing invariant of --grad_accum, pinned the way the velocity
    term's weight-0 identity is: at 1 the window machinery must vanish.

    The reference is today's exact pre-accumulation sequence -- zero_grad, one
    combined forward, one backward, one clip, one step. The step's only numeric
    addition at accum_steps=1 is a multiply of the backwarded scalar by
    1.0/1 == 1.0, which IEEE754 makes bit-exact forward and backward, so this
    requires equality -- not closeness -- of the loss, every parameter
    gradient, every parameter, and the optimizer's own moments.
    """

    import copy

    scene = _step_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    torch.manual_seed(0)
    stepped = _FakeArc(scene.num_observations, height, width)
    reference = copy.deepcopy(stepped)
    stepped_optimizer = torch.optim.AdamW(
        [{"params": list(stepped.parameters()), "lr": 1e-3}]
    )

    outcome = _micro_step(
        stepped, scene, stepped_optimizer, step=0, accum_steps=1, index=0, last=True
    )

    reference.train()
    reference.head.eval()
    reference.cam_dec.eval()
    reference_optimizer = torch.optim.AdamW(
        [{"params": list(reference.parameters()), "lr": 1e-3}]
    )
    reference_optimizer.zero_grad(set_to_none=True)
    result = _combined_reference_loss(reference, scene)
    result.total_loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in reference.parameters() if p.requires_grad], 1.0
    )
    reference_optimizer.step()

    assert outcome.loss == float(result.loss.item())
    assert outcome.gradient_norms is not None
    assert "clipped_total" in outcome.gradient_norms
    reference_parameters = dict(reference.named_parameters())
    for name, parameter in stepped.named_parameters():
        assert torch.equal(parameter, reference_parameters[name]), name
        reference_grad = reference_parameters[name].grad
        if parameter.grad is None:
            assert reference_grad is None, name
        else:
            assert torch.equal(parameter.grad, reference_grad), name
    stepped_state = stepped_optimizer.state_dict()["state"]
    reference_state = reference_optimizer.state_dict()["state"]
    assert stepped_state.keys() == reference_state.keys()
    for index, moments in stepped_state.items():
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(moments[key], reference_state[index][key]), (
                index,
                key,
            )


def test_a_window_of_four_equals_one_combined_backward(monkeypatch):
    """The arithmetic the whole change rests on, at the paper's kind of scale.

    Four draws of the SAME scene, deliberately. Backwarding ``l_i * 0.25``
    hands each branch an incoming gradient of exactly 0.25 -- the same value
    the add node of ``(l1+l2+l3+l4) * 0.25`` hands each branch, and a power of
    two, so the scale commutes bit-exactly with every rounding in the chain.
    What is NOT order-free is the accumulation into ``.grad`` at shared
    parameters: sequential micro-steps add in draw order while one combined
    backward adds in the engine's branch-completion order, and left-associated
    float sums over DISTINCT values differ across orders. With identical draws
    every contribution is the same tensor, order cannot matter, and
    ``torch.equal`` is required; the distinct-scene sibling below asserts the
    same equivalence within tolerance, and must not be "tightened" back to
    ``torch.equal`` -- it would flake on exactly this order effect.
    """

    import copy

    scene = _step_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    torch.manual_seed(0)
    stepped = _FakeArc(scene.num_observations, height, width)
    reference = copy.deepcopy(stepped)
    stepped_optimizer = torch.optim.AdamW(
        [{"params": list(stepped.parameters()), "lr": 1e-3}]
    )

    outcomes = [
        _micro_step(
            stepped,
            scene,
            stepped_optimizer,
            step=index,
            accum_steps=4,
            index=index,
            last=(index == 3),
        )
        for index in range(4)
    ]
    # The window's norms exist only on the row that closed it.
    assert [outcome.gradient_norms for outcome in outcomes[:3]] == [None] * 3
    assert outcomes[3].gradient_norms is not None
    # Below the clip, or the equality proves less than it claims: a bound clip
    # rescales to unit norm and would normalize a wrong window divisor away.
    assert outcomes[3].gradient_norms["clipped_total"] < 1.0

    reference.train()
    reference.head.eval()
    reference.cam_dec.eval()
    reference_optimizer = torch.optim.AdamW(
        [{"params": list(reference.parameters()), "lr": 1e-3}]
    )
    reference_optimizer.zero_grad(set_to_none=True)
    losses = [
        _combined_reference_loss(reference, scene).total_loss for _ in range(4)
    ]
    ((losses[0] + losses[1] + losses[2] + losses[3]) * 0.25).backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in reference.parameters() if p.requires_grad], 1.0
    )
    reference_optimizer.step()

    reference_parameters = dict(reference.named_parameters())
    for name, parameter in stepped.named_parameters():
        assert torch.equal(parameter, reference_parameters[name]), name
        if parameter.grad is not None:
            assert torch.equal(
                parameter.grad, reference_parameters[name].grad
            ), name


def test_a_window_over_distinct_scenes_matches_the_combined_mean_closely(monkeypatch):
    """The realistic window: four different scenes, equivalence to tolerance.

    Same claim as the torch.equal test above, on draws whose per-branch
    gradients genuinely differ -- which is exactly why the assert is
    ``assert_close`` here: the two routes sum those distinct contributions into
    ``.grad`` in different orders, and left-associated float sums are not
    order-free. See the sibling's docstring before tightening this.
    """

    import copy

    import arc.training.sparse_tracking as sparse_module
    from scene_fixtures import fixture_scene

    scenes = []
    pointmaps_by_scene = {}
    for index in range(4):
        # Distinct visibility masks make the four losses -- and so the four
        # per-branch gradients -- genuinely different draws.
        invisible = ((0, 1, index % 3),) if index else ()
        scene = fixture_scene(
            time_count=4,
            view_count=2,
            invisible=invisible,
            cameras=(0, 1),
            times=(0, 1, 2, 3),
            size=56,
        )
        target, _ = sparse_module._metric_pointmap_at_anchor(
            scene, scene.query_observation_slot
        )
        pointmaps_by_scene[id(scene)] = (
            torch.from_numpy(target)
            .float()
            .expand(1, scene.num_observations, *target.shape)
            .contiguous()
        )
        scenes.append(scene)
    current = {}
    monkeypatch.setattr(
        sparse_module, "_predicted_pointmaps", lambda raw: current["pointmaps"]
    )

    height, width = scenes[0].views[0]["img"].shape[-2:]
    torch.manual_seed(0)
    stepped = _FakeArc(scenes[0].num_observations, height, width)
    reference = copy.deepcopy(stepped)
    stepped_optimizer = torch.optim.AdamW(
        [{"params": list(stepped.parameters()), "lr": 1e-3}]
    )

    for index, scene in enumerate(scenes):
        current["pointmaps"] = pointmaps_by_scene[id(scene)]
        _micro_step(
            stepped,
            scene,
            stepped_optimizer,
            step=index,
            accum_steps=4,
            index=index,
            last=(index == 3),
        )

    reference.train()
    reference.head.eval()
    reference.cam_dec.eval()
    reference_optimizer = torch.optim.AdamW(
        [{"params": list(reference.parameters()), "lr": 1e-3}]
    )
    reference_optimizer.zero_grad(set_to_none=True)
    losses = []
    for scene in scenes:
        current["pointmaps"] = pointmaps_by_scene[id(scene)]
        losses.append(_combined_reference_loss(reference, scene).total_loss)
    ((losses[0] + losses[1] + losses[2] + losses[3]) * 0.25).backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in reference.parameters() if p.requires_grad], 1.0
    )
    reference_optimizer.step()

    reference_parameters = dict(reference.named_parameters())
    for name, parameter in stepped.named_parameters():
        torch.testing.assert_close(
            parameter, reference_parameters[name], msg=name
        )
        if parameter.grad is not None:
            torch.testing.assert_close(
                parameter.grad, reference_parameters[name].grad, msg=name
            )


def test_the_clip_fires_once_per_window_not_per_micro_step(monkeypatch):
    """The count half of the clipping contract; the semantics half is below."""

    scene = _step_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    torch.manual_seed(0)
    model = _FakeArc(scene.num_observations, height, width)
    optimizer = torch.optim.AdamW(
        [{"params": list(model.parameters()), "lr": 1e-3}]
    )

    clip_calls = []
    real_clip = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(
        torch.nn.utils,
        "clip_grad_norm_",
        lambda *args, **kwargs: (clip_calls.append(1), real_clip(*args, **kwargs))[1],
    )

    for index in range(4):
        _micro_step(
            model,
            scene,
            optimizer,
            step=index,
            accum_steps=4,
            index=index,
            last=(index == 3),
        )

    assert len(clip_calls) == 1, (
        f"clip_grad_norm_ ran {len(clip_calls)} times over one window; clipping "
        "each micro-step bounds the draws instead of the update"
    )


def test_the_clip_binds_the_window_average_not_each_draw(tmp_path):
    """The silent failure the once-per-window placement exists to prevent.

    The fixture is the dangerous configuration: every micro-gradient alone
    exceeds the clip norm while the window's accumulated average does not, so
    the correct route clips nothing and a clip-each-draw route rescales every
    contribution -- a different optimisation than the flags claim, with no
    error and no NaN to notice. SGD rather than AdamW, deliberately: Adam's
    normalisation shrinks the two routes' difference toward the float32 floor,
    and the claim under test is about the gradients, not one optimizer's
    response to them.
    """

    import copy

    torch.manual_seed(0)
    model = _FakeArc(4, 8, 8)
    replica = copy.deepcopy(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    grad_clip = 1.0

    # +v, -v, +v, -v+eps at ||v|| far above the clip: pairs cancel, so the
    # accumulated mean is 0.25*eps -- tiny -- while each draw alone is huge.
    directions = []
    for sign in (1.0, -1.0, 1.0, -1.0):
        directions.append([torch.full_like(p, sign * 100.0) for p in trainable])
    directions[3] = [d + 0.01 for d in directions[3]]

    optimizer = torch.optim.SGD(trainable, lr=0.1)
    optimizer.zero_grad(set_to_none=True)
    for contribution in directions:
        loss = sum(
            (p * c).sum() for p, c in zip(trainable, contribution)
        ) * 0.25
        loss.backward()

    norms = train_cli.finish_window(
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        grad_clip=grad_clip,
    )
    # The premise held: the window's average was inside the threshold, so the
    # one clip was a no-op.
    assert norms["clipped_total"] < grad_clip

    # The wrong route: clip each draw's own gradient, then average, then step.
    replica_trainable = [p for p in replica.parameters() if p.requires_grad]
    replica_optimizer = torch.optim.SGD(replica_trainable, lr=0.1)
    accumulated = [torch.zeros_like(p) for p in replica_trainable]
    for contribution in directions:
        replica_optimizer.zero_grad(set_to_none=True)
        loss = sum(
            (p * c).sum() for p, c in zip(replica_trainable, contribution)
        ) * 0.25
        loss.backward()
        micro_norm = torch.nn.utils.clip_grad_norm_(replica_trainable, grad_clip)
        # Each draw alone really does exceed the threshold, or this test
        # asserts nothing.
        assert float(micro_norm) > grad_clip
        for total, p in zip(accumulated, replica_trainable):
            total += p.grad
    for p, total in zip(replica_trainable, accumulated):
        p.grad = total
    replica_optimizer.step()

    replica_parameters = dict(replica.named_parameters())
    differing = [
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
        and not torch.equal(parameter, replica_parameters[name])
    ]
    assert differing, (
        "clipping once on the average and clipping each draw produced the same "
        "parameters; the fixture no longer distinguishes the two routes"
    )


def test_a_step_at_fewer_anchors_reduces_over_its_own_samples(monkeypatch):
    """What --adaptive_query_anchors makes routine: a step whose realized anchor
    count is below the spec's, reducing correctly anyway.

    Here the drop is by eligibility rather than by seating -- every fixture query
    starts at time 0, so the time-2 anchor is rejected wholesale at
    query_time_mismatch -- but the arithmetic under test is the same either way,
    because both reach train_step as a weight of zero. The weights sum to 1 over
    whatever survives, so the reported loss is the mean over *this* step's
    samples with no 1/anchor_count anywhere; a step supervising fewer anchors
    must not report a proportionally smaller loss.
    """

    from arc.training import build_anchor_correspondences
    from arc.training.runtime import anchor_sample_counts

    scene = _step_scene(monkeypatch, query_anchors=((0, 0), (0, 2)))
    height, width = scene.views[0]["img"].shape[-2:]
    correspondences, _ = build_anchor_correspondences(scene)
    counts = anchor_sample_counts(scene, correspondences, 2)
    assert counts[0] > 0 and counts[1] == 0, "the second anchor must reach nothing"

    outcome = train_cli.train_step(
        model=_FakeArc(scene.num_observations, height, width),
        scene=scene,
        plan=plan_record(_record(seq_name="0000"), budget=48, stride=2),
        optimizer=torch.optim.AdamW(
            [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        precision="32",
        huber_delta_m=0.05,
        grad_clip=1.0,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.0,
        velocity_weight=0.0,
        point_weight=0.0,
        learning_rates=[1e-3],
        step=0,
        accum_steps=1,
        window_start=True,
        window_end=True,
    )

    # Seated two, supervised one, and the record says which: length is what the
    # window seated, the zero entry is the anchor that reached nothing.
    assert outcome.anchor_sample_counts == counts
    assert len(counts) == 2 and counts[1] == 0
    # The denominator is this step's own supervised samples, not the spec's
    # anchor count: the empty anchor contributes to neither sum.
    assert outcome.sample_count == counts[0]
    assert np.isfinite(outcome.loss) and outcome.loss > 0


def test_a_two_anchor_step_runs_end_to_end_on_the_dumped_fixture(monkeypatch):
    """The per-anchor path, on a scene where the second anchor earns its keep.

    Track 2 is occluded in camera 0 at time 0, so only the camera-1 anchor can
    supervise it -- the recovery the second anchor exists for. The cut engages
    (two active anchors), every gradient guard still fires, and the outcome's
    counts stay consistent with the per-anchor split.
    """

    import copy

    from arc.training import (
        build_anchor_correspondences,
        fit_scene_sim3,
        gather_query_anchor_points,
        sparse_tracking_loss,
    )
    from arc.training.runtime import (
        anchor_sample_counts,
        anchor_tracks,
        encode_views,
        tracking_only,
    )

    scene = _step_scene(
        monkeypatch,
        query_anchors=((0, 0), (1, 0)),
        invisible=((0, 0, 2),),
    )
    assert scene.query_anchors == ((0, 0), (1, 0))
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)

    # The expected weighted loss, from the pre-step weights: each anchor's mean
    # times its share of the supervised samples, accumulated in anchor order --
    # exactly what makes per-anchor backward equal one combined mean. Computed
    # on an identical copy BEFORE train_step moves the parameters, so the
    # assertion below is exact, and it fails if the step ever weights anchors
    # by anything other than their sample counts.
    reference = copy.deepcopy(model)
    correspondences, _ = build_anchor_correspondences(scene)
    counts = anchor_sample_counts(scene, correspondences, 2)
    images, feats = encode_views(reference, scene.views)
    recon = reference.reconstruct(feats, images)
    reference_alignment, _ = fit_scene_sim3(recon, scene)
    anchor_points, anchor_frame = gather_query_anchor_points(
        recon, scene, correspondences
    )
    expected_loss = None
    for anchor_index in range(2):
        raw = anchor_tracks(reference, feats, images, scene, anchor_index)
        result = sparse_tracking_loss(
            tracking_only(raw),
            scene,
            correspondences.select_query_slot(anchor_index),
            reference_alignment,
            anchor_points[correspondences.anchor_rows(anchor_index)],
            query_anchor_frame=anchor_frame,
            huber_delta_m=0.05,
            collect_diagnostics=False,
        )
        contribution = float(result.loss.item()) * (counts[anchor_index] / sum(counts))
        expected_loss = (
            contribution if expected_loss is None else expected_loss + contribution
        )

    outcome = train_cli.train_step(
        model=model,
        scene=scene,
        plan=plan_record(_record(seq_name="0000"), budget=48, stride=2),
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        precision="32",
        huber_delta_m=0.05,
        grad_clip=1.0,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.0,
        velocity_weight=0.0,
        point_weight=0.0,
        learning_rates=[1e-3],
        step=0,
        accum_steps=1,
        window_start=True,
        window_end=True,
    )

    _, eligibility = build_anchor_correspondences(scene)
    assert all(count > 0 for count in counts), (
        "both anchors must supervise something for this test to test the cut"
    )
    assert np.isfinite(outcome.loss)
    assert outcome.loss == expected_loss, (
        "the step's loss must be the sample-count-weighted sum of the "
        "per-anchor means, in anchor order"
    )
    assert outcome.sample_count == sum(counts)
    # Reported by the real step, not just by the injected ones the histogram
    # tests drive: both anchors seated and both supervised something.
    assert len(outcome.anchor_sample_counts) == 2 and all(
        outcome.anchor_sample_counts
    )
    for group in ("time_embedding", "motion_decoder", "track_head"):
        assert outcome.gradient_norms[group] > 0, group
    assert eligibility["per_anchor"][1]["assigned"] >= 1, (
        "the occluded track must be recovered by the second anchor"
    )
    assert (
        outcome.eligibility["eligible_query_count"]
        + sum(outcome.eligibility["rejected"].values())
        == outcome.eligibility["total_query_count"]
    )


def test_the_eval_runs_at_two_anchors_end_to_end(tmp_path, monkeypatch):
    """The Q=2 eval path, which a real multi-anchor run hits at every boundary.

    The eval keeps the combined forward (no_grad needs no cut), so a two-anchor
    run is the first time anywhere that Q=2 flows through the model call, the
    combined-correspondence loss, the shuffled-index arm and the prediction
    writer. evaluate_held_out has already shipped two eval-fatal bugs precisely
    because nothing executed it; this keeps the multi-anchor variant from
    repeating that history.
    """

    scene = _step_scene(
        monkeypatch,
        query_anchors=((0, 0), (1, 0)),
        invisible=((0, 0, 2),),
    )
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=3,
        output_dir=tmp_path / "out",
        query_anchors=["0:0", "1:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
    )

    assert metrics["scenes"] == 1
    assert metrics["position_loss_shuffled"] is not None
    entry = metrics["per_scene"][0]
    # confidence_stats at Q=2 switches to the per-anchor form: pooled mean,
    # None quantiles, one summary per anchor -- documented in runtime.
    assert len(entry["confidence"]["per_anchor"]) == 2
    assert entry["confidence"]["p50"] is None

    directory = tmp_path / "out" / "eval" / "step-3"
    written = json.loads((directory / "metrics.json").read_text())
    assert written["query_anchors"] == ["0:0", "1:0"]
    loaded = np.load(directory / "pred" / "0000.npz")
    assert set(loaded.files) == set(PREDICTION_KEYS)


def test_a_zero_supervision_scene_raises_the_typed_skip_before_any_gpu_work(
    monkeypatch
):
    """An anchor set that reaches nothing raises the typed skip, citing the split.

    Anchoring only at time 2 while every fixture query starts at time 0 rejects
    everything at query_time_mismatch. This was fatal before multi-anchor too --
    deep inside the loss, after the forward -- and then a bare RuntimeError that
    killed every resume at the same step. Now it is UnsupervisableSceneError, so
    run_training can skip and count it under --max_unsupervisable_fraction; still
    NOT a SceneProviderError, whose tally and consecutive rule mean "the scene
    did not load". And it must fire before any forward: the loop treats the step
    as inert, so nothing may have moved.
    """

    scene = _step_scene(monkeypatch, query_anchors=((0, 2),))
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    before = [parameter.detach().clone() for parameter in model.parameters()]

    with pytest.raises(
        train_cli.UnsupervisableSceneError, match="No anchor contributes"
    ) as excinfo:
        train_cli.train_step(
            model=model,
            scene=scene,
            plan=plan_record(_record(seq_name="0000"), budget=48, stride=2),
            optimizer=optimizer,
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            precision="32",
            huber_delta_m=0.05,
            grad_clip=1.0,
            confidence_weight=0.0,
            confidence_alpha=None,
            sync_weight=0.0,
            velocity_weight=0.0,
            point_weight=0.0,
            learning_rates=[1e-3],
            step=0,
            accum_steps=1,
            window_start=True,
            window_end=True,
        )
    error = excinfo.value
    assert "query_time_mismatch" in str(error)
    assert not isinstance(error, SceneProviderError)
    # What the loop records: the scene by name, and the compact split.
    assert error.scene == "0000"
    split = error.eligibility
    assert set(split) == {"total_query_count", "eligible_query_count", "rejected"}
    assert split["eligible_query_count"] == 0
    assert split["rejected"]["query_time_mismatch"] == split["total_query_count"] > 0
    # Inert: no forward, no backward, no optimizer step.
    for parameter, snapshot in zip(model.parameters(), before):
        assert torch.equal(parameter, snapshot)
    assert len(optimizer.state) == 0


def test_a_degenerate_alignment_raises_the_typed_skip_before_any_backward(
    monkeypatch,
):
    """A reconstruction the primary anchor's Sim(3) cannot be fitted to is a
    property of that step's prediction: train_step raises the typed skip the
    loop absorbs -- a subclass, so the loop's one handler takes it -- after the
    forward and before any backward, so no gradient and no optimizer state
    exist yet."""

    import arc.training as training

    scene = _step_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])

    def degenerate(raw, scene):
        raise training.DegenerateAlignmentError("Degenerate Sim(3): only 2 valid point pairs")

    monkeypatch.setattr(training, "fit_scene_sim3", degenerate)

    with pytest.raises(train_cli.UnalignableSceneError, match="only 2 valid") as excinfo:
        train_cli.train_step(
            model=model,
            scene=scene,
            plan=plan_record(_record(seq_name="0000"), budget=48, stride=2),
            optimizer=optimizer,
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            precision="32",
            huber_delta_m=0.05,
            grad_clip=1.0,
            confidence_weight=0.0,
            confidence_alpha=None,
            sync_weight=0.0,
            velocity_weight=0.0,
            point_weight=0.0,
            learning_rates=[1e-3],
            step=0,
            accum_steps=1,
            window_start=True,
            window_end=True,
        )
    error = excinfo.value
    assert isinstance(error, train_cli.UnsupervisableSceneError)
    assert error.reason == "degenerate_alignment"
    assert error.scene == "0000"
    assert error.eligibility["eligible_query_count"] > 0
    assert all(parameter.grad is None for parameter in model.parameters())
    assert len(optimizer.state) == 0


def test_a_degenerate_step_is_skipped_and_recorded_with_its_reason(tmp_path):
    """The loop records the subclass's reason and trains on: the step counts
    as attempted and joins the same bound as an unanchored one."""

    train_cli._STOP_REQUESTED.clear()
    recorded: list[_Recorded] = []
    base = _recording_step(recorded)

    def step_fn(**kwargs):
        if kwargs["step"] == 1:
            raise train_cli.UnalignableSceneError(
                "The step's reconstruction cannot be aligned to the scene",
                scene=kwargs["plan"].seq_name,
                eligibility=dict(_NO_SUPERVISION_SPLIT),
            )
        return base(**kwargs)

    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(3),
        args=_loop_args(tmp_path, num_steps=3),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=step_fn,
        output_dir=tmp_path,
    )

    assert [record["reason"] for record in result["unsupervisable_steps"]] == [
        "degenerate_alignment"
    ]
    assert [record["step"] for record in result["unsupervisable_steps"]] == [1]
    assert [entry.step for entry in recorded] == [0, 2]


_NO_SUPERVISION_SPLIT = {
    "total_query_count": 3,
    "eligible_query_count": 0,
    "rejected": {"query_time_mismatch": 3},
}


def _unsupervisable_at(steps, recorded):
    """A recording step that raises the typed skip at the given step numbers."""

    base = _recording_step(recorded)

    def step_fn(**kwargs):
        if kwargs["step"] in steps:
            raise train_cli.UnsupervisableSceneError(
                "No anchor contributes a supervised sample, so there is nothing "
                "to train on",
                scene=kwargs["plan"].seq_name,
                eligibility=dict(_NO_SUPERVISION_SPLIT),
            )
        return base(**kwargs)

    return step_fn


def test_too_many_unsupervisable_steps_abort_the_run(tmp_path):
    """The bound, at the function and through the loop.

    Same floor and inclusive comparison as check_scene_skip_rate: below 50
    attempted steps the ratio is noise, and exactly the threshold passes. No
    consecutive rule -- 49 in a row under the floor is not an abort, because a
    streak of these is not what a broken data root looks like: every one of
    them loaded.
    """

    unanchored = train_cli.UnsupervisableSceneError.reason
    unaligned = train_cli.UnalignableSceneError.reason
    check = train_cli.check_unsupervisable_rate
    check(Counter({unanchored: 49}), attempted=49, max_fraction=0.02)
    check(Counter({unanchored: 1}), attempted=50, max_fraction=0.02)
    check(Counter(), attempted=1000, max_fraction=0.0)
    with pytest.raises(
        RuntimeError,
        match=r"2 of 50 steps .*4\.0% > --max_unsupervisable_fraction 2\.0%",
    ) as excinfo:
        check(Counter({unanchored: 2}), attempted=50, max_fraction=0.02)
    assert "2 no_supervised_sample, an anchor spec" in str(excinfo.value)
    assert "degenerate_alignment" not in str(excinfo.value)
    # The split and one remedy per cause present: both reasons count together.
    with pytest.raises(RuntimeError, match="3 of 50 steps") as excinfo:
        check(Counter({unaligned: 2, unanchored: 1}), attempted=50, max_fraction=0.02)
    assert "2 degenerate_alignment, a reconstruction the Sim(3) cannot" in str(
        excinfo.value
    )
    assert "1 no_supervised_sample, an anchor spec" in str(excinfo.value)

    train_cli._STOP_REQUESTED.clear()
    model = _toy_model()
    with pytest.raises(RuntimeError, match="--max_unsupervisable_fraction") as excinfo:
        train_cli.run_training(
            model=model,
            optimizer=torch.optim.AdamW(
                [{"params": list(model.parameters()), "lr": 1e-3}]
            ),
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            plans=_plans(50),
            args=_loop_args(tmp_path, num_steps=50),
            scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
            step_fn=_unsupervisable_at({1, 49}, []),
            output_dir=tmp_path,
        )
    # Step 1 sat under the floor; step 49 is the 50th attempt, and 2/50 crosses 2%.
    assert "2 of 50 steps" in str(excinfo.value)


def test_the_unsupervisable_counter_is_separate_from_scene_load_skips(tmp_path):
    """Two tallies, two remedies -- and a loaded step ends the load streak.

    Loads fail at steps 1 and 3 around an unsupervisable step 2, under
    --max_consecutive_scene_skips 2. Tallied as a load failure, or merely left
    out of the streak's reset, step 2 or 3 would be the second consecutive
    failure and abort; tallied on its own, the run completes with each key
    holding exactly its own entries. Keyed on plan.step, not seq_name: _plans
    reuses "0000" at steps 0 and 3.
    """

    train_cli._STOP_REQUESTED.clear()
    recorded = []
    plans = _plans(4)

    def provider(plan):
        if plan.step in (1, 3):
            raise SceneProviderError(
                f"scene {plan.seq_name!r} is not in the pool at '/root' (0 scenes)"
            )
        return SimpleNamespace(name=plan.seq_name)

    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=plans,
        args=_loop_args(tmp_path, num_steps=4, max_consecutive_scene_skips=2),
        scene_provider=provider,
        step_fn=_unsupervisable_at({2}, recorded),
        output_dir=tmp_path,
    )

    assert result["completed_steps"] == 4
    assert [entry.step for entry in recorded] == [0]
    assert result["scene_load_skips"] == {"scene_absent": 2}
    assert [entry["step"] for entry in result["unsupervisable_steps"]] == [2]
    assert result["unsupervisable_steps"][0]["scene"] == plans[2].seq_name
    assert result["unsupervisable_steps"][0]["reason"] == "no_supervised_sample"


def test_a_step_with_no_eligible_query_is_skipped_and_recorded(
    tmp_path, monkeypatch, capsys
):
    """The real raise meets the real catch: one unsupervisable scene costs one step.

    Step 1's scene anchors at time 2, which every fixture query rejects at
    query_time_mismatch; the other steps get a supervisable scene. The step is
    skipped and its number is NOT backfilled (the curve stays aligned step for
    step), the record carries the scene and the real split, and the tally is
    its own -- scene_load_skips stays empty, because the scene loaded.
    """

    train_cli._STOP_REQUESTED.clear()
    # The bad scene first: _step_scene monkeypatches _predicted_pointmaps to
    # the scene it builds, and the good scene's pointmaps must be the ones in
    # force when the executed steps reach the loss. The bad scene never reaches
    # a forward, so it needs none.
    bad = _step_scene(monkeypatch, query_anchors=((0, 2),))
    good = _step_scene(monkeypatch)
    height, width = good.views[0]["img"].shape[-2:]
    model = _FakeArc(good.num_observations, height, width)
    plans = _plans(4)

    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=plans,
        args=_loop_args(tmp_path, num_steps=4),
        scene_provider=lambda plan: bad if plan.step == 1 else good,
        output_dir=tmp_path / "out",
    )

    assert result["completed_steps"] == 4
    assert [outcome.step for outcome in result["history"]] == [0, 2, 3]
    assert result["scene_load_skips"] == {}
    [record] = result["unsupervisable_steps"]
    assert record["step"] == 1
    assert record["scene"] == plans[1].seq_name
    assert record["reason"] == "no_supervised_sample"
    split = record["eligibility"]
    assert split["eligible_query_count"] == 0
    assert split["rejected"]["query_time_mismatch"] == split["total_query_count"] > 0
    output = capsys.readouterr().out
    assert (
        f"step=1 scene={plans[1].seq_name} skipped: No anchor contributes" in output
    )
    assert "unsupervisable_steps=1/4" in output


# ------------------------------------------- the confidence and sync terms ---


def _weighted_step(monkeypatch, *, scene=None, **weights):
    """One real train_step at the given weights, plus what it was handed.

    Records every ``weighted_anchor_total`` and ``tracking_only`` call, which is
    where the per-anchor shares are decided and where the retained fields are.

    A weight the caller does not name defaults to 0, so a test about one term
    names only that one and every other stays at the position-only contract.
    """

    weights.setdefault("velocity_weight", 0.0)
    weights.setdefault("point_weight", 0.0)

    scene = scene or _step_scene(
        monkeypatch, query_anchors=((0, 0), (1, 0)), invisible=((0, 0, 2),)
    )
    height, width = scene.views[0]["img"].shape[-2:]
    torch.manual_seed(0)
    model = _FakeArc(scene.num_observations, height, width)

    totals: list[dict] = []
    kept: list[bool] = []
    real_total = train_cli.weighted_anchor_total
    real_tracking_only = train_cli.tracking_only

    def recording_total(result, **kwargs):
        totals.append(dict(kwargs))
        return real_total(result, **kwargs)

    def recording_tracking_only(raw, keep_confidence=False):
        kept.append(keep_confidence)
        return real_tracking_only(raw, keep_confidence=keep_confidence)

    monkeypatch.setattr(train_cli, "weighted_anchor_total", recording_total)
    monkeypatch.setattr(train_cli, "tracking_only", recording_tracking_only)

    outcome = train_cli.train_step(
        model=model,
        scene=scene,
        plan=plan_record(_record(seq_name="0000"), budget=48, stride=2),
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        precision="32",
        huber_delta_m=0.05,
        grad_clip=1.0,
        learning_rates=[1e-3],
        step=0,
        accum_steps=1,
        window_start=True,
        window_end=True,
        **weights,
    )
    return outcome, totals, kept, scene


def test_every_weight_zero_leaves_the_step_exactly_position_only(monkeypatch):
    """The zeros control, which every archived comparison is against.

    `compose_tracking_loss` omits a zero-weight term rather than multiplying by
    it, so this must not merely be close: the anchor totals must carry the
    position weight alone, nothing may retain the confidence field, and no
    breakdown may be claimed for a step that has only one term to break down.
    """

    outcome, totals, kept, _ = _weighted_step(
        monkeypatch,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.0,
    )

    assert outcome.loss_breakdown is None
    assert outcome.confidence_alpha is None
    # None, not a zeroed dict: a position-only step never looked, which is a
    # different finding from a confidence step that looked and found nothing.
    assert outcome.confidence_dropped is None
    # Same distinction one term over: None means the run never enabled the
    # velocity term, where a summed 0 would mean it was on and found no pair.
    assert outcome.anchor_velocity_counts is None
    assert kept == [False, False], "conf_track_multi must not be retained"
    for call in totals:
        assert call["confidence_weight"] == 0.0
        assert call["sync_weight"] == 0.0
        assert call["velocity_weight"] == 0.0
    # The position shares still sum to 1 over the step's own anchors.
    assert sum(call["position_weight"] for call in totals) == pytest.approx(1.0)


def test_the_confidence_term_keeps_its_field_and_splits_by_its_own_mask(monkeypatch):
    """The share is the CONFIDENCE sample share, not the position one.

    The confidence term deliberately does not mask on visibility, so with an
    invisible sample in the fixture the two masks differ and the two share
    vectors differ with them. Reusing the position shares would be wrong by
    exactly the ratio between the masks, and would pass a weaker assertion that
    only checked the shares sum to the weight.
    """

    from arc.training import build_anchor_correspondences
    from arc.training.runtime import anchor_confidence_counts, anchor_sample_counts

    outcome, totals, kept, scene = _weighted_step(
        monkeypatch,
        confidence_weight=0.25,
        confidence_alpha=3.0,
        sync_weight=0.0,
    )

    # Load-bearing: runtime.tracking_only drops conf_track_multi by default and
    # the term needs it. Missing this is a KeyError, not a wrong number.
    assert kept == [True, True]

    correspondences, _ = build_anchor_correspondences(scene)
    position_counts = anchor_sample_counts(scene, correspondences, 2)
    confidence_counts = anchor_confidence_counts(scene, correspondences, 2)
    assert confidence_counts != position_counts, "the fixture must separate the masks"

    expected = [0.25 * count / sum(confidence_counts) for count in confidence_counts]
    assert [call["confidence_weight"] for call in totals] == pytest.approx(expected)
    assert sum(call["confidence_weight"] for call in totals) == pytest.approx(0.25)
    # And the position side is untouched by any of it.
    assert [call["position_weight"] for call in totals] == pytest.approx(
        [count / sum(position_counts) for count in position_counts]
    )

    assert set(outcome.loss_breakdown) == {"position", "confidence"}
    # The breakdown is unweighted, so the position entry IS the reported loss.
    assert outcome.loss_breakdown["position"] == pytest.approx(outcome.loss)
    # Summed over the anchors by the real step, and zero on a clean fixture: the
    # shares above are exact precisely while this stays zero.
    assert outcome.confidence_dropped == {
        "total": 0,
        "target_nonfinite": 0,
        "prediction_nonfinite": 0,
        "confidence_nonfinite": 0,
    }


def test_the_sync_share_is_one_over_the_anchors_the_step_actually_runs(monkeypatch):
    """What makes the term safe under --adaptive_query_anchors.

    Every anchor's sync_loss is a mean over an identical element count -- P, H
    and W come from the window, never from which anchor -- so the stacked-Q mean
    is the plain mean of the per-anchor means and the share is a flat 1/N. The
    property that matters across a stream whose N varies is that the shares sum
    to the weight at every N, which is asserted at both 1 and 2 supervising
    anchors. N is len(active_anchors), not the seated count: dividing by what
    the window seated would undershoot the weight when an anchor seats and
    supervises nothing.
    """

    _, two_anchor, _, _ = _weighted_step(
        monkeypatch,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.5,
    )
    assert [call["sync_weight"] for call in two_anchor] == pytest.approx([0.25, 0.25])
    assert sum(call["sync_weight"] for call in two_anchor) == pytest.approx(0.5)

    single = _step_scene(monkeypatch)
    _, one_anchor, _, _ = _weighted_step(
        monkeypatch,
        scene=single,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.5,
    )
    assert [call["sync_weight"] for call in one_anchor] == pytest.approx([0.5])
    # Same weight reaches the objective at either anchor count: that is the
    # whole claim, and it is what the trainer's old comment doubted.
    assert sum(call["sync_weight"] for call in one_anchor) == pytest.approx(0.5)


def test_the_undivided_sync_weight_is_what_reaches_the_loss(monkeypatch):
    """The gate and the share are different numbers and must not be conflated.

    ``sparse_tracking_loss``'s ``sync_weight`` only decides whether the term is
    BUILT; the total it composes is discarded by the multi-anchor path. Passing
    the divided share there instead would still build the term, so no other
    assertion in this file would notice -- until an anchor count of zero-ish
    size made the share underflow the > 0.0 gate and the term silently vanished.
    """

    import arc.training as training_package

    seen: list[float] = []
    # train_step does `from arc.training import sparse_tracking_loss` inside the
    # function, so the package namespace is the only interception point; patching
    # arc.training.sparse_tracking would rebind a name nothing looks up again.
    real_loss = training_package.sparse_tracking_loss

    def recording(*args, **kwargs):
        seen.append(kwargs["sync_weight"])
        return real_loss(*args, **kwargs)

    monkeypatch.setattr(training_package, "sparse_tracking_loss", recording)
    _weighted_step(
        monkeypatch,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.5,
    )

    assert seen == [0.5, 0.5], "the loss gets the undivided weight, not the share"


def test_the_velocity_share_is_the_pair_sample_share_not_the_position_one(monkeypatch):
    """A third mask, and a third set of shares.

    The velocity term reduces over PAIRS of slots -- both endpoints visible --
    so its per-anchor denominator is neither the position count nor the
    confidence one, and the fixture's invisible sample makes the three differ.
    Reusing the position shares would be wrong by exactly the ratio between the
    masks; reusing sync's flat 1/anchors would be wrong by more, since that one
    is flat only because every anchor's dense field is the same size.
    """

    from arc.training import build_anchor_correspondences
    from arc.training.runtime import anchor_sample_counts, anchor_velocity_counts

    outcome, totals, _, scene = _weighted_step(
        monkeypatch,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.0,
        velocity_weight=0.25,
    )

    correspondences, _ = build_anchor_correspondences(scene)
    position_counts = anchor_sample_counts(scene, correspondences, 2)
    velocity_counts = anchor_velocity_counts(scene, correspondences, 2)
    assert velocity_counts != position_counts, "the fixture must separate the masks"

    expected = [0.25 * count / sum(velocity_counts) for count in velocity_counts]
    assert [call["velocity_weight"] for call in totals] == pytest.approx(expected)
    # Sums to the weight at any anchor count, which is what keeps the terms'
    # balance fixed under --adaptive_query_anchors.
    assert sum(call["velocity_weight"] for call in totals) == pytest.approx(0.25)
    # Not the flat share sync would have used.
    assert [call["velocity_weight"] for call in totals] != pytest.approx(
        [0.25 / len(totals)] * len(totals)
    )

    assert set(outcome.loss_breakdown) == {"position", "velocity"}
    assert outcome.loss_breakdown["position"] == pytest.approx(outcome.loss)
    # Counted per seated anchor, like anchor_sample_counts, and nonzero here.
    assert outcome.anchor_velocity_counts == velocity_counts
    assert sum(outcome.anchor_velocity_counts) > 0


def test_the_undivided_velocity_weight_is_what_reaches_the_loss(monkeypatch):
    """Gate and share are different numbers here too.

    ``sparse_tracking_loss``'s ``velocity_weight`` only decides whether the term
    is BUILT. Passing the divided share would still build it, so nothing else in
    this file would notice until an anchor count large enough to underflow the
    > 0.0 gate made the term silently vanish.
    """

    import arc.training as training_package

    seen: list[float] = []
    real_loss = training_package.sparse_tracking_loss

    def recording(*args, **kwargs):
        seen.append(kwargs["velocity_weight"])
        return real_loss(*args, **kwargs)

    monkeypatch.setattr(training_package, "sparse_tracking_loss", recording)
    _weighted_step(
        monkeypatch,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.0,
        velocity_weight=0.5,
    )

    assert seen == [0.5, 0.5], "the loss gets the undivided weight, not the share"


def test_the_reported_loss_does_not_move_when_the_extra_terms_are_enabled(monkeypatch):
    """`SparseTrackingLossResult.loss` stays the position-only Huber.

    The run's curve and every archived comparison are that number, so it must
    mean the same thing at every weight setting. Only the *total* being
    descended may change.
    """

    baseline, base_totals, _, _ = _weighted_step(
        monkeypatch,
        confidence_weight=0.0,
        confidence_alpha=None,
        sync_weight=0.0,
    )
    enabled, _, _, _ = _weighted_step(
        monkeypatch,
        confidence_weight=0.25,
        confidence_alpha=3.0,
        sync_weight=0.5,
        velocity_weight=0.75,
    )

    assert enabled.loss == baseline.loss
    assert enabled.sample_count == baseline.sample_count
    assert set(enabled.loss_breakdown) == {
        "position",
        "sync",
        "velocity",
        "confidence",
    }
    assert enabled.loss_breakdown["position"] == pytest.approx(baseline.loss)
    assert base_totals[0]["position_weight"] == pytest.approx(
        base_totals[0]["position_weight"]
    )


def test_auto_alpha_is_resolved_once_and_then_reused(monkeypatch):
    """A moving target is not one the optimizer can descend.

    ``sparse_tracking_loss`` re-resolves alpha on every call it is handed None,
    from that call's own confidence and error means -- so without pinning, each
    anchor of each step would optimize toward a different conf*. The step must
    resolve once and hand the resolved value to every later anchor.
    """

    import arc.training as training_package

    seen: list[float | None] = []
    real_loss = training_package.sparse_tracking_loss

    def recording(*args, **kwargs):
        seen.append(kwargs["confidence_alpha"])
        return real_loss(*args, **kwargs)

    monkeypatch.setattr(training_package, "sparse_tracking_loss", recording)
    outcome, _, _, _ = _weighted_step(
        monkeypatch,
        confidence_weight=0.25,
        confidence_alpha=None,
        sync_weight=0.0,
    )

    assert seen[0] is None, "the first anchor is what resolves it"
    assert seen[1] is not None and seen[1] == pytest.approx(outcome.confidence_alpha)
    # Reported so the history file can be read without the checkpoint.
    assert outcome.confidence_alpha > 0


def test_an_explicit_alpha_is_never_re_resolved(monkeypatch):
    import arc.training as training_package

    seen: list[float | None] = []
    real_loss = training_package.sparse_tracking_loss

    def recording(*args, **kwargs):
        seen.append(kwargs["confidence_alpha"])
        return real_loss(*args, **kwargs)

    monkeypatch.setattr(training_package, "sparse_tracking_loss", recording)
    outcome, _, _, _ = _weighted_step(
        monkeypatch,
        confidence_weight=0.25,
        confidence_alpha=7.5,
        sync_weight=0.0,
    )

    assert seen == [7.5, 7.5]
    assert outcome.confidence_alpha == pytest.approx(7.5)


def test_the_loop_pins_the_first_steps_alpha_onto_the_run(tmp_path):
    """Across steps, not only across anchors: the loop owns the pin.

    Driven through an injected step function, because what is under test is the
    loop's bookkeeping rather than the loss -- the real step needs a GPU-shaped
    fixture per step and would say nothing more about this.
    """

    train_cli._STOP_REQUESTED.clear()
    handed: list[float | None] = []

    def resolving_step(**kwargs):
        handed.append(kwargs["confidence_alpha"])
        loss = kwargs["model"](torch.ones(1, 3)).sum()
        loss.backward()
        kwargs["optimizer"].step()
        kwargs["optimizer"].zero_grad(set_to_none=True)
        return train_cli.StepOutcome(
            step=kwargs["step"],
            seq_name=kwargs["plan"].seq_name,
            loss=float(loss.item()),
            metric_error_m=0.0,
            sample_count=1,
            alignment_scale=1.0,
            alignment_residual_m=0.0,
            learning_rates=list(kwargs["learning_rates"]),
            gradient_norms={},
            # What a real step returns once its first anchor has resolved it.
            confidence_alpha=4.25,
        )

    args = _loop_args(tmp_path, num_steps=3, confidence_weight=0.25)
    model = _toy_model()
    train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=args,
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=resolving_step,
        output_dir=tmp_path,
    )

    assert handed == [None, 4.25, 4.25], "resolved once, then reused"
    # And it reaches the checkpoint, which is how it survives a requeue.
    assert train_cli._checkpoint_settings(args)["resolved_confidence_alpha"] == 4.25


def test_a_resume_restores_the_pinned_alpha_rather_than_re_resolving_it(tmp_path):
    stored = train_cli._checkpoint_settings(
        _loop_args(tmp_path, confidence_weight=0.25, resolved_confidence_alpha=4.25)
    )
    assert stored["resolved_confidence_alpha"] == 4.25
    # Deliberately in neither tier: an 'auto' run's request is None while its
    # checkpoint carries a float, so comparing them would refuse every
    # legitimate resume of exactly the runs that need the pin.
    assert "resolved_confidence_alpha" not in train_cli._RESUME_SETTINGS_REFUSED
    assert "resolved_confidence_alpha" not in train_cli._RESUME_SETTINGS_WARNED
    train_cli.check_resume_settings(
        stored, _loop_args(tmp_path, confidence_weight=0.25)
    )


def test_the_eval_anchor_flag_is_not_a_resume_setting(tmp_path):
    """Eval-only and gradient-free, so it defines no stream: stored nowhere in
    the checkpoint, compared by neither tier, absent from the absent-defaults
    map, like the guard thresholds. A segment may switch it on to score a
    checkpoint on a different anchor and off again."""

    flag = "eval_query_anchor_source"
    stored = train_cli._checkpoint_settings(_loop_args(tmp_path, **{flag: "gt_depth"}))
    assert flag not in stored
    assert flag not in train_cli._RESUME_SETTINGS_REFUSED
    assert flag not in train_cli._RESUME_SETTINGS_WARNED
    assert flag not in train_cli._RESUME_SETTINGS_ABSENT_DEFAULTS
    train_cli.check_resume_settings(stored, _loop_args(tmp_path))


def test_a_resume_that_changes_a_loss_weight_is_refused(tmp_path):
    """A segment that changes the objective and keeps counting steps reports one
    curve over two of them -- and the reported `loss` stays the position-only
    Huber throughout, so nothing in the history would show the switch."""

    for key, before, after in (
        ("confidence_weight", 0.0, 0.25),
        ("sync_weight", 0.0, 0.5),
        ("velocity_weight", 0.0, 0.25),
        ("confidence_alpha", None, 3.0),
    ):
        stored = train_cli._checkpoint_settings(_loop_args(tmp_path, **{key: before}))
        with pytest.raises(RuntimeError, match=key):
            train_cli.check_resume_settings(
                stored, _loop_args(tmp_path, **{key: after})
            )
        train_cli.check_resume_settings(
            stored, _loop_args(tmp_path, **{key: before})
        )


def test_a_checkpoint_predating_the_loss_flags_still_resumes(tmp_path):
    """The live-run case: a multi-day run resuming across eight-plus segments.

    A checkpoint written before --confidence_weight and --sync_weight existed
    could not have set them -- no other value was reachable -- so its run was
    necessarily position-only. Refusing it strands the run, and the tier's
    original premise ("only disposable smokes lack the newest key") stopped
    being true the moment real runs started resuming.
    """

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    # Exactly what a pre-change checkpoint carries: every other refused key
    # present, these three simply not yet invented.
    for key in ("confidence_weight", "sync_weight", "confidence_alpha"):
        del stored[key]

    # Position-only on both sides: the stream is the same one, so it continues.
    train_cli.check_resume_settings(stored, _loop_args(tmp_path))


def test_resuming_a_pre_flag_checkpoint_with_a_term_switched_on_is_refused(tmp_path):
    """The fallback resolves the gap, it does not tolerate it.

    Reading an absent key as 0 is only sound because 0 is what it must have
    been. That value is then compared like any stored one, so turning a term on
    against a position-only checkpoint is refused exactly as changing a stored
    weight is -- otherwise the fallback would have opened the hole the tier
    exists to close.
    """

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    for key in ("confidence_weight", "sync_weight", "confidence_alpha"):
        del stored[key]

    for key, value in (
        ("confidence_weight", 0.25),
        ("sync_weight", 0.5),
        ("confidence_alpha", 3.0),
    ):
        with pytest.raises(RuntimeError, match="predates"):
            train_cli.check_resume_settings(
                stored, _loop_args(tmp_path, **{key: value})
            )


def test_an_absent_key_whose_meaning_is_ambiguous_is_still_refused(tmp_path):
    """The fallback is a named list, not a blanket tolerance.

    val_cameras and the time-embedding pair each had a reachable non-default
    value before they were recorded, so nothing can say which one an old
    checkpoint used. Tolerating those would let a run resume under a different
    held-out window, or a differently conditioned encoder, with nothing raising.
    """

    for key in ("val_cameras", "time_embedding_init", "query_anchors"):
        assert key not in train_cli._RESUME_SETTINGS_ABSENT_DEFAULTS
        stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
        del stored[key]
        with pytest.raises(RuntimeError, match="does not resolve to a single value"):
            train_cli.check_resume_settings(stored, _loop_args(tmp_path))


def test_every_absent_default_is_the_parsers_own_default(tmp_path):
    """The mapping claims what a pre-flag run necessarily was, so it has to agree
    with what the flag defaults to -- a drift between the two would silently
    refuse, or silently admit, the wrong resumes."""

    parser = train_cli.build_arg_parser()
    defaults = parser.parse_args(["--manifest", "m.jsonl"])
    train_cli._validate_args(defaults)

    for key, implied in train_cli._RESUME_SETTINGS_ABSENT_DEFAULTS.items():
        assert key in train_cli._RESUME_SETTINGS_REFUSED, key
        assert getattr(defaults, key) == implied, key


def test_the_loss_weights_are_recorded_in_the_plan_summary_settings(tmp_path):
    tally = SimpleNamespace(
        planned=[],
        skipped=[],
        skip_counts={},
        considered=0,
        threshold_skip_fraction=0.0,
    )
    args = _validator_args(
        tmp_path,
        manifest="m.jsonl",
        confidence_weight=0.25,
        sync_weight=0.5,
        velocity_weight=0.75,
        confidence_alpha=3.0,
        resolved_confidence_alpha=3.0,
    )

    settings = train_cli._plan_summary(tally, args)["settings"]

    assert settings["confidence_weight"] == 0.25
    assert settings["sync_weight"] == 0.5
    assert settings["velocity_weight"] == 0.75
    assert settings["confidence_alpha"] == 3.0
    assert settings["resolved_confidence_alpha"] == 3.0


def test_merged_slots_are_recorded_in_the_plan_summary_settings(tmp_path):
    """Nothing else enforces the _plan_summary entry, and the two head
    geometries' curves are not comparable -- an archived summary must say
    which one produced its numbers."""

    tally = SimpleNamespace(
        planned=[],
        skipped=[],
        skip_counts={},
        considered=0,
        threshold_skip_fraction=0.0,
    )

    for enabled in (False, True):
        args = _validator_args(
            tmp_path, manifest="m.jsonl", merge_synchronized_slots=enabled
        )
        settings = train_cli._plan_summary(tally, args)["settings"]
        assert settings["merge_synchronized_slots"] is enabled


def test_local_checkpointing_is_recorded_in_the_plan_summary_settings(tmp_path):
    """run_summary.json's settings come from _plan_summary, so the flag has to
    land there and not only in the checkpoint -- an archived summary should say
    which memory regime produced its step times."""

    tally = SimpleNamespace(
        planned=[],
        skipped=[],
        skip_counts={},
        considered=0,
        threshold_skip_fraction=0.0,
    )

    for enabled in (False, True):
        args = _validator_args(
            tmp_path, manifest="m.jsonl", encoder_local_checkpointing=enabled
        )
        settings = train_cli._plan_summary(tally, args)["settings"]
        assert settings["encoder_local_checkpointing"] is enabled


def test_the_geometry_inputs_are_recorded_in_the_plan_summary_settings(tmp_path):
    """Zero-init makes a flag-off checkpoint loadable either way, so only the
    summary can say which geometry a curve was trained on."""

    tally = SimpleNamespace(
        planned=[],
        skipped=[],
        skip_counts={},
        considered=0,
        threshold_skip_fraction=0.0,
    )

    for key in ("depth_input", "camera_input"):
        for enabled in (False, True):
            args = _validator_args(tmp_path, manifest="m.jsonl", **{key: enabled})
            settings = train_cli._plan_summary(tally, args)["settings"]
            assert settings[key] is enabled


def test_the_refinement_flags_are_recorded_in_the_plan_summary_settings(tmp_path):
    """A K=1 and a K=3 run write the same checkpoint key set apart from the
    refiner tensors, and the reported `loss` is the final iteration's either
    way, so a curve alone does not say which K and gamma produced it; the
    summary and the stored settings do. Stored in the checkpoint's plain
    types, so a value round-tripped through torch.load(weights_only=True)
    compares equal to a freshly parsed one."""

    tally = SimpleNamespace(
        planned=[],
        skipped=[],
        skip_counts={},
        considered=0,
        threshold_skip_fraction=0.0,
    )

    args = _validator_args(tmp_path, manifest="m.jsonl", refine_iters=3, refine_gamma=0.5)
    settings = train_cli._plan_summary(tally, args)["settings"]
    assert settings["refine_iters"] == 3
    assert settings["refine_gamma"] == 0.5
    stored = train_cli._checkpoint_settings(args)
    assert stored["refine_iters"] == 3 and type(stored["refine_iters"]) is int
    assert stored["refine_gamma"] == 0.5 and type(stored["refine_gamma"]) is float


def test_unusable_refinement_flags_are_refused_at_parse_time(tmp_path):
    """0 iterations would run no head and index an empty list; a bool is an
    int subclass and True would silently mean one; a float count would
    silently truncate in range() -- refused by isinstance, since a Namespace
    can carry one even though the parser's int type never produces it.
    gamma at 0 zeroes every iteration but the last, above 1 inverts the
    discount, and a non-finite value poisons the backwarded scalar while the
    reported loss stays finite. Refused by name at parse time, before the
    model is loaded, in the file's own ValueError voice."""

    for bad in (0, -1, True, 2.0):
        with pytest.raises(ValueError, match="--refine_iters"):
            train_cli._validate_args(_validator_args(tmp_path, refine_iters=bad))
    for bad in (0.0, -0.5, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="--refine_gamma"):
            train_cli._validate_args(_validator_args(tmp_path, refine_gamma=bad))
    train_cli._validate_args(_validator_args(tmp_path, refine_iters=4, refine_gamma=1.0))


def test_unusable_loss_weights_are_refused_at_parse_time(tmp_path):
    for bad in (-1e-9, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="--confidence_weight"):
            train_cli._validate_args(_validator_args(tmp_path, confidence_weight=bad))
        with pytest.raises(ValueError, match="--sync_weight"):
            train_cli._validate_args(_validator_args(tmp_path, sync_weight=bad))
        with pytest.raises(ValueError, match="--velocity_weight"):
            train_cli._validate_args(_validator_args(tmp_path, velocity_weight=bad))
    # Zero is the default and must stay admissible: it is the zeros control.
    train_cli._validate_args(
        _validator_args(
            tmp_path, confidence_weight=0.0, sync_weight=0.0, velocity_weight=0.0
        )
    )


def test_the_confidence_alpha_flag_parses_auto_and_refuses_the_rest(tmp_path):
    args = _validator_args(tmp_path, confidence_alpha="auto")
    train_cli._validate_args(args)
    assert args.confidence_alpha is None, "'auto' means resolve it later"
    assert args.resolved_confidence_alpha is None

    args = _validator_args(tmp_path, confidence_alpha="2.5")
    train_cli._validate_args(args)
    assert args.confidence_alpha == 2.5
    # An explicit value is pinned from the start; nothing resolves over it.
    assert args.resolved_confidence_alpha == 2.5

    for bad in ("", "none", "AUTOMATIC", "0", "-1", "nan", "inf"):
        with pytest.raises(ValueError, match="--confidence_alpha"):
            train_cli._validate_args(_validator_args(tmp_path, confidence_alpha=bad))


def test_the_sync_term_needs_a_window_that_can_hold_a_synchronized_pair(tmp_path):
    """--min_views 1 admits a single-camera window, which has no slot pair
    sharing a time index; synchronized_differences raises rather than returning
    an empty mean, and that would kill the run mid-step as something the loop's
    scene-skip policy cannot absorb."""

    with pytest.raises(ValueError, match="--sync_weight needs --min_views >= 2"):
        train_cli._validate_args(
            _validator_args(tmp_path, sync_weight=0.5, min_views=1)
        )
    # Off, the same window is nobody's problem.
    train_cli._validate_args(_validator_args(tmp_path, sync_weight=0.0, min_views=1))


def test_sync_weight_with_merged_slots_is_refused_at_parse_time(tmp_path):
    """The merged head emits one field per time, so the sync term has no pair
    to compare -- and rather than a silent no-op, synchronized_differences
    would raise deep inside the first step, after a full model load. The
    refusal here names both flags before anything is loaded."""

    with pytest.raises(ValueError, match="--merge_synchronized_slots"):
        train_cli._validate_args(
            _validator_args(tmp_path, sync_weight=0.5, merge_synchronized_slots=True)
        )
    # Each flag alone stays admissible.
    train_cli._validate_args(_validator_args(tmp_path, sync_weight=0.5))
    train_cli._validate_args(_validator_args(tmp_path, merge_synchronized_slots=True))


def test_merged_slots_no_longer_need_two_views(tmp_path):
    """At one camera the merged head still runs the merged branch -- the keys
    are that slot's camera token plus its own patches -- so head geometry no
    longer flips per step and the old --min_views >= 2 refusal has no premise
    left. Whether monocular rows join the stream is a submit-time decision."""

    train_cli._validate_args(
        _validator_args(tmp_path, merge_synchronized_slots=True, min_views=1)
    )
    train_cli._validate_args(
        _validator_args(tmp_path, merge_synchronized_slots=True, min_views=2)
    )


def test_the_unsupervisable_fraction_is_range_checked_at_parse_time(tmp_path):
    """A share outside [0, 1] would silently disable the bound or fire it on
    the first skip; refused by name, like --max_unreplayable_fraction."""

    for value in (1.5, -0.1):
        with pytest.raises(
            ValueError, match=r"--max_unsupervisable_fraction must be in \[0, 1\]"
        ):
            train_cli._validate_args(
                _validator_args(tmp_path, max_unsupervisable_fraction=value)
            )
    for value in (0.0, 1.0):
        train_cli._validate_args(
            _validator_args(tmp_path, max_unsupervisable_fraction=value)
        )


def test_dropped_confidence_samples_are_warned_once_and_totalled(tmp_path, capsys):
    """The one signal that the per-anchor shares stopped matching the mask.

    ``anchor_confidence_counts`` cannot see prediction- or confidence-finiteness,
    so it is exact only while nothing goes non-finite -- and `expp1` is 1+exp(x),
    which overflows above a float32 logit of about 88.7. Warned once rather than
    per step: at 20k steps a per-step warning buries the first occurrence, which
    is the one worth reading.
    """

    train_cli._STOP_REQUESTED.clear()

    def dropping_step(**kw):
        loss = kw["model"](torch.ones(1, 3)).sum()
        loss.backward()
        kw["optimizer"].step()
        kw["optimizer"].zero_grad(set_to_none=True)
        return train_cli.StepOutcome(
            step=kw["step"],
            seq_name=kw["plan"].seq_name,
            loss=float(loss.item()),
            metric_error_m=0.0,
            sample_count=1,
            alignment_scale=1.0,
            alignment_residual_m=0.0,
            learning_rates=list(kw["learning_rates"]),
            gradient_norms={},
            confidence_dropped={
                "total": 3,
                "target_nonfinite": 1,
                "prediction_nonfinite": 1,
                "confidence_nonfinite": 2,
            },
        )

    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=4, confidence_weight=0.25),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=dropping_step,
        output_dir=tmp_path,
    )

    errors = capsys.readouterr().err
    assert errors.count("dropped from the confidence term") == 1, "warned once"
    assert "step=0" in errors, "the FIRST occurrence is the one that gets named"
    # Every step still counts toward the run total, warning or not.
    assert result["confidence_dropped_totals"] == {
        "total": 12,
        "target_nonfinite": 4,
        "prediction_nonfinite": 4,
        "confidence_nonfinite": 8,
    }
    # And each step's own counts survive in the history file.
    lines = [
        json.loads(line)
        for line in (tmp_path / "history.jsonl").read_text().strip().splitlines()
    ]
    assert all(entry["confidence_dropped"]["total"] == 3 for entry in lines)


def test_a_run_that_drops_nothing_reports_an_empty_total_not_a_warning(
    tmp_path, capsys
):
    """A position-only run never looked, which is not the same finding as a
    confidence run that looked and found nothing wrong."""

    train_cli._STOP_REQUESTED.clear()
    recorded: list[_Recorded] = []
    _, result = _run(tmp_path, _loop_args(tmp_path, num_steps=4), recorded)

    assert result["confidence_dropped_totals"] == {}
    assert "dropped from the confidence term" not in capsys.readouterr().err


def test_the_eval_is_position_only_whatever_the_training_flags_say(
    tmp_path, monkeypatch
):
    """The held-out curve must stay comparable to the zeros control and to every
    other arm, so the eval never builds the extra terms -- and the shuffled arm
    is a second full pass whose dense terms would be built and thrown away."""

    import arc.training as training_package

    seen: list[dict] = []
    real_loss = training_package.sparse_tracking_loss

    def recording(*args, **kwargs):
        seen.append(kwargs)
        return real_loss(*args, **kwargs)

    scene = _cpu_eval_scene(monkeypatch)
    monkeypatch.setattr(training_package, "sparse_tracking_loss", recording)

    height, width = scene.views[0]["img"].shape[-2:]
    train_cli.evaluate_held_out(
        model=_FakeArc(scene.num_observations, height, width),
        plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
        scene_provider=lambda plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=0,
        output_dir=tmp_path,
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
    )

    assert seen, "the eval must have scored something"
    for call in seen:
        assert "confidence_weight" not in call
        assert "sync_weight" not in call
        assert "confidence_alpha" not in call
        # The velocity term is no different: its residual reaches the eval
        # as a no_grad diagnostic, never as a weight, so position_loss stays
        # comparable across arms.
        assert "velocity_weight" not in call


def test_a_malformed_anchor_pair_is_refused_at_parse_time():
    # int() alone would admit "+1:0", " 1 : 2 ", unicode digits and "1_0:0"
    # (slot TEN) -- each either misleading or a slot the user never typed, so
    # the parse takes plain ASCII decimals only.
    for bad in (
        ["0"],
        ["0:0:0"],
        ["a:0"],
        ["-1:0"],
        ["0:-1"],
        ["+1:0"],
        ["1_0:0"],
        [" 1 : 2 "],
        [],
    ):
        with pytest.raises(ValueError):
            train_cli.parse_query_anchor_slots(bad, flag="--query_anchors")
    # "00:0" parses to the same slot as "0:0": a duplicate, not a new anchor.
    with pytest.raises(ValueError, match="--query_anchors 0:0 is listed more than once"):
        train_cli.parse_query_anchor_slots(["0:0", "00:0"], flag="--query_anchors")
    # The refusals name the flag the values came from.
    with pytest.raises(ValueError, match="^--eval_query_anchors entries must look like"):
        train_cli.parse_query_anchor_slots(["0"], flag="--eval_query_anchors")
    # Order is preserved, never sorted: the first anchor owns the Sim(3).
    assert train_cli.parse_query_anchor_slots(
        ["1:0", "0:0"], flag="--query_anchors"
    ) == ((1, 0), (0, 0))


def _validator_args(tmp_path, **overrides):
    """_loop_args plus the flags only _validate_args reads."""

    merged = {
        "max_unreplayable_fraction": 0.02,
        "val_scenes_file": None,
        "val_data_root": None,
        # The decoder group's rate, which main's build_optimizer reads rather
        # than the loop; the parser's default.
        "lr": 1e-5,
        # Optional rates: None means "follow --lr", which is what the parser
        # defaults to and the only value that skips the finite/positive check.
        "embedding_lr": None,
        "encoder_lr": None,
        # _validate_args parses this one in place, so unlike _loop_args it starts
        # as the parser's raw string.
        "confidence_alpha": "auto",
        # The scene-source flags _validate_args settles first: a manifest (from
        # _loop_args) and no pool, with every sampler flag at the parser's None
        # default and neither action requested.
        "scene_pool": None,
        "sampler_from_manifest": None,
        "build_pool_index": False,
        "sampler_seed": None,
        "view_count_weights": None,
        "transform_probability": None,
        "extra_pool_weight": None,
        "check_clips": False,
        # Range-checked by _validate_args at any world size; the parser's default.
        "collective_timeout_minutes": 120,
    }
    merged.update(overrides)
    return _loop_args(tmp_path, **merged)


def test_an_anchor_view_slot_min_views_cannot_guarantee_is_refused_at_parse_time(
    tmp_path,
):
    args = _validator_args(tmp_path, query_anchors=["0:0", "2:0"], min_views=2)
    with pytest.raises(ValueError, match="--min_views >= 3"):
        train_cli._validate_args(args)

    # The same spec is fine once min_views guarantees the slot on every step.
    args = _validator_args(tmp_path, query_anchors=["0:0", "2:0"], min_views=3)
    train_cli._validate_args(args)


def test_adaptive_admits_a_view_slot_min_views_cannot_guarantee(tmp_path):
    """This check is precisely what the flag exists to lift.

    --min_views is a per-run floor, so it can only answer "does every step seat
    this slot?" -- the question adaptive stops asking. Raising min_views to 4
    instead is the alternative, and it deletes 17,624 of the manifest's 69,344
    replayable rows. The plan-time check takes over, on the real windows.
    """

    args = _validator_args(
        tmp_path,
        query_anchors=["0:0", "3:0"],
        min_views=2,
        adaptive_query_anchors=True,
    )
    train_cli._validate_args(args)
    assert args.query_anchors == ["0:0", "3:0"], "canonicalized, order preserved"

    # And it is only lifted by the flag.
    with pytest.raises(ValueError, match="--min_views >= 4"):
        train_cli._validate_args(
            _validator_args(tmp_path, query_anchors=["0:0", "3:0"], min_views=2)
        )


def test_adaptive_seats_what_the_held_out_window_holds_and_drops_the_rest(tmp_path):
    """The case this whole change exists for, and the run job 19857965 died on.

    Each step's camera count decides its anchor count, so the spec is as wide as
    the manifest's widest step -- 6 views -- while the held-out window is a fixed
    4 cameras. Under a ceiling an unseatable val slot is expected rather than a
    typo, and the guard that used to refuse it rested on eval/*/metrics.json
    recording the full spec; the eval now records what seated, so the reason is
    gone.

    The provider call is the substance here, not a garnish. resolve_query_anchors
    is the single anchor-resolution path every plan goes through, training and
    held-out alike, and asserting it against the flag-only helper is what proves
    the two cannot drift -- which is the only thing making the parse-time verdict
    trustworthy.
    """

    scenes = tmp_path / "val.json"
    scenes.write_text(json.dumps(["0000"]))
    args = _validator_args(
        tmp_path,
        query_anchors=["0:0", "1:0", "2:0", "3:0", "4:0", "5:0"],
        min_views=2,
        adaptive_query_anchors=True,
        val_scenes_file=str(scenes),
        val_data_root="/held",
    )

    train_cli._validate_args(args)
    assert args.query_anchors == ["0:0", "1:0", "2:0", "3:0", "4:0", "5:0"], (
        "the spec is recorded whole; only what the window seats is narrowed"
    )
    assert train_cli._val_anchor_slots(args) == ((0, 0), (1, 0), (2, 0), (3, 0))

    # The WINDOW is untouched -- 4 cameras x 12 times, exactly as before. This
    # change moves which anchors resolve inside it, never the window itself.
    plan = train_cli._val_plans(args)[0]
    assert len(plan.cameras) == 4 and len(plan.times) == 12
    provider = MVTrackerSceneProvider(
        query_anchor_slots=train_cli.parse_query_anchor_slots(
            args.query_anchors, flag="--query_anchors"
        ),
        adaptive_query_anchors=True,
    )
    assert provider.resolve_query_anchors(plan) == ((0, 0), (1, 0), (2, 0), (3, 0)), (
        "the provider seats the same four the parse-time helper promised"
    )

    # The same drop rule on the time axis: 48 observations over 4 val cameras
    # seat 12 times, so slot 12 does not exist and adaptive drops it too.
    args = _validator_args(
        tmp_path,
        query_anchors=["0:0", "0:12"],
        adaptive_query_anchors=True,
        val_scenes_file=str(scenes),
        val_data_root="/held",
    )
    train_cli._validate_args(args)
    assert train_cli._val_anchor_slots(args) == ((0, 0),)


def test_a_held_out_window_that_seats_no_anchor_at_all_is_refused(tmp_path):
    """Adaptive drops what the window cannot hold, but not down to nothing.

    An eval that seats no anchor supervises nothing and writes a null loss at
    every boundary, producing no curve -- the held-out mirror of the
    training-side rule that at least one slot must seat on every planned step.
    """

    args = _validator_args(
        tmp_path,
        query_anchors=["5:0"],
        min_views=6,
        adaptive_query_anchors=True,
        val_scenes_file="val.json",
        val_data_root="/held",
    )
    with pytest.raises(ValueError, match="the eval would supervise nothing"):
        train_cli._validate_args(args)


def test_the_held_out_seating_check_stays_strict_without_the_flag(tmp_path):
    """Job 19857965's exact refusal, still fatal under a contract.

    Without --adaptive_query_anchors the spec is a promise about one fixed
    window, so a slot that window cannot seat is a typo and nothing else --
    --min_views is a per-step floor on the TRAINING stream and cannot speak for
    the held-out one.
    """

    args = _validator_args(
        tmp_path,
        query_anchors=["0:0", "1:0", "2:0", "3:0", "4:0", "5:0"],
        # High enough that the --min_views check passes, so the val check is what
        # fires rather than being masked by the earlier one.
        min_views=6,
        val_scenes_file="val.json",
        val_data_root="/held",
    )
    with pytest.raises(
        ValueError, match=r"view slot 4 does not fit the held-out window's 4 cameras"
    ):
        train_cli._validate_args(args)


def test_the_anchor_spec_is_canonicalized_format_only_and_order_preserving(tmp_path):
    args = _validator_args(tmp_path, query_anchors=["01:02", "1:0", "0:0"])
    train_cli._validate_args(args)
    assert args.query_anchors == ["1:2", "1:0", "0:0"], (
        "zero-padding normalized, order untouched"
    )


def test_an_anchor_the_val_window_cannot_seat_is_refused_at_parse_time(tmp_path):
    args = _validator_args(
        tmp_path,
        query_anchors=["1:0"],
        val_scenes_file="val.json",
        val_data_root="/held",
        val_cameras=[0],
        min_views=2,
    )
    with pytest.raises(ValueError, match="held-out window"):
        train_cli._validate_args(args)

    # 48 observations over 4 val cameras seat 12 times; slot 12 does not exist.
    args = _validator_args(
        tmp_path,
        query_anchors=["0:12"],
        val_scenes_file="val.json",
        val_data_root="/held",
    )
    with pytest.raises(ValueError, match="held-out window"):
        train_cli._validate_args(args)


def test_a_held_out_window_wider_than_the_budget_is_refused_by_flag(tmp_path):
    """Four cameras under a budget of two seat no time: refused naming both
    flags, where select_times would have said 'no frames fit' and named
    neither. Exactly as many cameras as the budget seat one time."""

    held_out = dict(val_scenes_file="val.json", val_data_root="/held", min_views=1)
    with pytest.raises(
        ValueError, match="--val_cameras lists 4 cameras, more than --observation_budget 2"
    ):
        train_cli._validate_args(_validator_args(tmp_path, observation_budget=2, **held_out))
    train_cli._validate_args(
        _validator_args(tmp_path, observation_budget=4, val_cameras=[0, 1, 2, 3], **held_out)
    )


def test_the_val_window_is_clamped_by_the_held_out_clip_length(tmp_path):
    """The traceback: budget 60 over 4 cameras asked for 15 times at stride 2,
    frames 0..28, and build_scene refused frame 24 against a 24-frame clip --
    after the model load. The clip length is loader configuration, so the window
    is clamped to it here, from flags, exactly as select_times clamps a training
    step to its row's seq_len."""

    scenes = tmp_path / "val.json"
    scenes.write_text(json.dumps(["0000"]))
    args = _validator_args(
        tmp_path,
        observation_budget=60,
        val_scenes_file=str(scenes),
        val_data_root="/held",
    )
    train_cli._validate_args(args)

    assert train_cli._val_time_count(args) == 12
    plan = train_cli._val_plans(args)[0]
    assert plan.times == tuple(range(0, 24, 2))
    assert plan.times[-1] == 22 < args.val_seq_len

    # The flag is what decides it: a longer clip lets the budget's 15 through.
    args.val_seq_len = 30
    assert train_cli._val_time_count(args) == 15
    assert train_cli._val_plans(args)[0].times[-1] == 28


@pytest.mark.parametrize(
    "budget, times", [(24, 6), (36, 9), (40, 10), (44, 11), (48, 12)]
)
def test_the_val_window_is_unchanged_at_every_archived_budget(tmp_path, budget, times):
    """Every budget an archived run used seats at most 12 times at stride 2, which
    is exactly what a 24-frame clip holds -- so the clamp is inert for all of
    them and bites only from 52 up, where today's window crashes."""

    args = _validator_args(
        tmp_path,
        observation_budget=budget,
        val_scenes_file="val.json",
        val_data_root="/held",
    )
    train_cli._validate_args(args)

    assert train_cli._val_time_count(args) == times == min(budget // 4, 32)


def test_the_parse_time_anchor_check_sees_the_clamped_window(tmp_path):
    """The clamp lives in _val_time_count, not only in _val_plans.

    Clamping the plans alone would leave the parse-time check vouching for slot
    12 while the plan seats 0..11, and resolve_query_anchors would then refuse
    it from run_training -- the same line, after the same model load.
    """

    # Strict: refused at parse time, naming the window the clamp produced.
    args = _validator_args(
        tmp_path,
        observation_budget=60,
        query_anchors=["0:12"],
        val_scenes_file="val.json",
        val_data_root="/held",
    )
    with pytest.raises(
        ValueError, match="time slot 12 does not fit the held-out window's 12 times"
    ):
        train_cli._validate_args(args)

    # Adaptive: dropped, and the provider drops the same one from the plan.
    scenes = tmp_path / "val.json"
    scenes.write_text(json.dumps(["0000"]))
    args = _validator_args(
        tmp_path,
        observation_budget=60,
        query_anchors=["0:0", "0:12"],
        adaptive_query_anchors=True,
        val_scenes_file=str(scenes),
        val_data_root="/held",
    )
    train_cli._validate_args(args)
    assert train_cli._val_anchor_slots(args) == ((0, 0),)
    provider = MVTrackerSceneProvider(
        query_anchor_slots=train_cli.parse_query_anchor_slots(
            args.query_anchors, flag="--query_anchors"
        ),
        adaptive_query_anchors=True,
    )
    assert provider.resolve_query_anchors(train_cli._val_plans(args)[0]) == ((0, 0),)


def test_an_anchor_time_slot_a_planned_step_cannot_seat_is_refused_under_plan_only(
    tmp_path, monkeypatch, capsys
):
    """Caught at submit time, GPU-free, naming the step that cannot seat it.

    A step's window length is budget // views, capped by the record's own
    window -- so a time slot can fit every step but one, and that one would
    otherwise fail hours into an allocation.
    """

    from test_manifest_plan import _write_manifest

    records = [
        _record(step=0, seq_name="0000"),
        # seq_len 2 at stride 2 seats exactly one time, so time slot 1 cannot.
        _record(step=1, seq_name="0001", seq_len=2),
    ]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--manifest",
            str(manifest),
            "--plan_only",
            "--query_anchors",
            "0:0",
            "0:1",
        ],
    )

    with pytest.raises(SystemExit) as exit_info:
        train_cli.main()

    assert exit_info.value.code == 2
    error_output = capsys.readouterr().err
    assert "0:1" in error_output and "'0001'" in error_output


def _plan_only(monkeypatch, manifest, *extra):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_temporal_tracking.py",
            "--manifest",
            str(manifest),
            "--plan_only",
            *extra,
        ],
    )


def test_adaptive_admits_a_time_slot_only_some_steps_can_seat(
    tmp_path, monkeypatch, capsys
):
    """The same manifest the strict check refuses, and the point of the flag.

    One short window vetoes the slot for every other step under the contract;
    under the ceiling it costs that one step its second anchor and nothing else.
    """

    from test_manifest_plan import _write_manifest

    records = [
        _record(step=0, seq_name="0000"),
        # seq_len 2 at stride 2 seats exactly one time, so time slot 1 cannot.
        _record(step=1, seq_name="0001", seq_len=2),
    ]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    _plan_only(
        monkeypatch,
        manifest,
        "--adaptive_query_anchors",
        "--query_anchors",
        "0:0",
        "0:1",
    )

    train_cli.main()

    assert "PASS planned 2 steps" in capsys.readouterr().out


def test_a_slot_no_planned_step_can_seat_is_refused_under_adaptive(
    tmp_path, monkeypatch, capsys
):
    """Adaptive drops what a step cannot seat, so a slot no step can seat would
    otherwise be silently inert for the whole run. Still the typo guard the
    strict check was, still GPU-free at submit time."""

    from test_manifest_plan import _write_manifest

    records = [_record(step=index, seq_name=f"{index:04d}") for index in range(2)]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    _plan_only(
        monkeypatch,
        manifest,
        "--adaptive_query_anchors",
        "--query_anchors",
        "0:0",
        "1:0",
        # Every planned step seats 4 views x 12 times (budget 48 // 4), so this
        # one is beyond the widest window the manifest can produce.
        "0:20",
    )

    with pytest.raises(SystemExit) as exit_info:
        train_cli.main()

    assert exit_info.value.code == 2
    error_output = capsys.readouterr().err
    # Names the slot that seats nowhere, and only that one: 1:0 seats fine.
    assert "0:20" in error_output and "1:0" not in error_output


def test_a_spec_with_no_always_seatable_slot_is_refused_under_adaptive(
    tmp_path, monkeypatch, capsys
):
    """Every slot seating somewhere is not enough on its own.

    With 1:0 dropped on the 1-view step and 0:1 dropped on the short-window
    step, each slot seats somewhere and one step seats neither -- which resolves
    to an empty anchor tuple and dies inside build_scene, mid-run. 0:0 always
    seats, and the message says so.
    """

    from test_manifest_plan import _write_manifest

    records = [
        _record(step=0, seq_name="0000"),
        # One view and one time: seats neither 1:0 nor 0:1.
        _record(step=1, seq_name="0001", views=[0], seq_len=2),
    ]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    _plan_only(
        monkeypatch,
        manifest,
        "--adaptive_query_anchors",
        "--min_views",
        "1",
        "--query_anchors",
        "1:0",
        "0:1",
    )

    with pytest.raises(SystemExit) as exit_info:
        train_cli.main()

    assert exit_info.value.code == 2
    error_output = capsys.readouterr().err
    assert "no --query_anchors slot seats on all 2 planned steps" in error_output
    assert "0:0" in error_output

    # Adding 0:0 is the fix the message names, and it is enough.
    _plan_only(
        monkeypatch,
        manifest,
        "--adaptive_query_anchors",
        "--min_views",
        "1",
        "--query_anchors",
        "1:0",
        "0:1",
        "0:0",
    )
    train_cli.main()
    assert "PASS planned 2 steps" in capsys.readouterr().out


def test_the_default_anchor_spec_plans_exactly_as_before(tmp_path, monkeypatch, capsys):
    """--plan_only with defaults passes and records the single-anchor spec."""

    from test_manifest_plan import _write_manifest

    records = [_record(step=index, seq_name=f"{index:04d}") for index in range(2)]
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

    assert "PASS planned 2 steps" in capsys.readouterr().out
    settings = json.loads(out.read_text())["settings"]
    assert settings["query_anchors"] == ["0:0"]
    # No held-out set, so there is no window to seat anything -- distinct from a
    # window that seats nothing, which _validate_args refuses outright.
    assert settings["realized_val_query_anchors"] is None


def test_a_wide_adaptive_spec_plans_against_a_narrower_held_out_window(
    tmp_path, monkeypatch, capsys
):
    """The submit-time check the cluster run was blocked on, end to end.

    The manifest's steps carry 2-6 views and the held-out window a fixed 4
    cameras, so the spec is deliberately wider than that window. It must plan
    GPU-free, and the summary must say both things: the six that were asked for,
    and the four the eval will actually seat.
    """

    from test_manifest_plan import _write_manifest

    records = [
        _record(step=0, seq_name="0000", views=[0, 1, 2, 3, 4, 5]),
        _record(step=1, seq_name="0001", views=[0, 1]),
    ]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    scenes = tmp_path / "val.json"
    scenes.write_text(json.dumps(["9000", "9001"]))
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
            "--adaptive_query_anchors",
            "--query_anchors",
            "0:0",
            "1:0",
            "2:0",
            "3:0",
            "4:0",
            "5:0",
            "--val_scenes_file",
            str(scenes),
            "--val_data_root",
            "/held",
        ],
    )

    train_cli.main()

    assert "PASS planned 2 steps" in capsys.readouterr().out
    settings = json.loads(out.read_text())["settings"]
    assert settings["query_anchors"] == ["0:0", "1:0", "2:0", "3:0", "4:0", "5:0"]
    assert settings["realized_val_query_anchors"] == ["0:0", "1:0", "2:0", "3:0"]


def test_the_anchor_spec_is_recorded_in_the_checkpoint_settings(tmp_path):
    train_cli._STOP_REQUESTED.clear()
    _run(tmp_path / "a", _loop_args(tmp_path, num_steps=4), [])
    payload = read_trainer_state(tmp_path / "a" / "train_state.pt")
    assert payload["settings"]["query_anchors"] == ["0:0"]
    assert isinstance(payload["settings"]["query_anchors"], list)

    # And the wiring end to end: resuming under a different spec is refused
    # before any state is restored.
    with pytest.raises(RuntimeError, match="query_anchors"):
        _run(
            tmp_path / "b",
            _loop_args(
                tmp_path,
                num_steps=4,
                resume=str(tmp_path / "a" / "train_state.pt"),
                query_anchors=["0:0", "1:0"],
            ),
            [],
        )


def test_flipping_the_adaptive_flag_on_resume_is_refused(tmp_path):
    """Stream-defining on its own: the same slot strings supervise a different
    set of observations depending on whether a step may drop from them, so a
    "resumed" run would train a different stream under a continuing counter."""

    train_cli._STOP_REQUESTED.clear()
    _run(tmp_path / "a", _loop_args(tmp_path / "a", num_steps=4), [])
    payload = read_trainer_state(tmp_path / "a" / "train_state.pt")
    assert payload["settings"]["adaptive_query_anchors"] is False

    with pytest.raises(RuntimeError, match="adaptive_query_anchors"):
        _run(
            tmp_path / "b",
            _loop_args(
                tmp_path / "b",
                num_steps=4,
                resume=str(tmp_path / "a" / "train_state.pt"),
                adaptive_query_anchors=True,
            ),
            [],
        )


def test_switching_on_local_checkpointing_across_a_resume_warns_and_continues(
    tmp_path, capsys
):
    """The OOM rescue, and the reason this key warns instead of refusing.

    A run that dies on torch.OutOfMemoryError must be recoverable from its last
    checkpoint by resuming with checkpointing on -- job 19819006 is the case that
    motivated it. Refusing would force a restart, and the flag's most valuable
    use would be unavailable exactly when it is needed.
    """

    train_cli._STOP_REQUESTED.clear()
    _run(tmp_path / "a", _loop_args(tmp_path / "a", num_steps=4), [])
    payload = read_trainer_state(tmp_path / "a" / "train_state.pt")
    assert payload["settings"]["encoder_local_checkpointing"] is False

    second: list[_Recorded] = []
    _run(
        tmp_path / "b",
        _loop_args(
            tmp_path / "b",
            num_steps=6,
            resume=str(tmp_path / "a" / "train_state.pt"),
            encoder_local_checkpointing=True,
        ),
        second,
    )

    error_output = capsys.readouterr().err
    assert "encoder_local_checkpointing=False" in error_output
    assert "encoder_local_checkpointing=True" in error_output
    assert [r.step for r in second] == [4, 5]


def test_a_checkpoint_predating_local_checkpointing_resumes_silently(tmp_path):
    """Absent means absent, not False-by-implication.

    The key is in the warned tier, and check_resume_settings compares a warned key
    only when the checkpoint carries it -- which is why it deliberately has no
    _RESUME_SETTINGS_ABSENT_DEFAULTS entry. A pre-flag checkpoint therefore
    resumes without a warning, whether or not the new run sets the flag.
    """

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del stored["encoder_local_checkpointing"]

    for enabled in (False, True):
        assert train_cli.check_resume_settings(
            stored, _loop_args(tmp_path, encoder_local_checkpointing=enabled)
        ) == []


def test_local_checkpointing_is_warned_rather_than_refused(tmp_path):
    """The tier itself, pinned.

    Recomputation re-runs identical math in the identical dtype and differs only
    in reduction order -- a perturbation the size of the atomicAdd nondeterminism
    this backward already carries. Moving it to the refused tier would be a
    behaviour change, not a tightening, so it is asserted rather than left to the
    tuple's reading order.
    """

    assert "encoder_local_checkpointing" in train_cli._RESUME_SETTINGS_WARNED
    assert "encoder_local_checkpointing" not in train_cli._RESUME_SETTINGS_REFUSED
    assert (
        "encoder_local_checkpointing"
        not in train_cli._RESUME_SETTINGS_ABSENT_DEFAULTS
    )


def test_eligibility_counts_sum_over_executed_steps_into_the_totals(tmp_path):
    """The run-level split the 2-anchor question is answered from.

    Summed over executed steps only: a skipped scene load contributes nothing,
    so the totals stay consistent with steps_counted as their denominator.
    """

    plans = _plans(4)
    failing = plans[1].seq_name

    def provider(plan):
        if plan.seq_name == failing:
            raise SceneProviderError(f"scene {plan.seq_name!r} is not in the pool")
        return SimpleNamespace(name=plan.seq_name, views=[])

    def step_fn(*, step, plan, **_):
        return train_cli.StepOutcome(
            step=step,
            seq_name=plan.seq_name,
            loss=0.0,
            metric_error_m=0.0,
            sample_count=1,
            alignment_scale=1.0,
            alignment_residual_m=0.0,
            learning_rates=[1e-3],
            gradient_norms={},
            eligibility={
                "total_query_count": 10,
                "eligible_query_count": 6,
                "rejected": {"query_time_mismatch": 3, "not_visible_in_anchor": 1},
            },
        )

    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=plans,
        args=_loop_args(tmp_path, num_steps=4),
        scene_provider=provider,
        step_fn=step_fn,
        output_dir=tmp_path,
    )

    totals = result["eligibility_totals"]
    assert totals["steps_counted"] == 3, "the skipped step contributes nothing"
    assert totals["total_query_count"] == 30
    assert totals["eligible_query_count"] == 18
    assert totals["rejected"]["query_time_mismatch"] == 9
    assert totals["rejected"]["not_visible_in_anchor"] == 3
    # Every stage is present with an explicit zero, so the summary's split is
    # readable without knowing the stage list by heart.
    assert set(totals["rejected"]) == set(train_cli.ELIGIBILITY_REJECTION_STAGES)
    assert totals["rejected"]["projection"] == 0


def test_steps_without_eligibility_reports_leave_the_totals_at_zero(tmp_path):
    """Injected step functions that report no split must not fake one."""

    train_cli._STOP_REQUESTED.clear()
    _, result = _run(tmp_path, _loop_args(tmp_path, num_steps=4), [])

    assert result["eligibility_totals"] == {
        "steps_counted": 0,
        "total_query_count": 0,
        "eligible_query_count": 0,
        "rejected": dict.fromkeys(train_cli.ELIGIBILITY_REJECTION_STAGES, 0),
    }
    # Same rule for the anchor histogram, and the same reason: a step that
    # reports no counts must not be filed as a step that realized zero anchors.
    assert result["realized_anchor_counts"] == {
        "steps_counted": 0,
        "seated": {},
    }


def test_the_realized_anchor_histogram_records_what_each_step_seated(tmp_path):
    """Under --adaptive_query_anchors the spec is a ceiling, so it stops being
    an answer to "how many anchors did this run realize?" -- this histogram is.

    Seated only. Step 2 seats four anchors and one supervises nothing, and it
    still files under 4: what a step did with them is per step, and
    history.jsonl already records it as anchor_sample_counts.
    """

    train_cli._STOP_REQUESTED.clear()
    counts = {0: [5, 5, 5, 5], 1: [5, 5], 2: [5, 5, 0, 5], 3: [5, 5]}

    def step_fn(*, plan, learning_rates, step, **_):
        return train_cli.StepOutcome(
            step=step,
            seq_name=plan.seq_name,
            loss=0.0,
            metric_error_m=0.0,
            sample_count=1,
            alignment_scale=1.0,
            alignment_residual_m=0.0,
            learning_rates=list(learning_rates),
            gradient_norms={},
            anchor_sample_counts=counts[step],
        )

    model = _toy_model()
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    result = train_cli.run_training(
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=4, adaptive_query_anchors=True),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=step_fn,
        output_dir=tmp_path,
    )

    assert result["realized_anchor_counts"] == {
        "steps_counted": 4,
        "seated": {2: 2, 4: 2},
    }
    # Sorted by count, so the histogram reads as a distribution rather than in
    # whatever order the steps happened to arrive.
    assert list(result["realized_anchor_counts"]["seated"]) == [2, 4]


def test_a_skipped_scene_load_is_absent_from_the_anchor_histogram(tmp_path):
    """steps_counted is the denominator, so it must count executed steps only."""

    train_cli._STOP_REQUESTED.clear()
    plans = _plans(4)
    failing = plans[1].seq_name

    def provider(plan):
        if plan.seq_name == failing:
            raise SceneProviderError("scene 'x' is not in the pool at '/p' (0 scenes)")
        return SimpleNamespace(name=plan.seq_name)

    def step_fn(*, plan, learning_rates, step, **_):
        return train_cli.StepOutcome(
            step=step,
            seq_name=plan.seq_name,
            loss=0.0,
            metric_error_m=0.0,
            sample_count=1,
            alignment_scale=1.0,
            alignment_residual_m=0.0,
            learning_rates=list(learning_rates),
            gradient_norms={},
            anchor_sample_counts=[7, 7, 7],
        )

    model = _toy_model()
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    result = train_cli.run_training(
        model=model,
        optimizer=optimizer,
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=plans,
        args=_loop_args(
            tmp_path,
            num_steps=4,
            adaptive_query_anchors=True,
            max_scene_skip_fraction=1.0,
        ),
        scene_provider=provider,
        step_fn=step_fn,
        output_dir=tmp_path,
    )

    assert result["realized_anchor_counts"]["steps_counted"] == 3
    assert result["realized_anchor_counts"]["seated"] == {3: 3}


# ------------------------------- an unsupervisable held-out scene ---


def test_an_unsupervisable_held_out_scene_is_skipped_and_recorded(
    tmp_path, monkeypatch
):
    """The eval's disposition is the opposite of train_step's, deliberately.

    Anchoring only at time 2 while every fixture query starts at time 0 rejects
    everything at query_time_mismatch, leaving an empty correspondence set. That
    set used to reach `gather_query_anchor_points`, whose `rows.min()` is
    unguarded -- so the scene died with a torch reduction error naming neither
    the scene nor the reason, and the exception escaped `run_training`, skipping
    the post-loop checkpoint and the summary. One bad held-out scene must not end
    a multi-day run, so it is skipped and recorded instead.
    """

    scene = _step_scene(monkeypatch, query_anchors=((0, 2),))
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=5,
        output_dir=tmp_path / "out",
        query_anchors=["0:2"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
    )

    # Scored zero scenes, and said so rather than raising.
    assert metrics["scenes"] == 0
    assert metrics["per_scene"] == []
    # None, not 0.0: an average over nothing is an absence, not a measurement.
    assert metrics["position_loss"] is None
    assert metrics["metric_error_m"] is None

    skipped = metrics["skipped_scenes"]
    assert [entry["scene"] for entry in skipped] == ["0000"]
    assert skipped[0]["reason"] == "no_eligible_correspondences"
    # The split has to travel with the skip, or a reader cannot tell an anchor
    # spec that reaches nothing from a held-out set that is simply missing.
    split = skipped[0]["eligibility"]
    assert split["eligible_query_count"] == 0
    assert split["rejected"]["query_time_mismatch"] == split["total_query_count"] > 0

    # And it reaches the file, which is the only thing a later reader has.
    written = json.loads(
        (tmp_path / "out" / "eval" / "step-5" / "metrics.json").read_text()
    )
    assert written["skipped_scenes"] == skipped
    assert written["scenes"] == 0
    # No prediction bundle for a scene that was never scored.
    assert not (tmp_path / "out" / "eval" / "step-5" / "pred").exists()


def test_one_unsupervisable_held_out_scene_leaves_the_others_scored(
    tmp_path, monkeypatch
):
    """The skip is per scene: the rest of the held-out set still makes a point."""

    good = _cpu_eval_scene(monkeypatch)
    bad = _step_scene(monkeypatch, query_anchors=((0, 2),))
    height, width = good.views[0]["img"].shape[-2:]
    model = _FakeArc(good.num_observations, height, width)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[
            plan_record(_record(seq_name="bad"), budget=48, stride=2),
            plan_record(_record(seq_name="good"), budget=48, stride=2),
        ],
        scene_provider=lambda plan: bad if plan.seq_name == "bad" else good,
        precision="32",
        huber_delta_m=0.05,
        step=1,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
        emit_predictions=False,
    )

    assert [entry["scene"] for entry in metrics["skipped_scenes"]] == ["bad"]
    assert [entry["scene"] for entry in metrics["per_scene"]] == ["good"]
    # "scenes" counts the SCORED ones, so the curve point is not silently an
    # average over a set half of which contributed nothing.
    assert metrics["scenes"] == 1
    assert metrics["position_loss"] is not None


def test_an_unsupervisable_val_scene_does_not_end_the_run(tmp_path, monkeypatch):
    """End to end: the run reaches its full step count and still checkpoints.

    Two held-out scenes rather than one, and not for tidiness: at a one-scene
    held-out set "one bad scene" and "the whole set is unsupervisable" are the
    same event, and the preflight refuses the latter. Two is also the real shape
    -- the policy exists so the good scenes keep producing a curve.
    """

    train_cli._STOP_REQUESTED.clear()
    good = _cpu_eval_scene(monkeypatch)
    bad = _step_scene(monkeypatch, query_anchors=((0, 2),))
    height, width = good.views[0]["img"].shape[-2:]
    model = _FakeArc(good.num_observations, height, width)

    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=4, eval_every=2),
        scene_provider=lambda plan: bad if plan.seq_name == "val-bad" else good,
        step_fn=lambda *, step, plan, **_: train_cli.StepOutcome(
            step=step, seq_name=plan.seq_name, loss=0.0, metric_error_m=0.0,
            sample_count=1, alignment_scale=1.0, alignment_residual_m=0.0,
            learning_rates=[1e-3], gradient_norms={},
        ),
        output_dir=tmp_path,
        held_out=train_cli.HeldOut(
            plans=[
                plan_record(_record(seq_name=name), budget=48, stride=2)
                for name in ("val-bad", "val-good")
            ],
            scene_provider=lambda plan: bad if plan.seq_name == "val-bad" else good,
            benchmark=None,
        ),
    )

    assert result["completed_steps"] == 4, "the run reaches its full step count"
    assert [entry["step"] for entry in result["evaluations"]] == [2, 4]
    first = result["evaluations"][0]
    assert [entry["scene"] for entry in first["skipped_scenes"]] == ["val-bad"]
    assert first["scenes"] == 1, "the good scene still makes the curve point"
    assert first["position_loss"] is not None
    # The post-loop checkpoint is what the escaping exception used to skip.
    assert (tmp_path / "train_state.pt").is_file()


def test_a_wholly_unsupervisable_held_out_set_dies_at_step_zero(
    tmp_path, monkeypatch
):
    """Per scene the skip is right; for the whole set it would produce no curve.

    A held-out set none of whose scenes can be supervised would otherwise spend
    the entire allocation writing `scenes: 0` and a null loss at every boundary
    -- a run that reads as complete and measured nothing, which is exactly what
    the preflight exists to prevent.
    """

    bad = _step_scene(monkeypatch, query_anchors=((0, 2),))
    stepped = []

    with pytest.raises(RuntimeError, match="held-out scenes can be supervised"):
        train_cli.run_training(
            model=_toy_model(),
            optimizer=torch.optim.AdamW(
                [{"params": list(_toy_model().parameters()), "lr": 1e-3}]
            ),
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            plans=_plans(4),
            args=_loop_args(tmp_path, num_steps=4, query_anchors=["0:2"]),
            scene_provider=lambda _plan: bad,
            step_fn=lambda **kwargs: stepped.append(kwargs),
            output_dir=tmp_path,
            held_out=train_cli.HeldOut(
                plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
                scene_provider=lambda _plan: bad,
                benchmark=None,
            ),
        )

    assert stepped == [], "before any training time was spent, which is the point"


# --------------------------------------- the per-step history file ---


def _history(tmp_path):
    return [
        json.loads(line)
        for line in (tmp_path / "history.jsonl").read_text().splitlines()
        if line.strip()
    ]


def test_every_step_is_flushed_to_the_history_file(tmp_path, monkeypatch):
    """The curve has to reach a file, and run_summary.json is not that file.

    gradient_norms (clipped_total included) and the training-stream confidence
    stats were computed every step and discarded: the summary literal has no
    history key, and `json.dumps` on a StepOutcome raises TypeError, which is
    itself proof the key was never written. The step print carries neither.
    """

    train_cli._STOP_REQUESTED.clear()
    scene = _step_scene(monkeypatch)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)

    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(3),
        args=_loop_args(tmp_path, num_steps=3),
        scene_provider=lambda _plan: scene,
        step_fn=train_cli.train_step,
        output_dir=tmp_path,
    )

    records = _history(tmp_path)
    assert [record["step"] for record in records] == [0, 1, 2]
    # One record per StepOutcome field, under the dataclass's own names, so the
    # file and the in-memory history cannot drift into two vocabularies.
    assert set(records[0]) == {
        field.name for field in dataclasses.fields(train_cli.StepOutcome)
    }
    # The two things that were being computed and thrown away.
    assert "clipped_total" in records[0]["gradient_norms"]
    assert records[0]["confidence"] is not None
    assert records[0]["eligibility"]["total_query_count"] > 0
    # Same steps as the returned history, which main() still reads for the peak.
    assert [outcome.step for outcome in result["history"]] == [0, 1, 2]


def test_the_history_survives_a_run_that_never_returns(tmp_path):
    """The reason it is not a summary key.

    run_summary.json is written only after run_training returns, so a segment
    killed by the wall clock -- the normal end of 4 of the run's 5 segments --
    writes none at all. A per-step flush leaves the steps that did happen.
    """

    train_cli._STOP_REQUESTED.clear()

    def dying_step(*, step, plan, **_):
        if step == 2:
            raise RuntimeError("the wall clock, near enough")
        return train_cli.StepOutcome(
            step=step, seq_name=plan.seq_name, loss=float(step), metric_error_m=0.0,
            sample_count=1, alignment_scale=1.0, alignment_residual_m=0.0,
            learning_rates=[1e-3], gradient_norms={},
        )

    model = _toy_model()
    with pytest.raises(RuntimeError, match="wall clock"):
        train_cli.run_training(
            model=model,
            optimizer=torch.optim.AdamW(
                [{"params": list(model.parameters()), "lr": 1e-3}]
            ),
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            plans=_plans(4),
            args=_loop_args(tmp_path, num_steps=4),
            scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
            step_fn=dying_step,
            output_dir=tmp_path,
        )

    assert not (tmp_path / "run_summary.json").exists()
    assert [record["step"] for record in _history(tmp_path)] == [0, 1]


def test_a_resume_rewrites_the_history_from_its_restart_step(tmp_path):
    """A killed segment's uncheckpointed steps must not be recorded twice.

    The gradients of the steps after the last checkpoint were rolled back, so the
    resumed segment recomputes them. Appending would leave two contradictory
    records for the same step number and a curve that doubles back on itself.
    """

    train_cli._STOP_REQUESTED.clear()
    path = tmp_path / "history.jsonl"
    path.write_text(
        "".join(
            json.dumps({"step": step, "seq_name": "old", "loss": 9.0}) + "\n"
            for step in range(4)
        )
    )

    train_cli.open_step_history(tmp_path, start_step=2)

    records = _history(tmp_path)
    assert [record["step"] for record in records] == [0, 1]
    assert all(record["seq_name"] == "old" for record in records), (
        "the checkpointed prefix is kept verbatim"
    )
    # A fresh run, by contrast, keeps whatever is there and appends -- there is
    # nothing to contradict.
    train_cli.open_step_history(tmp_path, start_step=0)
    assert [record["step"] for record in _history(tmp_path)] == [0, 1]


def test_the_history_read_is_the_same_before_the_load_and_at_the_open(tmp_path):
    """main() reads history.jsonl with kept_history_lines before the model
    load, and open_step_history keeps exactly what it said: the rows before a
    resume's start, every row from step 0, a torn last line dropped. Text that
    is not UTF-8 is refused naming the file, like a line edited mid-file."""

    path = tmp_path / "history.jsonl"
    rows = [json.dumps({"step": step, "loss": 1.0}) for step in range(4)]
    for start, tail in ((2, []), (0, []), (2, ['{"step": 4, "lo'])):
        path.write_text("\n".join([*rows, *tail]) + "\n")
        kept, torn = train_cli.kept_history_lines(path, start_step=start)
        assert kept == (rows[:2] if start else rows)
        assert torn == (5 if tail else None)
        train_cli.open_step_history(tmp_path, start_step=start)
        assert path.read_text().splitlines() == kept
    assert train_cli.kept_history_lines(tmp_path / "absent.jsonl", start_step=3) == ([], None)

    path.write_bytes(rows[0].encode() + b"\n\xff\xfe\n" + rows[1].encode() + b"\n")
    with pytest.raises(ValueError, match=r"history\.jsonl is not UTF-8 text"):
        train_cli.kept_history_lines(path, start_step=2)

    # A step that is not an integer is no record at any start step: refused
    # mid-file at step 0 as at a resume, not kept at one and refused at the
    # other.
    path.write_text("\n".join([rows[0], '{"step": "1"}', rows[2]]) + "\n")
    for start in (0, 2):
        with pytest.raises(ValueError, match=r"history\.jsonl:2: not a step record \(step '1'"):
            train_cli.kept_history_lines(path, start_step=start)

    # A whole last record that lost only its newline is rewritten at step 0
    # too, so the next append starts a line of its own.
    path.write_text("\n".join(rows))
    opened = train_cli.open_step_history(tmp_path, start_step=0)
    with opened.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"step": 4, "loss": 1.0}) + "\n")
    assert [record["step"] for record in _history(tmp_path)] == [0, 1, 2, 3, 4]


def test_a_torn_last_history_line_is_dropped_and_a_torn_middle_refused(
    tmp_path, capsys
):
    """Appends are not fsynced, so a crash can tear the last line. A resume
    used to die on it, at every requeue, until someone edited the file; a
    fresh run appended onto it and buried the tear mid-file. Now the last
    line, if torn, is dropped with a warning at any start step, so the next
    append starts clean; an unreadable line anywhere else is refused by line."""

    def write(*tail):
        rows = [json.dumps({"step": step, "loss": 1.0}) for step in range(3)]
        (tmp_path / "history.jsonl").write_text("\n".join([*rows, *tail]))

    write('{"step": 3, "lo')
    train_cli.open_step_history(tmp_path, start_step=2)
    assert [record["step"] for record in _history(tmp_path)] == [0, 1]
    assert "history.jsonl:4 is not a step record" in capsys.readouterr().err

    write('{"step": 3, "lo')
    path = train_cli.open_step_history(tmp_path, start_step=0)
    assert [record["step"] for record in _history(tmp_path)] == [0, 1, 2]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"step": 3, "loss": 1.0}) + "\n")
    assert [record["step"] for record in _history(tmp_path)] == [0, 1, 2, 3]

    rows = [json.dumps({"step": step}) for step in range(3)]
    (tmp_path / "history.jsonl").write_text("\n".join([rows[0], "[1]", rows[2]]) + "\n")
    with pytest.raises(ValueError, match=r"history\.jsonl:2: not a step record"):
        train_cli.open_step_history(tmp_path, start_step=1)


# --------------------------------------------------------- velocity tally ---
def test_the_plan_reports_how_many_steps_can_exercise_the_velocity_term(
    tmp_path, monkeypatch, capsys
):
    """Answerable before a GPU is allocated, which is the whole point.

    The term differences adjacent times, so a step whose slots all carry one
    index contributes nothing to it. `len(plan.times)` IS the distinct count --
    the scene builder assigns `slot % len(times)` -- so the histogram is exact
    without loading a scene.
    """

    from test_manifest_plan import _write_manifest

    records = [
        _record(step=0, seq_name="0000"),
        # seq_len 2 at stride 2 holds exactly one time: no adjacent pair.
        _record(step=1, seq_name="0001", seq_len=2),
    ]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    out = tmp_path / "plan.json"
    _plan_only(monkeypatch, manifest, "--json_out", str(out))

    train_cli.main()

    summary = json.loads(out.read_text())
    # 4 views at budget 48 gives 12 times for the full window, 1 for the short.
    assert summary["distinct_time_indices_per_step"] == {"1": 1, "12": 1}
    assert summary["planned_steps_without_a_velocity_pair"] == 1
    # And printed, not just written: --plan_only is read on a terminal.
    assert "distinct_time_indices_per_step" in capsys.readouterr().out


def test_a_velocity_weight_no_planned_step_can_exercise_is_refused(
    tmp_path, monkeypatch
):
    """A weight nothing can ever build is a config error, not a quiet no-op.

    Per step the term tolerates a one-time window by sitting it out, which is
    right there and wrong for a whole stream -- the run would descend the
    position loss alone for a node-day while `settings.velocity_weight` claimed
    otherwise. Refused GPU-free, like every other plan defect, and only when NO
    step qualifies: a mixed stream is legitimate.
    """

    from test_manifest_plan import _write_manifest

    records = [_record(step=index, seq_name=f"{index:04d}", seq_len=2) for index in range(2)]
    manifest = _write_manifest(tmp_path / "manifest.jsonl", records)
    _plan_only(monkeypatch, manifest, "--velocity_weight", "0.5")

    with pytest.raises(SystemExit):
        train_cli.main()

    # The same manifest is nobody's problem with the term off.
    _plan_only(monkeypatch, manifest)
    train_cli.main()

    # And one qualifying step is enough: the term is allowed to sit steps out.
    mixed = _write_manifest(
        tmp_path / "mixed.jsonl",
        [_record(step=0, seq_name="0000"), _record(step=1, seq_name="0001", seq_len=2)],
    )
    _plan_only(monkeypatch, mixed, "--velocity_weight", "0.5")
    train_cli.main()


def test_a_step_whose_window_holds_one_time_omits_the_term_and_is_counted(
    tmp_path, monkeypatch
):
    """A narrow window sits the term out; the run says so rather than raising."""

    train_cli._STOP_REQUESTED.clear()

    def step_fn(*, model, plan, optimizer, learning_rates, step, **_):
        loss = model(torch.ones(1, 3)).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return train_cli.StepOutcome(
            step=step,
            seq_name=plan.seq_name,
            loss=float(loss.item()),
            metric_error_m=0.0,
            sample_count=1,
            alignment_scale=1.0,
            alignment_residual_m=0.0,
            learning_rates=list(learning_rates),
            gradient_norms={},
            # Seated two anchors, neither of which found a pair.
            anchor_velocity_counts=[0, 0] if step % 2 else [7, 3],
        )

    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=4, velocity_weight=0.25),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=step_fn,
        output_dir=tmp_path,
    )

    assert result["velocity_term_totals"] == {
        "steps_supervised": 2,
        "steps_without_a_pair": 2,
    }


def test_a_position_only_run_leaves_the_velocity_totals_at_zero(tmp_path):
    """Zero-and-zero, disambiguated by settings.velocity_weight above.

    The same convention confidence_dropped_totals keeps: a run that never looked
    reads differently from one that looked and found nothing, and the flag is
    what tells them apart.
    """

    train_cli._STOP_REQUESTED.clear()
    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=4),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=_recording_step([]),
        output_dir=tmp_path,
    )

    assert result["velocity_term_totals"] == {
        "steps_supervised": 0,
        "steps_without_a_pair": 0,
    }


def test_the_eval_reports_the_velocity_residual_at_weight_zero(
    tmp_path, monkeypatch
):
    """Measured without being trained -- and measured again under reversal.

    The shuffled arm reverses every non-primary camera's time CONDITIONING and
    leaves `slot_time_indices` alone, so both figures are scored over the
    identical pair set and are directly comparable. That pair is the run's only
    read on whether the model's velocities depend on time order rather than being
    merely smooth; nothing else in the eval can see the quantity at all.
    """

    scene = _step_scene(
        monkeypatch,
        query_anchors=((0, 0), (1, 0)),
        invisible=((0, 0, 2),),
    )
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=0,
        output_dir=tmp_path / "out",
        query_anchors=["0:0", "1:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
    )

    entry = metrics["per_scene"][0]
    assert entry["velocity_consistency"]["mean_m"] >= 0.0
    assert entry["velocity_consistency_shuffled"] is not None
    # Identical pair set: reversal moves the conditioning, not the indices.
    assert (
        entry["velocity_consistency_shuffled"]["pair_count"]
        == entry["velocity_consistency"]["pair_count"]
    )
    assert metrics["velocity_error_m"] == pytest.approx(
        entry["velocity_consistency"]["mean_m"]
    )
    assert metrics["velocity_error_shuffled_m"] == pytest.approx(
        entry["velocity_consistency_shuffled"]["mean_m"]
    )
    # Written, not just returned: an eval curve is read from these files.
    written = json.loads(
        (tmp_path / "out" / "eval" / "step-0" / "metrics.json").read_text()
    )
    assert written["velocity_error_m"] == metrics["velocity_error_m"]


def test_a_window_with_nothing_to_shuffle_reports_none_not_zero(
    tmp_path, monkeypatch
):
    """`None`, not 0, on the same convention position_loss_shuffled already keeps.

    A zero would read as "reversal costs nothing", which is a finding rather than
    the absence of one.
    """

    import arc.training.runtime as runtime_module

    scene = _step_scene(monkeypatch)
    # evaluate_held_out imports the helper inside the function, so the
    # runtime module is the only interception point.
    monkeypatch.setattr(runtime_module, "shuffled_index_views", lambda _s: None)
    height, width = scene.views[0]["img"].shape[-2:]
    model = _FakeArc(scene.num_observations, height, width)

    metrics = train_cli.evaluate_held_out(
        model=model,
        plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
        scene_provider=lambda _plan: scene,
        precision="32",
        huber_delta_m=0.05,
        step=0,
        output_dir=tmp_path / "out",
        query_anchors=["0:0"],
        confidence_alpha=_EVAL_ALPHA,
        query_anchor_source="predicted",
    )

    entry = metrics["per_scene"][0]
    assert entry["position_loss_shuffled"] is None
    assert entry["velocity_consistency_shuffled"] is None
    assert metrics["velocity_error_shuffled_m"] is None
    # The unshuffled figure is unaffected by any of that.
    assert metrics["velocity_error_m"] is not None


def test_the_schedule_advances_once_per_window(tmp_path):
    """A window at N=4 must sit on the LR a plain run holds for one step.

    Both runs derive the same optimizer horizon -- one warmup step of two total
    -- so every rate is warmup_cosine_scale under identical arguments and the
    equality is exact, not approximate.
    """

    train_cli._STOP_REQUESTED.clear()
    accumulated: list[_Recorded] = []
    _run(
        tmp_path / "a",
        _loop_args(tmp_path, num_steps=8, warmup_steps=4, grad_accum=4),
        accumulated,
    )
    reference: list[_Recorded] = []
    _run(tmp_path / "b", _loop_args(tmp_path, num_steps=2, warmup_steps=1), reference)

    assert [entry.lr for entry in accumulated[:4]] == [reference[0].lr] * 4
    assert [entry.lr for entry in accumulated[4:]] == [reference[1].lr] * 4


def test_a_resume_inside_an_accumulation_window_is_refused(tmp_path):
    """The pinned policy for a non-boundary checkpoint: refuse, never snap.

    Snapping down would re-run micro-steps whose window's optimizer step
    already applied; snapping up would skip planned manifest rows. Both are
    silent, so neither is allowed.
    """

    train_cli._STOP_REQUESTED.clear()
    args = _loop_args(tmp_path, num_steps=8, grad_accum=2)
    model = _toy_model()
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    checkpoint = train_cli._write_checkpoint(
        model, optimizer, scaler, [1e-3], step=3, output_dir=tmp_path / "ckpt", args=args
    )

    with pytest.raises(RuntimeError, match="not a window boundary"):
        train_cli.run_training(
            model=model,
            optimizer=optimizer,
            scaler=scaler,
            plans=_plans(4),
            args=_loop_args(
                tmp_path, num_steps=8, grad_accum=2, resume=str(checkpoint)
            ),
            scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
            step_fn=_recording_step([]),
            output_dir=tmp_path / "out",
        )


def test_a_resume_refused_before_its_first_step_prints_no_warning(
    tmp_path, monkeypatch, capsys
):
    """A warning line says this invocation's values are stored from this
    segment on, so none may precede a refusal: run_training prints them just
    before the first step, after every check that could still refuse. From a
    checkpoint that predates the stored knee, resumed at a changed learning
    rate so the base-rate warning is due too, a resume refused inside the
    resume block (a step inside an accumulation window), one refused after it
    (a held-out set no scene of which can be supervised) and one refused at
    the visual scenes (a named scene no anchor supervises), and one refused
    at the history file (a line edited before its last) leave stderr without
    a warning; on a window boundary the same kind of checkpoint resumes and
    prints both lines."""

    train_cli._STOP_REQUESTED.clear()

    def checkpoint(step, **flags):
        model = _toy_model()
        path = train_cli._write_checkpoint(
            model,
            torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}]),
            torch.amp.GradScaler("cuda", enabled=False),
            [1e-3],
            step=step,
            output_dir=tmp_path / f"saved-{step}-{sorted(flags)}",
            args=_loop_args(tmp_path, **flags),
        )
        payload = read_trainer_state(path)
        del payload["settings"]["huber_delta_m"]
        save_atomically(payload, path)
        return str(path)

    def resume(path, *, held_out=None, **flags):
        model = _toy_model()
        return train_cli.run_training(
            model=model,
            optimizer=torch.optim.AdamW([{"params": list(model.parameters()), "lr": 2e-3}]),
            scaler=torch.amp.GradScaler("cuda", enabled=False),
            plans=_plans(4),
            args=_loop_args(tmp_path, resume=path, **flags),
            scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
            step_fn=_recording_step([]),
            output_dir=tmp_path / "out",
            held_out=held_out,
        )

    inside = {"num_steps": 8, "grad_accum": 2}
    with pytest.raises(RuntimeError, match="not a window boundary"):
        resume(checkpoint(3, **inside), **inside)
    assert "WARNING" not in capsys.readouterr().err

    unsupervisable = {"num_steps": 4, "query_anchors": ["0:2"]}
    bad = _step_scene(monkeypatch, query_anchors=((0, 2),))
    with pytest.raises(RuntimeError, match="held-out scenes can be supervised"):
        resume(
            checkpoint(2, **unsupervisable),
            held_out=train_cli.HeldOut(
                plans=[plan_record(_record(seq_name="0000"), budget=48, stride=2)],
                scene_provider=lambda _plan: bad,
                benchmark=None,
            ),
            **unsupervisable,
        )
    assert "WARNING" not in capsys.readouterr().err

    good = _cpu_eval_scene(monkeypatch)
    visual = {"num_steps": 4, "eval_every": 2, "eval_visual_scenes": ["bad"]}
    with pytest.raises(ValueError, match="which no anchor can"):
        resume(
            checkpoint(2, **visual),
            held_out=train_cli.HeldOut(
                plans=[
                    plan_record(_record(seq_name=name), budget=48, stride=2)
                    for name in ("good", "bad")
                ],
                scene_provider=lambda plan: bad if plan.seq_name == "bad" else good,
                benchmark=None,
            ),
            **visual,
        )
    assert "WARNING" not in capsys.readouterr().err

    history = tmp_path / "out" / "history.jsonl"
    history.parent.mkdir(parents=True, exist_ok=True)
    history.write_text('{"step": 0}\nnot a record\n{"step": 1}\n')
    with pytest.raises(ValueError, match="history.jsonl:2: not a step record"):
        resume(checkpoint(2, num_steps=4), num_steps=4)
    assert "WARNING" not in capsys.readouterr().err
    history.unlink()

    resume(checkpoint(2, num_steps=4), num_steps=4)
    printed = capsys.readouterr().err
    assert "predates storing these settings" in printed
    assert "WARNING --resume carries base rates [0.001]" in printed


def test_a_resume_on_a_window_boundary_continues(tmp_path):
    """The refusal's positive arm: a boundary checkpoint resumes normally."""

    train_cli._STOP_REQUESTED.clear()
    args = _loop_args(tmp_path, num_steps=4, grad_accum=2)
    model = _toy_model()
    optimizer = torch.optim.AdamW([{"params": list(model.parameters()), "lr": 1e-3}])
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    checkpoint = train_cli._write_checkpoint(
        model, optimizer, scaler, [1e-3], step=2, output_dir=tmp_path / "ckpt", args=args
    )

    recorded: list[_Recorded] = []
    train_cli.run_training(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        plans=_plans(4),
        args=_loop_args(
            tmp_path, num_steps=4, grad_accum=2, resume=str(checkpoint)
        ),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=_recording_step(recorded),
        output_dir=tmp_path / "out",
    )

    assert [entry.step for entry in recorded] == [2, 3]


def test_an_interrupt_mid_window_waits_for_the_boundary(tmp_path):
    """A stop flag raised mid-window checkpoints at the next window top.

    The flag lands during step 4 of an N=2 run -- inside window [4,5] -- so the
    loop must run step 5 to close the window before breaking at step 6, and the
    written state must sit on that boundary; a checkpoint between micro-steps
    would silently drop half a window on resume.
    """

    train_cli._STOP_REQUESTED.clear()
    recorded: list[_Recorded] = []
    base_step = _recording_step(recorded)

    def interrupted_step(**kwargs):
        outcome = base_step(**kwargs)
        if kwargs["step"] == 4:
            train_cli._request_stop(signal.SIGUSR1, None)
        return outcome

    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=8, grad_accum=2),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=interrupted_step,
        output_dir=tmp_path,
    )
    train_cli._STOP_REQUESTED.clear()

    assert [entry.step for entry in recorded] == list(range(6))
    assert result["interrupted_by"] == "SIGUSR1"
    payload = read_trainer_state(tmp_path / "train_state.pt")
    assert payload["step"] == 6


def test_a_mid_window_save_boundary_defers_to_the_window_end(tmp_path, monkeypatch):
    """--save_every stays in micro-steps; the write waits for the boundary.

    At save_every=3 and N=2 the marks land at 3 and 6: the first defers to
    step 4, the second is already on a boundary, and the tail write covers the
    run's end -- so a mid-window step number never reaches a checkpoint.
    """

    train_cli._STOP_REQUESTED.clear()
    written: list[int] = []
    real = train_cli._write_checkpoint
    monkeypatch.setattr(
        train_cli,
        "_write_checkpoint",
        lambda *a, **k: (written.append(k["step"]), real(*a, **k))[1],
    )

    model = _toy_model()
    train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=8, save_every=3, grad_accum=2),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=_recording_step([]),
        output_dir=tmp_path,
    )

    assert written == [4, 6, 8], (
        f"expected the step-3 mark deferred to 4, the step-6 mark in place and "
        f"the tail write at 8, got {written}"
    )


def test_a_window_whose_last_micro_step_skipped_is_still_closed(tmp_path):
    """The loop closes a window train_step could not: gradient must not leak.

    Window [2,3] at N=2 loses step 3's scene after step 2 accumulated, so
    run_training itself must fire the boundary work -- once -- or those
    gradients ride into the next window's average.
    """

    train_cli._STOP_REQUESTED.clear()
    closed: list[int] = []

    def recording_finish(**kwargs):
        closed.append(1)
        return {}

    plans = _plans(4)

    def provider(plan):
        if plan.step == 3:
            raise SceneProviderError(
                f"scene {plan.seq_name!r} is not in the pool at '/root' (0 scenes)"
            )
        return SimpleNamespace(name=plan.seq_name)

    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=plans,
        args=_loop_args(tmp_path, num_steps=4, grad_accum=2),
        scene_provider=provider,
        step_fn=_recording_step([]),
        finish_window_fn=recording_finish,
        output_dir=tmp_path,
    )

    assert closed == [1], "the half-accumulated window must be closed exactly once"
    assert result["completed_steps"] == 4


def test_a_wholly_skipped_window_takes_no_optimizer_step(tmp_path):
    """No executed micro-step, no gradient, no boundary work -- like a skipped
    step today, just window-sized."""

    train_cli._STOP_REQUESTED.clear()
    closed: list[int] = []
    plans = _plans(4)

    def provider(plan):
        if plan.step in (2, 3):
            raise SceneProviderError(
                f"scene {plan.seq_name!r} is not in the pool at '/root' (0 scenes)"
            )
        return SimpleNamespace(name=plan.seq_name)

    model = _toy_model()
    train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=plans,
        args=_loop_args(tmp_path, num_steps=4, grad_accum=2),
        scene_provider=provider,
        step_fn=_recording_step([]),
        output_dir=tmp_path,
        finish_window_fn=lambda **kwargs: closed.append(1),
    )

    assert closed == [], "an all-skipped window has no gradient to step on"


def test_an_unsupervisable_closing_micro_step_still_closes_its_window(tmp_path):
    """Like a lost scene: window [2,3] at N=2 accumulates at step 2 and finds
    step 3 unsupervisable, so run_training must fire the boundary work once.

    The raise lands before any forward, so the window's gradient is exactly
    step 2's -- and it must be stepped on, not carried into the next window.
    """

    train_cli._STOP_REQUESTED.clear()
    closed: list[int] = []

    def recording_finish(**kwargs):
        closed.append(1)
        return {}

    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=4, grad_accum=2),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=_unsupervisable_at({3}, []),
        finish_window_fn=recording_finish,
        output_dir=tmp_path,
    )

    assert closed == [1], "the half-accumulated window must be closed exactly once"
    assert result["completed_steps"] == 4
    assert [entry["step"] for entry in result["unsupervisable_steps"]] == [3]


def test_a_window_of_unsupervisable_micro_steps_takes_no_optimizer_step(tmp_path):
    """No executed micro-step, no gradient, no boundary work -- exactly the
    wholly-skipped window above, with the skips coming from the step instead
    of the loader."""

    train_cli._STOP_REQUESTED.clear()
    closed: list[int] = []
    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=4, grad_accum=2),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=_unsupervisable_at({2, 3}, []),
        output_dir=tmp_path,
        finish_window_fn=lambda **kwargs: closed.append(1),
    )

    assert closed == [], "an all-skipped window has no gradient to step on"
    assert [entry["step"] for entry in result["unsupervisable_steps"]] == [2, 3]


def test_a_checkpoint_predating_grad_accum_resumes_at_one(tmp_path):
    """Absence resolves to the only reachable value, then compares like any
    stored one: a pre-flag checkpoint resumes silently at 1 and is refused at
    anything else."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del stored["grad_accum"]

    # Same stream on both sides: continues without a word.
    assert train_cli.check_resume_settings(stored, _loop_args(tmp_path)) == []

    with pytest.raises(RuntimeError, match="predates"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, grad_accum=4))


def test_a_resume_that_changes_grad_accum_is_refused(tmp_path):
    """N is refused-tier: a changed window width continues the step counter
    over a different optimisation."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path, grad_accum=2))
    with pytest.raises(RuntimeError, match="carries grad_accum=2"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, grad_accum=4))


def test_a_checkpoint_predating_the_merge_flag_resumes_on_the_per_slot_path(tmp_path):
    """Absence resolves to the only reachable value: before the flag existed
    no other head geometry was writable, so a pre-flag checkpoint resumes
    silently on the per-slot path and is refused with the merge on."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del stored["merge_synchronized_slots"]

    # Same stream on both sides: continues without a word.
    assert train_cli.check_resume_settings(stored, _loop_args(tmp_path)) == []

    with pytest.raises(RuntimeError, match="predates"):
        train_cli.check_resume_settings(
            stored, _loop_args(tmp_path, merge_synchronized_slots=True)
        )


def test_a_resume_that_changes_the_merge_flag_is_refused(tmp_path):
    """Refused-tier: per-slot and merged are different function classes, not
    different weights on one -- a segment that flips the flag continues the
    step counter over a different head entirely."""

    stored = train_cli._checkpoint_settings(
        _loop_args(tmp_path, merge_synchronized_slots=True)
    )
    with pytest.raises(RuntimeError, match="carries merge_synchronized_slots=True"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path))


@pytest.mark.parametrize("flag", ("depth_input", "camera_input"))
def test_a_checkpoint_predating_a_geometry_input_flag_resumes_with_it_off(
    tmp_path, flag
):
    """Absence resolves to the only reachable value: before the flags existed
    the injection parameters did not, so a pre-flag checkpoint resumes
    silently with the inputs off and is refused with one on."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del stored[flag]

    assert train_cli.check_resume_settings(stored, _loop_args(tmp_path)) == []

    with pytest.raises(RuntimeError, match="predates"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, **{flag: True}))


@pytest.mark.parametrize("flag", ("depth_input", "camera_input"))
def test_a_resume_that_changes_a_geometry_input_flag_is_refused(tmp_path, flag):
    """Refused-tier, like merge_synchronized_slots: the flags decide which
    parameters exist to train and what every step trains on, so a segment
    that flips one continues the step counter over a different stream."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path, **{flag: True}))
    with pytest.raises(RuntimeError, match=f"carries {flag}=True"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path))


@pytest.mark.parametrize("flag, changed", (("refine_iters", 3), ("refine_gamma", 0.5)))
def test_a_checkpoint_predating_the_refinement_flags_resumes_at_their_defaults(
    tmp_path, flag, changed
):
    """Absence resolves to the parser's pair, for a sharper reason than
    symmetry: a pre-flag checkpoint was necessarily K=1, and at K=1 gamma is
    inert (gamma ** (K - 1 - i) is gamma ** 0), so 1 and 0.8 are the values
    the stored run actually trained under. Resolved, not tolerated: resuming
    a K=1 arm with the lever pulled is refused like any changed value, which
    is the whole point -- the lever needs a fresh run."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del stored[flag]

    assert train_cli.check_resume_settings(stored, _loop_args(tmp_path)) == []

    with pytest.raises(RuntimeError, match="predates"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, **{flag: changed}))


@pytest.mark.parametrize(
    "flag, before, after", (("refine_iters", 3, 1), ("refine_gamma", 0.8, 0.5))
)
def test_a_resume_that_changes_a_refinement_flag_is_refused(tmp_path, flag, before, after):
    """Refused-tier by the tier's own rule for loss weights, not by analogy:
    gamma reweights the per-iteration losses, so it IS a loss weight by that
    rule's definition, and K decides how many of them there are; the reported
    `loss` is the final iteration's position Huber under either, so nothing
    in the history would show the switch. A warned-tier entry -- the reading
    that gamma "only reshapes a schedule" -- would let a K=1 arm resume with
    the lever pulled and be read as one curve."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path, **{flag: before}))
    with pytest.raises(RuntimeError, match=f"carries {flag}={before!r}"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, **{flag: after}))
    train_cli.check_resume_settings(stored, _loop_args(tmp_path, **{flag: before}))


def test_a_checkpoint_predating_val_seq_len_resumes_at_the_default(tmp_path):
    """Absence resolves: a run written before the flag could only have had a
    held-out window that already fit the 24-frame clip -- the preflight loads
    every held-out scene before step 0, and any wider window died there before
    a train_state.pt existed -- and the clamp at 24 reproduces that window
    exactly. So a pre-flag checkpoint resumes silently at 24 and is refused at
    anything else."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path))
    del stored["val_seq_len"]

    assert train_cli.check_resume_settings(stored, _loop_args(tmp_path)) == []

    with pytest.raises(RuntimeError, match="predates"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, val_seq_len=30))


def test_a_resume_that_changes_val_seq_len_is_refused(tmp_path):
    """Refused-tier: the clip length is half of the held-out window's shape, so
    a segment under a different value extends one curve over a different
    measurement while the step counter continues."""

    stored = train_cli._checkpoint_settings(_loop_args(tmp_path, val_seq_len=24))
    assert stored["val_seq_len"] == 24
    with pytest.raises(RuntimeError, match="carries val_seq_len=24"):
        train_cli.check_resume_settings(stored, _loop_args(tmp_path, val_seq_len=30))


def test_the_accumulation_settings_record_both_units(tmp_path):
    """run_summary must carry micro AND optimizer counts, or a curve gets read
    against the wrong horizon."""

    tally = SimpleNamespace(
        planned=[],
        skipped=[],
        skip_counts={},
        considered=0,
        threshold_skip_fraction=0.0,
    )
    args = _validator_args(
        tmp_path,
        manifest="m.jsonl",
        num_steps=20000,
        warmup_steps=500,
        grad_accum=8,
    )

    settings = train_cli._plan_summary(tally, args)["settings"]

    assert settings["grad_accum"] == 8
    assert settings["num_optimizer_steps"] == 2500
    # ceil: the 500-row warmup is 63 optimizer steps at N=8, not 62 -- the
    # short-warmup consequence the flag's help text warns about.
    assert settings["warmup_optimizer_steps"] == 63


def test_a_warmup_swallowing_the_derived_schedule_is_refused_at_submit_time(
    tmp_path,
):
    """The warmup>=steps refusal compares DERIVED optimizer counts.

    Raw counts that pass at N=1 can still derive to a schedule that never
    leaves warmup once both are ceiled -- that must be refused by
    _validate_args, before a model load or a GPU allocation, not by
    warmup_cosine_scale at the first loop iteration.
    """

    # 6 of 10 micro-steps passes raw; at N=5 both ceil to 2 and there is no
    # schedule left.
    train_cli._validate_args(
        _validator_args(tmp_path, num_steps=10, warmup_steps=6)
    )
    with pytest.raises(ValueError, match="never leaves warmup"):
        train_cli._validate_args(
            _validator_args(tmp_path, num_steps=10, warmup_steps=6, grad_accum=5)
        )
    with pytest.raises(ValueError, match="grad_accum"):
        train_cli._validate_args(_validator_args(tmp_path, grad_accum=0))


def test_the_partial_final_window_still_closes(tmp_path):
    """num_steps % N != 0: the last short window steps on the run's last row.

    At num_steps=3 and N=2 the flags must read (start, -), (-, end),
    (start, end): the full window closes on its second micro-step and the
    one-draw tail window opens AND closes on the run's last -- not stepping it
    would let completed_steps reach the target while the tail rows never
    trained. The tail checkpoint then records step 3 itself; the ceil is
    reserved for interrupts, whose breaks only land on window tops.
    """

    train_cli._STOP_REQUESTED.clear()
    flags: list[tuple[bool, bool]] = []
    base_step = _recording_step([])

    def flag_recording_step(**kwargs):
        flags.append((kwargs["window_start"], kwargs["window_end"]))
        return base_step(**kwargs)

    model = _toy_model()
    result = train_cli.run_training(
        model=model,
        optimizer=torch.optim.AdamW(
            [{"params": list(model.parameters()), "lr": 1e-3}]
        ),
        scaler=torch.amp.GradScaler("cuda", enabled=False),
        plans=_plans(4),
        args=_loop_args(tmp_path, num_steps=3, grad_accum=2),
        scene_provider=lambda plan: SimpleNamespace(name=plan.seq_name),
        step_fn=flag_recording_step,
        output_dir=tmp_path,
    )

    assert flags == [(True, False), (False, True), (True, True)]
    assert result["completed_steps"] == 3
    payload = read_trainer_state(tmp_path / "train_state.pt")
    assert payload["step"] == 3
