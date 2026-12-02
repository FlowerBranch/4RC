"""Pins for the replay's last mile: the provider and the prediction schema.

Two hazards live here, and neither raises on its own.

The **covered-timestep** convention in ``query_points[:, 0]`` is a plain
integer either way, so writing original frame numbers produces a well-formed
file that scores every query against the wrong row. And the **axis change**
from this repo's camera-major observations to the scorers' fused timesteps is
the kind of transpose that yields plausible numbers when wrong.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import train_temporal_tracking as train_cli
from arc.training.predictions import (
    OCCLUSION_DISTANCE_M,
    PREDICTION_KEYS,
    UNTHRESHOLDED_PREDICTION_KEYS,
    build_prediction_arrays,
    write_scene_predictions,
)
from arc.training.scene_provider import (
    SceneProviderError,
    rotation_from_degrees,
)
from scene_fixtures import fixture_datapoint, fixture_scene


@pytest.fixture
def dumped_scene():
    """A real two-camera window, in memory. There is no conftest, so it is local."""

    return fixture_scene(
        time_count=4, view_count=2, cameras=(0, 1), times=(0, 1, 2, 3), size=56
    )


# ------------------------------------------------------------ vendored copy ---


def test_the_vendored_scene_archive_is_byte_identical_to_its_recorded_hash():
    """The layout rule it owns is subtle enough that a local patch would hurt.

    Its docstring spells out that view indices are *positions in a numerically
    sorted list*, never the N in ``view_N`` -- and that both plausible shortcuts
    are silently wrong on real scenes. Two copies drifting apart would mis-index
    cameras with nothing downstream able to notice, so the copy is pinned.
    """

    source = Path(train_cli.__file__).parent / "arc" / "training" / "scene_archive.py"
    text = source.read_text()
    header, _, body = text.partition('"""Read one MV-Kubric scene')
    body = '"""Read one MV-Kubric scene' + body

    recorded = re.findall(r"^#\s*sha256\s*:\s*([0-9a-f]{64})\s*$", header, re.MULTILINE)
    assert recorded, "the vendoring header must record the upstream hash"
    assert hashlib.sha256(body.encode()).hexdigest() == recorded[0]


# --------------------------------------------------------------- track route ---


def _provider(**kwargs):
    from arc.training.scene_provider import MVTrackerSceneProvider

    kwargs.setdefault("min_shared_queries", 2)
    return MVTrackerSceneProvider(**kwargs)


class _Plan:
    """A plan's ``seq_name``, and ``track_indices`` to show it is never read."""

    def __init__(self, track_indices=()):
        self.seq_name = "0000"
        self.track_indices = tuple(track_indices)


def test_the_pool_guard_measures_the_pool_not_the_recorded_draw():
    """V6(c): a recorded draw is not reproducible, so it is never read.

    The record here names ids the pool does not carry *and* omits ids it does,
    sharing one id with a four-entry pool: a guard on the intersection would
    refuse it at ``min_shared_queries=2``, and the guard measures the pool
    alone. That a step then supervises every eligible column, in pool order,
    is pinned through ``__call__`` by test_extra_pool.py's
    ``test_a_kubric_world_written_as_a_clip_is_the_scene_mvtracker_provider_builds``.
    """

    _provider(min_shared_queries=2).check_track_pool(_Plan([42, 99, 7]), [7, 3, 9, 1])


def test_the_pool_guard_reports_the_pool_size_not_a_missing_intersection():
    """``--min_shared_queries`` changed meaning with the route, so its message did.

    It now says "this scene is too small to be worth a step". Reading the old
    message on the new route would send someone looking for a manifest mismatch
    that is neither present nor, any longer, checked.
    """

    with pytest.raises(SceneProviderError) as error:
        _provider(min_shared_queries=64).check_track_pool(_Plan(), [7, 3])

    message = str(error.value)
    assert "only 2 eligible tracks" in message
    assert "not a" in message and "recorded draw" in message


def test_every_load_applies_the_pool_guard():
    """``__call__`` refuses a loaded pool below ``--min_shared_queries`` before
    it builds a scene: the guard runs on every load, not only when called
    directly."""

    from test_extra_pool import _plan

    class _Pool:
        seq_names = ["0000"]

        def __getitem__(self, index):
            sample = fixture_datapoint(time_count=6, view_count=3)
            sample.sample_track_indices = [0, 1, 2]
            return sample, True

    provider = _provider(min_shared_queries=4)
    provider._datasets["/kubric"] = _Pool()

    with pytest.raises(SceneProviderError, match="only 3 eligible tracks"):
        provider(_plan("/kubric"))


# ------------------------------------------------------------ scene transform ---


def test_the_recorded_rotation_is_applied_x_then_y():
    """Order is not symmetric, and every label moves with it.

    Composing y-then-x gives a different world; the sample would still be
    internally consistent and simply be somewhere else, which no shape check
    catches.
    """

    rotation = rotation_from_degrees(30.0, 45.0)

    x, y = np.radians(30.0), np.radians(45.0)
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])

    np.testing.assert_allclose(rotation.numpy(), ry @ rx, atol=1e-6)
    # And it is a proper rotation, which transform_scene asserts on entry.
    np.testing.assert_allclose(
        (rotation @ rotation.T).numpy(), np.eye(3), atol=1e-6
    )
    assert float(torch.linalg.det(rotation)) == pytest.approx(1.0, abs=1e-5)


def test_an_absent_transform_is_a_no_op_rather_than_an_identity_guess():
    """`scene_transform` is null when the augmentation was off; that is legal."""

    from arc.training.scene_provider import apply_recorded_scene_transform

    sentinel = object()
    assert apply_recorded_scene_transform(sentinel, None) is sentinel
    assert apply_recorded_scene_transform(sentinel, {}) is sentinel


class _Sample:
    """The four fields the transform moves, plus the fifth that it must.

    ``track_upscaling_factor`` is 1.0 because that is what the loader actually
    hands us: `scale` is bound to 1.0 at `kubric_multiview_dataset.py:1055` and
    only the augmentation branch or the mutually-exclusive VGGT branch changes
    it, and the provider enables neither.
    """

    def __init__(self):
        self.videodepth = "depth-in"
        self.extrs = "extrs-in"
        self.query_points_3d = "query-in"
        self.trajectory_3d = "traj-in"
        self.track_upscaling_factor = 1.0


@pytest.fixture
def stub_transform_scene(monkeypatch):
    """Stand in for MVTracker's ``transform_scene``, which is not importable here.

    The arithmetic inside it is deliberately MVTracker's -- re-deriving it in this
    repo is the silent divergence the provider exists to avoid. What *is* ours is
    the wiring, and that is what this pins.
    """

    import sys
    import types

    calls = []

    def transform_scene(*args, **kwargs):
        assert not args, "the provider must pass by keyword; a positional slip is silent"
        calls.append(kwargs)
        # Four distinguishable returns, so a write-back in the wrong order fails.
        return ("depth-out", "extrs-out", "query-out", "traj-out", "ignored-tail")

    utils = types.ModuleType("mvtracker.datasets.utils")
    utils.transform_scene = transform_scene
    datasets = types.ModuleType("mvtracker.datasets")
    datasets.utils = utils
    root = types.ModuleType("mvtracker")
    root.datasets = datasets
    monkeypatch.setitem(sys.modules, "mvtracker", root)
    monkeypatch.setitem(sys.modules, "mvtracker.datasets", datasets)
    monkeypatch.setitem(sys.modules, "mvtracker.datasets.utils", utils)
    return calls


# V6(d), job 19740383, the "both on" path -- i.e. what the curve run actually
# produces. Kept as literals because a rounded stand-in would not exercise the
# float path the manifest carries.
REAL_TRANSFORM = {
    "scale": 0.8746830544934553,
    "rot_x_deg": 12.000626399623517,
    "rot_y_deg": 14.784707373444487,
}


def test_a_real_recorded_transform_reaches_transform_scene_intact(stub_transform_scene):
    """The wiring, pinned against a transform the cluster actually produced.

    Until V6(d) ran, every probe saw ``scene_transform=None``, so this path had
    never been exercised with real values. Skipping or mis-wiring it is the one
    failure that leaves the sample internally consistent and simply elsewhere --
    no shape check, no loss curve and no gate can see it.
    """

    from arc.training.scene_provider import apply_recorded_scene_transform

    sample = _Sample()
    returned = apply_recorded_scene_transform(sample, REAL_TRANSFORM)

    assert returned is sample
    assert len(stub_transform_scene) == 1
    call = stub_transform_scene[0]

    # Scale passes through exactly. Measured below 1 here and above 1 on the
    # other path (1.4946), so this is not a magnify-only augmentation and
    # anything that clamped it would be wrong in one direction only.
    assert call["transformation_scale"] == REAL_TRANSFORM["scale"]
    assert isinstance(call["transformation_scale"], float)

    expected = rotation_from_degrees(
        REAL_TRANSFORM["rot_x_deg"], REAL_TRANSFORM["rot_y_deg"]
    )
    np.testing.assert_allclose(
        call["transformation_rotation"].numpy(), expected.numpy(), atol=0
    )

    # The sample's fields go in under the names transform_scene expects...
    assert call["depth"] == "depth-in"
    assert call["extrs"] == "extrs-in"
    assert call["query_points"] == "query-in"
    assert call["traj3d_world"] == "traj-in"

    # ...and the returns come back to the right attributes. A rotation of this
    # write-back is the mis-wiring that survives every other check.
    assert sample.videodepth == "depth-out"
    assert sample.extrs == "extrs-out"
    assert sample.query_points_3d == "query-out"
    assert sample.trajectory_3d == "traj-out"

    # The fifth field, which transform_scene does not touch and the provider must.
    # Every consumer reads X_metres = X_stored * factor, and the transform just
    # multiplied every world quantity by `scale`, so the factor absorbs it.
    assert sample.track_upscaling_factor == pytest.approx(1.0 / REAL_TRANSFORM["scale"])


def test_a_shrinking_transform_scales_the_metric_factor_the_same_way(stub_transform_scene):
    """Both directions, because the measured draws straddle 1.0.

    V6(d) saw scale 1.4946 and 0.8747 -- upstream draws U(0.8, 1.5) -- so a fix
    that only handled magnification would be wrong on roughly half of all scenes
    and right on the other half, which is the hardest kind of wrong to notice.
    A *divide* holds in both directions; assigning `1/scale` only coincides
    because the loader's value is 1.0.
    """

    from arc.training.scene_provider import apply_recorded_scene_transform

    for scale in (1.4945987811164994, 0.8746830544934553, 1.0):
        sample = _Sample()
        sample.track_upscaling_factor = 2.0
        apply_recorded_scene_transform(sample, {"scale": scale})
        assert sample.track_upscaling_factor == pytest.approx(2.0 / scale)


def test_a_record_without_a_transform_leaves_the_metric_factor_alone():
    """The no-op case is a real one: `scene_transform` is null whenever the
    augmentation was off, and a run that quietly rescaled those scenes would
    disagree with the dumped path for no reason."""

    from arc.training.scene_provider import apply_recorded_scene_transform

    sample = _Sample()
    sample.track_upscaling_factor = 3.5
    apply_recorded_scene_transform(sample, None)
    assert sample.track_upscaling_factor == 3.5


def test_the_transform_is_read_by_key_not_by_position(stub_transform_scene):
    """``rot_x``/``rot_y`` are not interchangeable, and the measured pair differ.

    12.0 and 14.8 degrees are close enough that a swap leaves a plausible-looking
    world. Feeding a transform that omits a key must also default rather than
    raise, since the schema's rotations are independently optional.
    """

    from arc.training.scene_provider import apply_recorded_scene_transform

    apply_recorded_scene_transform(_Sample(), {"scale": 2.0, "rot_y_deg": 90.0})

    call = stub_transform_scene[0]
    assert call["transformation_scale"] == 2.0
    np.testing.assert_allclose(
        call["transformation_rotation"].numpy(),
        rotation_from_degrees(0.0, 90.0).numpy(),
        atol=0,
    )


# --------------------------------------------------------- prediction schema ---


# The alpha every bundle below is built at. A literal, never `reference_tau`'s own
# output: a fixture that called the function under test could not catch that
# function changing. tau is therefore 2.0 / 0.10 == 20.0.
_ALPHA = 2.0
_TAU = 20.0


def _bundle(time_count=3, track_count=4, confidence_alpha=_ALPHA):
    generator = torch.Generator().manual_seed(5)
    return dict(
        predicted_positions=torch.randn(time_count, track_count, 3, generator=generator),
        ground_truth_positions=torch.randn(time_count, track_count, 3, generator=generator),
        # Straddles tau, so `occ` is neither all-True nor all-False. The old fixture
        # passed `occluded=zeros` beside `visible_any_camera=ones`, which IS the
        # degeneracy these tests exist to catch -- consistent by luck, never asserted.
        confidence=torch.linspace(
            1.0, 40.0, time_count * track_count
        ).reshape(time_count, track_count),
        confidence_alpha=confidence_alpha,
        query_points=torch.cat(
            [
                torch.zeros(track_count, 1),
                torch.randn(track_count, 3, generator=generator),
            ],
            dim=1,
        ),
        visible_any_camera=torch.ones(time_count, track_count, dtype=torch.bool),
    )


def test_the_written_npz_carries_exactly_what_the_cluster_scorer_reads(tmp_path):
    """Asserted against a transcription of `score_official.py`, not our own list.

    Checking the writer's key list against the writer's key list is a test that
    cannot fail for the reason that matters. These are the reads as that file
    performs them, copied by hand:

        d = np.load(p)
        gt, pred = d["gt"].astype(np.float64), d["pred"].astype(np.float64)
        va = np.asarray(d["gt_vis_any"]).astype(bool)
        v0 = va[0]
        gt_f, pred_f, vis_f = gt[:, v0], pred[:, v0], va[:, v0]
    """

    arrays = build_prediction_arrays(**_bundle())
    path = write_scene_predictions(tmp_path / "pred" / "0001.npz", arrays)

    loaded = np.load(path)
    gt, pred = loaded["gt"].astype(np.float64), loaded["pred"].astype(np.float64)
    visible_any = np.asarray(loaded["gt_vis_any"]).astype(bool)
    visible_at_zero = visible_any[0]
    gt_f, pred_f, vis_f = gt[:, visible_at_zero], pred[:, visible_at_zero], visible_any[:, visible_at_zero]

    assert gt_f.shape == pred_f.shape
    assert vis_f.shape == gt_f.shape[:2]
    # score.py and score_joint.py write occ (inverting their own for evaluate_3dpt)
    # and query_points; score_curve.py reads query_points and conf, never occ.
    assert set(loaded.files) == set(PREDICTION_KEYS)
    assert loaded["occ"].dtype == bool
    assert (~loaded["occ"]).shape == visible_any.shape
    assert loaded["query_points"].shape == (gt.shape[1], 4)
    # conf, tau, confidence_alpha and tau_distance_m are ours, outside the five-key
    # schema: score_official.py reads none of them, and score_curve.py reads conf
    # and tau. np.load ignores a key its reader does not index, which is what keeps
    # the five reads transcribed above working unchanged against the wider bundle.
    assert loaded["conf"].dtype == np.float32
    assert loaded["conf"].shape == visible_any.shape
    for scalar in ("tau", "confidence_alpha", "tau_distance_m"):
        assert loaded[scalar].shape == (), scalar
        assert loaded[scalar].dtype == np.float32, scalar


def test_query_times_outside_the_covered_window_are_refused(tmp_path):
    """Original frame numbers here are the silent version of this bug.

    A window trained on times (0, 2, 4) must write 0, 1, 2. Writing 0, 2, 4
    produces a well-formed file whose every query indexes the wrong row of `gt`,
    and nothing downstream can tell.
    """

    bundle = _bundle(time_count=3, track_count=4)
    bundle["query_points"][:, 0] = torch.tensor([0.0, 2.0, 4.0, 0.0])

    with pytest.raises(ValueError, match="index the 3 covered timesteps"):
        build_prediction_arrays(**bundle)


def test_a_bundle_missing_a_key_is_refused_before_it_reaches_disk(tmp_path):
    """A file the scorer cannot read is worse than no file."""

    arrays = build_prediction_arrays(**_bundle())
    del arrays["tau"]

    with pytest.raises(ValueError, match="missing \\['tau'\\]"):
        write_scene_predictions(tmp_path / "0001.npz", arrays)


def test_a_bundle_carrying_an_extra_key_is_refused_before_it_reaches_disk(tmp_path):
    """The other half of the writer's gate, which nothing exercised.

    The check is a symmetric set difference, and the `unexpected` branch is what
    makes the on-disk key set exact rather than merely sufficient -- which is what
    lets `occ` be refused when there is no threshold behind it.
    """

    arrays = build_prediction_arrays(**_bundle())
    arrays["extra"] = np.zeros(3, dtype=np.float32)

    with pytest.raises(ValueError, match="unexpected \\['extra'\\]"):
        write_scene_predictions(tmp_path / "0001.npz", arrays)


def test_occlusion_is_derived_from_confidence_and_not_from_the_inverted_ground_truth():
    """The regression test this whole change carries.

    `occ` was `~visible_tn` while `gt_vis_any` was `visible_tn` -- one tensor
    written into both slots -- so every AJ, OA and delta_avg figure ever produced
    from these bundles was scored with ORACLE visibility, and the track head's
    confidence channel was read by no metric at all. A bundle whose `occ` is still
    recoverable from `gt_vis_any` is that measurement, re-shipped under a new name.
    """

    arrays = build_prediction_arrays(**_bundle())

    assert arrays["gt_vis_any"].all(), "the fixture must not make the two agree by luck"
    assert not np.array_equal(arrays["occ"], ~arrays["gt_vis_any"])
    # And it is the confidence split, not merely something different.
    np.testing.assert_array_equal(arrays["occ"], arrays["conf"] < _TAU)
    assert arrays["occ"].any() and not arrays["occ"].all()


def test_two_models_with_different_confidence_write_different_occlusion():
    """The defect was invisible because `occ` was a function of the scene alone.

    No model, however badly calibrated, could move it. Two confidence channels over
    identical positions and identical ground truth must now disagree.
    """

    first = _bundle()
    second = _bundle()
    second["confidence"] = torch.flip(second["confidence"], dims=(0,))

    left = build_prediction_arrays(**first)
    right = build_prediction_arrays(**second)

    np.testing.assert_array_equal(left["pred"], right["pred"])
    np.testing.assert_array_equal(left["gt_vis_any"], right["gt_vis_any"])
    assert not np.array_equal(left["occ"], right["occ"])


def test_the_reference_threshold_is_the_implied_error_at_the_recorded_distance(tmp_path):
    """tau is the channel's own calibration, not a quantile of it.

    `conf* = alpha/err` is the confidence term's optimum, so a point's implied error
    is `alpha/conf` -- a Huber value at the training knee, not a distance -- and
    calling it occluded where that exceeds `d` is `conf < alpha/d`.
    Asserted against a literal, and re-derived from the two scalars the file stores,
    because `d` is unrecoverable from a bundle that records only tau.
    """

    arrays = build_prediction_arrays(**_bundle(confidence_alpha=_ALPHA))
    assert float(arrays["tau"]) == _TAU
    assert arrays["tau_distance_m"] == np.float32(OCCLUSION_DISTANCE_M)

    loaded = np.load(write_scene_predictions(tmp_path / "0001.npz", arrays))
    assert loaded["tau"] == loaded["confidence_alpha"] / loaded["tau_distance_m"]


def test_a_confidence_shaped_like_the_observation_axis_is_refused():
    """`conf` arrives as (M,S), camera-major over cameras x times, and must be fused.

    An unfused (M,S) whose S happened to equal T, or a stray trailing axis, would
    broadcast or transpose the threshold onto the wrong points and still write a
    perfectly well-formed file.
    """

    for wrong in (torch.ones(4, 3), torch.ones(3, 4, 1), torch.ones(12)):
        bundle = _bundle(time_count=3, track_count=4)
        bundle["confidence"] = wrong
        with pytest.raises(ValueError, match="conf must have shape"):
            build_prediction_arrays(**bundle)


def test_a_boolean_confidence_is_refused_rather_than_cast_to_ones_and_zeros():
    """The original bug, reachable again through the new parameter.

    `_as_array` casts unconditionally, so a caller handing the visibility mask where
    confidence belongs would get 1.0/0.0 and an `occ` that is ground truth once more
    -- with nothing anywhere to say so.
    """

    for wrong in (
        torch.zeros(3, 4, dtype=torch.bool),
        torch.ones(3, 4, dtype=torch.long),
        np.ones((3, 4), dtype=bool),
    ):
        bundle = _bundle(time_count=3, track_count=4)
        bundle["confidence"] = wrong
        with pytest.raises(ValueError, match="conf must "):
            build_prediction_arrays(**bundle)


def test_the_stored_occlusion_is_exactly_recomputable_from_the_stored_confidence(tmp_path):
    """Nothing in THIS repository scores these files; evaluate_3dpt is elsewhere.

    So the only guarantee that a published figure can be re-derived is that `occ` is
    a total function of two arrays inside the same file. That fails silently if the
    reader's dtype promotion differs from the writer's: a float64 tau against a
    float32 conf disagrees within one ulp, and NEP 50 weak promotion gives a third
    answer again. The fixture straddles tau, sits exactly ON tau, and carries a NaN
    and an inf -- without the tie and the NaN this cannot fail for either reason it
    exists.
    """

    bundle = _bundle(time_count=2, track_count=3)
    bundle["confidence"] = torch.tensor(
        [[1.0, _TAU, 40.0], [19.999999, float("inf"), float("nan")]]
    )

    loaded = np.load(
        write_scene_predictions(
            tmp_path / "0001.npz", build_prediction_arrays(**bundle)
        )
    )
    conf, tau, occ = loaded["conf"], loaded["tau"], loaded["occ"]

    np.testing.assert_array_equal(occ, ~(conf >= tau))
    np.testing.assert_array_equal(
        occ, ~(conf.astype(np.float64) >= tau.astype(np.float64))
    )
    finite = np.isfinite(conf)
    np.testing.assert_array_equal(occ[finite], (conf < tau)[finite])
    # The tie is visible and the value one ulp below it is not: the two directions
    # of `>=` are both exercised, on real float32 neighbours.
    assert not occ[0, 1] and occ[1, 0]


def test_a_nan_confidence_reads_as_occluded_and_an_infinite_one_as_visible(tmp_path):
    """numpy sends `nan < tau` to False, so `occ = conf < tau` would call a NaN visible.

    A reader that follows the schema inverts `occ` into visibility, and the trainer's
    `predicted_occluded_fraction` is the mean of `occ`; no cluster scorer reads `occ`
    from a file (score_curve.py's own `conf >= tau` already calls a NaN not visible).
    The naive rule therefore turns a NaN confidence into "the model confidently
    called this point visible". A NaN is the absence of a call. `+inf` is not -- it
    is a real, enormous confidence, and stays visible.
    """

    bundle = _bundle(time_count=1, track_count=2)
    bundle["confidence"] = torch.tensor([[float("nan"), float("inf")]])

    arrays = build_prediction_arrays(**bundle)

    assert arrays["occ"][0, 0], "a NaN confidence must not be credited as visible"
    assert not arrays["occ"][0, 1], "an overflowed +inf is a real, enormous confidence"


def test_a_run_with_no_resolved_alpha_omits_occlusion_entirely(tmp_path):
    """At `--confidence_weight 0`, `--confidence_alpha auto` never resolves an alpha.

    Absence, not an all-occluded array: a reader that takes the five-key schema's
    `occ` as given would score an all-occluded bundle and report OA near the 10.6%
    base rate beside real numbers. `conf` still ships, so the file stays sweepable:
    the cluster's `score_curve.py` thresholds it at a `--tau` given on its command
    line, and skips the bundle for its NaN `tau` without one.
    """

    arrays = build_prediction_arrays(**_bundle(confidence_alpha=None))

    assert "occ" not in arrays
    assert np.isnan(arrays["tau"]) and np.isnan(arrays["confidence_alpha"])
    assert arrays["tau_distance_m"] == np.float32(OCCLUSION_DISTANCE_M), "d must survive"
    assert np.isfinite(arrays["conf"]).all() and arrays["conf"].std() > 0

    loaded = np.load(write_scene_predictions(tmp_path / "0001.npz", arrays))
    assert set(loaded.files) == set(UNTHRESHOLDED_PREDICTION_KEYS)


def test_an_unthresholded_bundle_lacks_exactly_occ_from_the_five_key_schema(
    tmp_path,
):
    """Asserted against the five-key schema written out by hand, not our key tuple.

    Checking our constant against our constant cannot fail for the reason omission
    exists. The five keys are what the cluster's `score.py` writes. No cluster scorer
    reads `occ` from a file, so this guards a hypothetical reader of that schema: one
    that checks for the five keys must find `occ`, and only `occ`, missing, and one
    that reads `occ` anyway must get a KeyError naming the key rather than a
    scorable array. (The cluster's `score_curve.py` does not read `occ`: without a
    `--tau` on its command line it skips this bundle because its `tau` is NaN, and
    with one it scores the bundle's `conf` at that `--tau`.)
    """

    path = write_scene_predictions(
        tmp_path / "0001.npz",
        build_prediction_arrays(**_bundle(confidence_alpha=None)),
    )

    z = np.load(path)
    assert {"pred", "gt", "occ", "query_points", "gt_vis_any"} - set(z.files) == {"occ"}
    with pytest.raises(KeyError):
        z["occ"]


def test_an_occlusion_array_beside_a_non_finite_threshold_never_reaches_disk(tmp_path):
    """The writer derives its expected keys from the bundle's own tau.

    So the all-occluded array cannot reach disk by any route, not merely by the one
    `build_prediction_arrays` declines to take.
    """

    arrays = build_prediction_arrays(**_bundle(confidence_alpha=None))
    arrays["occ"] = np.ones_like(arrays["conf"], dtype=bool)

    with pytest.raises(ValueError, match="unexpected \\['occ'\\]"):
        write_scene_predictions(tmp_path / "0001.npz", arrays)


def test_the_cluster_validator_takes_occ_as_its_bundle_writer_passes_it():
    """The cluster repo's ``triton/arrow/bundle.py`` loads predictions.py by
    path and checks every bundle it writes with ``occ=``, a keyword no in-repo
    caller passes: a ``(T,N)`` occlusion array passes, a transposed one is
    refused.
    """

    spec = importlib.util.spec_from_file_location(
        "arc_training_predictions",
        Path(__file__).resolve().parents[1] / "arc" / "training" / "predictions.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    time_count, track_count = 4, 3
    conf = np.linspace(0.0, 1.0, time_count * track_count, dtype=np.float32)
    conf = conf.reshape(time_count, track_count)
    arrays = dict(
        pred=np.zeros((time_count, track_count, 3), np.float32),
        gt=np.zeros((time_count, track_count, 3), np.float32),
        conf=conf,
        queries=np.zeros((track_count, 4), np.float32),
        visible=np.ones((time_count, track_count), bool),
    )

    module._validate_shapes(**arrays, occ=~(conf >= 0.5))
    with pytest.raises(ValueError, match=r"occ must have shape \(4, 3\), got \(3, 4\)"):
        module._validate_shapes(**arrays, occ=np.zeros((track_count, time_count), bool))


# ------------------------------------------------------------- axis fusion ---


def test_cameras_are_fused_per_timestep_by_confidence(dumped_scene):
    """The axis change, checked against a hand-computed weighted mean.

    This repo's `S` is camera-major over cameras x times; the scorers' `T` is
    timesteps with cameras fused. Getting that transpose wrong yields arrays of
    the right shape and plausible magnitude, so it is checked numerically against
    `score_joint.py`'s rule rather than by inspection.
    """

    from arc.training import build_anchor_correspondences

    scene = dumped_scene
    correspondences, _ = build_anchor_correspondences(scene)
    observations = scene.num_observations
    height, width = scene.views[0]["img"].shape[-2:]

    # Distinct per-slot displacement and confidence, so a fusion that ignored the
    # weights, or averaged the wrong axis, cannot coincidentally match.
    tracks = torch.zeros(1, 1, observations, height, width, 3)
    confidence = torch.ones(1, 1, observations, height, width)
    for slot in range(observations):
        tracks[0, 0, slot] = float(slot + 1)
        confidence[0, 0, slot] = float(slot + 1)
    raw = {
        "track_multi": tracks,
        "conf_track_multi": confidence,
        "track_query_idx": scene.track_query_observation_slots.clone(),
        "depth": torch.ones(1, observations, height, width),
        "pose_enc": torch.zeros(1, observations, 9),
    }

    from arc.training import DetachedSim3

    alignment = DetachedSim3(torch.tensor(1.0), torch.eye(3), torch.zeros(3))
    anchors = torch.zeros(correspondences.count, 3)

    arrays = build_prediction_arrays(
        **train_cli._prediction_columns(
            raw, scene, correspondences, alignment, anchors
        ),
        confidence_alpha=_ALPHA,
    )

    covered = sorted({int(t) for t in scene.slot_times.tolist()})
    assert arrays["pred"].shape == (len(covered), correspondences.count, 3)
    assert arrays["gt_vis_any"].shape == (len(covered), correspondences.count)

    # First covered time: slots carrying it, fused by confidence weight.
    slots = [i for i, t in enumerate(scene.slot_times.tolist()) if int(t) == covered[0]]
    weights = np.array([slot + 1 for slot in slots], dtype=np.float64)
    values = np.array([slot + 1 for slot in slots], dtype=np.float64)
    expected = float((values * weights).sum() / weights.sum())

    np.testing.assert_allclose(arrays["pred"][0, :, 0], expected, rtol=1e-5)

    # Confidence itself fuses by MAX, not by the weighted mean the positions use.
    # Pinned against that mean, which for these slots is a strictly smaller number:
    # `gt_vis_any` reduces cameras with `any`, and max is its confidence analogue --
    # a mean would let a point tracked confidently in one camera of four average
    # down while ground truth still called it visible.
    assert float(arrays["conf"][0].max()) == max(slot + 1 for slot in slots)
    np.testing.assert_allclose(
        arrays["conf"][0, :], float(max(slot + 1 for slot in slots)), rtol=1e-5
    )
    assert max(slot + 1 for slot in slots) > expected


def test_the_covered_timestep_column_indexes_the_window_not_the_frames(dumped_scene):
    """The convention, checked on a real scene rather than asserted in a comment."""

    from arc.training import DetachedSim3, build_anchor_correspondences

    scene = dumped_scene
    correspondences, _ = build_anchor_correspondences(scene)
    observations = scene.num_observations
    height, width = scene.views[0]["img"].shape[-2:]
    raw = {
        "track_multi": torch.zeros(1, 1, observations, height, width, 3),
        "conf_track_multi": torch.ones(1, 1, observations, height, width),
        "track_query_idx": scene.track_query_observation_slots.clone(),
    }

    arrays = build_prediction_arrays(
        **train_cli._prediction_columns(
            raw,
            scene,
            correspondences,
            DetachedSim3(torch.tensor(1.0), torch.eye(3), torch.zeros(3)),
            torch.zeros(correspondences.count, 3),
        ),
        confidence_alpha=_ALPHA,
    )

    covered = sorted({int(t) for t in scene.slot_times.tolist()})
    times = arrays["query_points"][:, 0]
    assert times.min() >= 0 and times.max() < len(covered)


def test_the_merged_bundle_is_written_without_a_fusion_step(dumped_scene):
    """Under the merge the model already emits the scorers' axis: transpose, not fuse.

    A writer that still ran the per-slot fusion over T rows would weighted-mean
    each row with itself -- right shape, plausible magnitude, silently different
    confidence channel (max-of-one versus the raw value under any later change).
    Pinned with per-time-valued tracks and confidence so a pass-through and a
    fusion cannot coincide, on hand-built raw dicts because _FakeArc's
    confidence is constant across the observation axis by design and cannot
    tell the two apart.
    """

    from arc.training import (
        DetachedSim3,
        build_anchor_correspondences,
        sparse_targets_per_time,
    )

    scene = dumped_scene
    correspondences, _ = build_anchor_correspondences(scene)
    covered = sorted({int(t) for t in scene.slot_times.tolist()})
    time_count = len(covered)
    height, width = scene.views[0]["img"].shape[-2:]

    tracks = torch.zeros(1, 1, time_count, height, width, 3)
    confidence = torch.ones(1, 1, time_count, height, width)
    for row in range(time_count):
        tracks[0, 0, row] = float(row + 1)
        confidence[0, 0, row] = float(10 * (row + 1))
    raw = {
        "track_multi": tracks,
        "conf_track_multi": confidence,
        "track_query_idx": scene.track_query_observation_slots.clone(),
    }

    arrays = build_prediction_arrays(
        **train_cli._prediction_columns(
            raw,
            scene,
            correspondences,
            DetachedSim3(torch.tensor(1.0), torch.eye(3), torch.zeros(3)),
            torch.zeros(correspondences.count, 3),
            merge_synchronized_slots=True,
        ),
        confidence_alpha=_ALPHA,
    )

    metric = float(scene.track_upscaling_factor)
    assert arrays["pred"].shape == (time_count, correspondences.count, 3)
    assert arrays["conf"].shape == (time_count, correspondences.count)
    for row in range(time_count):
        # The model's row passes through untouched -- no weighted mean anywhere.
        np.testing.assert_allclose(arrays["pred"][row], (row + 1) * metric, rtol=1e-6)
        # And the confidence is the raw per-time channel, unclamped, with no
        # max-over-cameras step left to run.
        np.testing.assert_allclose(arrays["conf"][row], 10.0 * (row + 1), rtol=1e-6)

    merged_visible = sparse_targets_per_time(scene, correspondences)[1]
    np.testing.assert_array_equal(arrays["gt_vis_any"], merged_visible.T.numpy())

    # The covered-timestep convention is unchanged: column 0 still indexes the
    # window, never the original frame numbers.
    times = arrays["query_points"][:, 0]
    assert times.min() >= 0 and times.max() < time_count


# ------------------------------------------------------- the dataset kwargs ---


# A realistic copy of what `from_name` returns for an EVALUATION dataset, which is
# what a replay gets: it passes no `training_args`, so the whole override block at
# kubric_multiview_dataset.py:160-190 is skipped and these defaults survive
# verbatim. Deliberately not an opaque sentinel -- an opaque one asserts that the
# data_root override lands while leaving every other inherited default invisible,
# which is exactly how the 30-scene cap and the random view draw got through.
EVAL_DEFAULT_KWARGS = {
    "data_root": "/split/kubric-multiview/test",
    "seq_len": 24,
    "traj_per_sample": 512,
    "seed": 72,
    "sample_vis_1st_frame": False,
    "tune_per_scene": False,
    "max_videos": 30,
    "num_views": 4,
    "views_to_return": None,
    "ratio_dynamic": 0.5,
    "ratio_very_dynamic": 0.25,
}


def test_the_provider_overrides_every_eval_default_that_breaks_a_replay():
    """Three of these eight were shipped-and-fatal, so each is pinned by name.

    `from_name` returns *evaluation* defaults whenever it is handed no
    `training_args`, which is always, here. Inheriting them silently gave a
    30-scene pool and a random four-view draw per sample.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    kwargs = dict(EVAL_DEFAULT_KWARGS)
    kwargs.update(MVTrackerSceneProvider().dataset_overrides("/rows/own/dir"))

    # Verbatim, never a join: the row's data_root is already the directory scenes
    # sit directly under, so re-resolving it produced a path that existed nowhere.
    assert kwargs["data_root"] == "/rows/own/dir"
    # Not 30. The pool is the whole split, or ~99.4% of a 4956-scene manifest
    # misses -- silently, once scene-load failures are skipped rather than fatal.
    assert kwargs["max_videos"] is None
    # -1 with no views_to_return returns EVERY view. At 4 the loader draws four
    # views at random per sample, which breaks the replay's same-view-sets claim.
    assert kwargs["num_views"] == -1
    assert kwargs["views_to_return"] is None
    # Every eligible track: the scene's own pool is what gets supervised.
    assert kwargs["traj_per_sample"] is None
    # Replayed from the record, not redrawn.
    assert kwargs["enable_scene_transform_augs"] is False
    assert kwargs["enable_cropping_augs"] is False
    # The paired run's clip, not the loader's 1000-metre constructor default.
    # This one is invisible in EVAL_DEFAULT_KWARGS on purpose: `from_name` never
    # emits `max_depth` at all, so nothing above would have shown it missing.
    assert kwargs["max_depth"] == 24.0


def test_the_trainers_held_out_clip_length_is_the_loaders_evaluation_clip():
    """DEFAULT_VAL_SEQ_LEN clamps the held-out window at parse time, with no
    scene load, on the strength of the loader being built with seq_len=24 -- the
    eval default above, which dataset_overrides leaves alone. A seq_len override
    added there would desync the parse-time window from the loaded clip silently
    (a longer clip would score fewer frames than it holds; a shorter one would
    fail the loader's own n_frames >= seq_len assert), so the two are pinned to
    each other: move one, move both."""

    from arc.training.scene_provider import MVTrackerSceneProvider

    assert train_cli.DEFAULT_VAL_SEQ_LEN == EVAL_DEFAULT_KWARGS["seq_len"] == 24
    assert "seq_len" not in MVTrackerSceneProvider().dataset_overrides("/d")


def test_the_depth_clip_is_the_paired_runs_and_is_overridable():
    """The value mirrors another repo's config, so it must not be a literal here.

    `from_name` never emits `max_depth`, so this is not an inherited kwarg being
    corrected -- it is a constructor default (1000) that would otherwise apply
    because a replay is built without training args. Nothing raises when it is
    wrong; the run simply trains on geometry and labels clipped 40x further out
    than the run it is paired with.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    assert MVTrackerSceneProvider().dataset_overrides("/d")["max_depth"] == 24.0
    # Overridable, because the upstream config it mirrors can move.
    provider = MVTrackerSceneProvider(max_depth=12.5)
    assert provider.dataset_overrides("/d")["max_depth"] == 12.5


def test_the_dynamic_ratios_are_left_alone_deliberately():
    """These LOOK like they should be overridden, and must not be.

    They govern the eligible pool's composition, which after the track-route
    inversion is exactly what gets supervised -- so inheriting an eval value
    would be a systematic difference from the paired run. It is not one:
    `ratio_dynamic` is overridden only under `modes.pretrain_only`
    (kubric_multiview_dataset.py:182-184), and the curve run's training stream
    (cli/train.py:541) does not take that branch, so MVTracker trains at 0.5/0.25
    too. The 0.1/0.0 pair belongs to the pretrain stream, which no manifest row
    replays. Matching is the point; "fixing" these would create the divergence.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    overrides = MVTrackerSceneProvider().dataset_overrides("/rows/own/dir")

    assert "ratio_dynamic" not in overrides
    assert "ratio_very_dynamic" not in overrides


# --------------------------------------------------------- the pool guard ---


@pytest.fixture
def stub_loader(monkeypatch):
    """MVTracker's loader, reduced to the two things ``_dataset`` uses of it.

    Inserted through ``sys.modules`` like ``stub_transform_scene``, which is what
    the provider's deferred import exists to allow. Records each construction so
    a test can count pool scans, the expensive part of a real build.
    """

    import sys
    import types

    state = {"builds": []}

    class _Dataset:
        def __init__(self, **kwargs):
            state["builds"].append(kwargs["data_root"])
            state["kwargs"] = kwargs
            # Two scenes, so any real_len a test asserts on disagrees loudly.
            self.seq_names = ["0000", "0001"]
            self.seq_view_counts = list(state.get("view_counts", [4, 4]))

        @staticmethod
        def from_name(name, dataset_root, just_return_kwargs=False):
            return {"data_root": os.path.join(dataset_root, "kubric-multiview", "test")}

    module = types.ModuleType("mvtracker.datasets.kubric_multiview_dataset")
    module.KubricMultiViewDataset = _Dataset
    datasets = types.ModuleType("mvtracker.datasets")
    datasets.kubric_multiview_dataset = module
    root = types.ModuleType("mvtracker")
    root.datasets = datasets
    monkeypatch.setitem(sys.modules, "mvtracker", root)
    monkeypatch.setitem(sys.modules, "mvtracker.datasets", datasets)
    monkeypatch.setitem(
        sys.modules, "mvtracker.datasets.kubric_multiview_dataset", module
    )
    return state


def test_the_rows_data_root_reaches_the_loader_unjoined(stub_loader):
    """The regression test for the defect that resolved every scene nowhere.

    `from_name` builds its `data_root` by joining `<root>/kubric-multiview/
    <subset>`. Handing it a row's already-resolved path as `dataset_root` made it
    join a second time, so a row naming `.../kubric-multiview/train` opened
    `.../kubric-multiview/train/kubric-multiview/test` -- a path that exists
    nowhere, failing at construction on the first step of every plan.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    MVTrackerSceneProvider()._dataset("/pool/kubric-multiview/train", None)

    used = stub_loader["kwargs"]["data_root"]
    assert used == "/pool/kubric-multiview/train"
    # The join would have appended a second one; nothing may re-resolve the path.
    assert used.count("kubric-multiview") == 1
    # And the value the provider decides reaches the loader, not just the dict.
    assert stub_loader["kwargs"]["max_depth"] == 24.0


def test_a_pool_of_the_wrong_size_is_refused_naming_both_counts():
    """The generalisation of the max_videos bug, rather than a fix for it.

    A cap was one way to open a quietly different pool; a moved split or a
    half-staged copy are others, and the next one will not look like a cap. Each
    loads fine and simply is not the pool the run sampled, after which every
    seq_name resolves against the wrong set. The manifest already records the
    wrap period, so this is a comparison, not an assumption.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    dataset = SimpleNamespace(seq_names=[f"{i:04d}" for i in range(30)])

    with pytest.raises(SceneProviderError) as excinfo:
        MVTrackerSceneProvider()._check_pool_size(dataset, "/pool", 4956)

    # Both counts, because "wrong pool" is not actionable and "30 against 4956"
    # names the cap on sight.
    message = str(excinfo.value)
    assert "30" in message and "4956" in message and "/pool" in message


def test_a_matching_pool_passes_and_an_unrecorded_one_is_not_invented():
    """None is a real answer, not a missing one.

    Held-out plans come from a JSON list of names rather than a manifest row, so
    they carry no drawn-from count. Guessing one -- say, asserting the held-out
    pool matches the training pool -- would fail every correct run.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    provider = MVTrackerSceneProvider()
    dataset = SimpleNamespace(seq_names=["0000", "0001", "0002"])

    provider._check_pool_size(dataset, "/pool", 3)
    provider._check_pool_size(dataset, "/pool", None)


def test_the_pool_guard_reaches_a_cached_dataset_too():
    """A second data_root's plan must not skip the check by hitting the cache.

    The dataset is built once per data_root and reused, so a guard that only ran
    on construction would check the first plan and wave through every later one
    -- including the row whose real_len actually disagrees.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    provider = MVTrackerSceneProvider()
    dataset = SimpleNamespace(seq_names=["0000", "0001"])
    provider._datasets["/pool"] = dataset

    assert provider._dataset("/pool", 2) is dataset
    with pytest.raises(SceneProviderError, match="real_len=99"):
        provider._dataset("/pool", 99)


def test_a_mismatched_pool_is_built_once_however_many_steps_retry(stub_loader):
    """The trainer skips a failed load and tries again, so this must be cheap.

    Construction scans the whole pool -- thousands of scenes, per build. A guard
    that ran before the object was cached would discard it, so every retry before
    the consecutive-skip limit aborts would rescan from scratch. The verdict is
    identical each time, so the object is kept and the retries re-raise off the
    cache. This drives the real build path, not a pre-seeded cache, because the
    ordering it pins is inside that path.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    provider = MVTrackerSceneProvider()

    for _ in range(3):
        with pytest.raises(SceneProviderError, match="real_len=4956"):
            provider._dataset("/pool", 4956)

    assert stub_loader["builds"] == ["/pool"], "the pool was rescanned on a retry"
    assert "/pool" in provider._datasets, "a usable loader was thrown away"


def test_the_dataset_name_is_parsed_once_and_every_build_starts_from_it(
    stub_loader, monkeypatch
):
    """main() parses the name before the model load and every later build
    reuses that parse: from_name runs once however many pools are built, and a
    caller mutating the dict it got back cannot change what the next build
    starts from."""

    import sys

    from arc.training.scene_provider import MVTrackerSceneProvider

    loader = sys.modules["mvtracker.datasets.kubric_multiview_dataset"]
    parsed = []
    parse = loader.KubricMultiViewDataset.from_name
    monkeypatch.setattr(
        loader.KubricMultiViewDataset,
        "from_name",
        staticmethod(lambda name, **kwargs: parsed.append(name) or parse(name, **kwargs)),
    )
    provider = MVTrackerSceneProvider(dataset_name="kubric-multiview-v3-noise1cm")

    provider.loader_kwargs()["poisoned"] = True
    provider._dataset("/pool/a", None)
    provider._dataset("/pool/b", None)

    assert parsed == ["kubric-multiview-v3-noise1cm"]
    assert stub_loader["builds"] == ["/pool/a", "/pool/b"]
    assert "poisoned" not in stub_loader["kwargs"]


@pytest.mark.parametrize(
    "refusal, said",
    [
        (AssertionError("Unparsed part of the dataset name: -nosie1cm"), "-nosie1cm"),
        (AssertionError(), "its parser refused it without a reason"),
        (
            ValueError("could not convert string to float: '1.2.3'"),
            "could not convert string to float: '1.2.3'",
        ),
    ],
    ids=["assert", "bare-assert", "noise-float"],
)
def test_a_dataset_name_mvtracker_refuses_is_refused_by_flag(
    stub_loader, monkeypatch, refusal, said
):
    """MVTracker's parser refuses by assert -- a bare one for a -training
    name -- and a malformed noise value (-noise1.2.3cm) by float's ValueError;
    either becomes the provider's own error, which main() turns into a
    command-line refusal before the model load, naming the flag."""

    import sys

    from arc.training.scene_provider import MVTrackerSceneProvider

    def refuse(name, **kwargs):
        raise refusal

    loader = sys.modules["mvtracker.datasets.kubric_multiview_dataset"]
    monkeypatch.setattr(loader.KubricMultiViewDataset, "from_name", staticmethod(refuse))

    with pytest.raises(SceneProviderError) as excinfo:
        MVTrackerSceneProvider(dataset_name="kubric-multiview-v3-nosie1cm").loader_kwargs()

    message = str(excinfo.value)
    assert message.startswith("--dataset_name 'kubric-multiview-v3-nosie1cm' is not")
    assert message.endswith(said)
    assert stub_loader["builds"] == []


def test_a_training_name_is_refused_with_the_name_a_replay_takes(
    stub_loader, monkeypatch
):
    """The paired run's own dataset name is a -training one, which MVTracker
    refuses with a bare assert outside its training run. The refusal says so
    and names the evaluation name to pass instead."""

    import sys

    from arc.training.scene_provider import MVTrackerSceneProvider

    def refuse(name, **kwargs):
        raise AssertionError()

    loader = sys.modules["mvtracker.datasets.kubric_multiview_dataset"]
    monkeypatch.setattr(loader.KubricMultiViewDataset, "from_name", staticmethod(refuse))

    for name in ("kubric-multiview-v3-training", "kubric-multiview-v3-overfit-on-training"):
        with pytest.raises(SceneProviderError) as excinfo:
            MVTrackerSceneProvider(dataset_name=name).loader_kwargs()
        assert "needs MVTracker's training config" in str(excinfo.value)
        assert str(excinfo.value).endswith("pass the evaluation name, 'kubric-multiview-v3'")


def test_a_pool_its_index_no_longer_describes_is_refused_before_any_step(
    stub_loader, tmp_path
):
    """A re-pack that dropped a view from a scene keeps the scene count -- the
    one thing a step checks -- and a later step drawing the lost camera dies
    where the loop absorbs nothing, at the same step on every resume. The
    check names the scene, both counts and the rebuild command; a pool its
    index still describes passes, scanned once for the steps to reuse. The
    clip pool is checked by name."""

    from arc.training.scene_provider import DumpClipSceneProvider, MVTrackerSceneProvider
    from arc.training.scene_sampler import PoolIndex, PoolScene

    index = PoolIndex(scenes=(PoolScene("0000", 4), PoolScene("0001", 4)), content_hash="x")
    provider = MVTrackerSceneProvider()
    provider.check_pool_index("/pool", index)
    provider._dataset("/pool", 2)
    assert stub_loader["builds"] == ["/pool"]

    stub_loader["view_counts"] = [4, 3]
    with pytest.raises(SceneProviderError) as excinfo:
        MVTrackerSceneProvider().check_pool_index("/repacked", index)
    message = str(excinfo.value)
    assert "0001: index 4 views, pool 3" in message
    assert "--scene_pool /repacked --build_pool_index" in message

    clips = tmp_path / "clips"
    for name in ("a__1__0", "b__2__0"):
        (clips / name).mkdir(parents=True)
    clip_index = PoolIndex(
        scenes=(PoolScene("a__1__0", 4), PoolScene("c__3__0", 4)), content_hash="y"
    )
    with pytest.raises(SceneProviderError) as excinfo:
        DumpClipSceneProvider().check_pool_index(str(clips), clip_index)
    assert "c__3__0: in the index, not in the pool" in str(excinfo.value)
    assert "b__2__0: in the pool, not in the index" in str(excinfo.value)
    assert "--extra_pool" in str(excinfo.value)


def test_a_held_out_list_is_checked_against_the_pool_in_one_scan(stub_loader):
    """Every name the pool lacks is named at once, before the model load; the
    scan is the one the held-out preflight then loads from."""

    from arc.training.scene_provider import MVTrackerSceneProvider

    provider = MVTrackerSceneProvider()

    provider.require_scenes("/val", ["0000", "0001"])
    with pytest.raises(
        SceneProviderError,
        match=re.escape("scene(s) ['0007', '0009'] are not in the pool at '/val' (2 scenes)"),
    ):
        provider.require_scenes("/val", ["0007", "0001", "0009"])

    assert stub_loader["builds"] == ["/val"]


# ------------------------------------------------------------ query anchors ---


def _anchor_plan(**record_overrides):
    """A real StepPlan whose window the anchor slots index into.

    ``views=[1, 0]`` on purpose: slot 0 then names camera id 1, which is what
    separates a *relative* slot from an absolute camera id. ``seq_len=4`` at
    stride 2 seats two times, matching the four-frame fixture scene.
    ``scene_transform=None`` keeps ``__call__`` off the transform path, which
    imports mvtracker; ``real_len=1`` matches the one-scene stub pool below.
    """

    from test_manifest_plan import _record
    from arc.training.manifest_plan import plan_record

    record = _record(
        seq_name="0000",
        views=[1, 0],
        seq_len=4,
        real_len=1,
        scene_transform=None,
        **record_overrides,
    )
    return plan_record(record, budget=48, stride=2)


def test_the_default_provider_spec_resolves_to_build_scenes_own_default():
    """(0, 0) resolves to (cameras[0], times[0]) -- exactly the anchor
    build_scene chooses when query_anchors is omitted, so the default changes
    nothing about existing runs."""

    from arc.training.scene_provider import MVTrackerSceneProvider

    provider = MVTrackerSceneProvider()
    plan = _anchor_plan()

    assert provider.query_anchor_slots == ((0, 0),)
    assert provider.resolve_query_anchors(plan) == (
        (plan.cameras[0], plan.times[0]),
    )


def test_the_provider_resolves_relative_slots_against_the_steps_own_window():
    """Slot 0:0 on a (1, 0) view list anchors camera id 1 -- relative, not
    absolute -- and the resolved pair reaches the scene through
    scene_from_datapoint end to end."""

    from arc.training.scene_provider import MVTrackerSceneProvider

    plan = _anchor_plan()
    assert plan.cameras == (1, 0) and len(plan.times) == 2

    class _Pool:
        seq_names = ["0000"]

        def __getitem__(self, index):
            datapoint = fixture_datapoint(time_count=4, view_count=2)
            # The provider's column selection reads the loaded sample's own
            # eligible pool; the fixture carries three tracks.
            datapoint.sample_track_indices = [0, 1, 2]
            return datapoint, True

    resolved_scenes = []
    for slots, expected in (
        (((0, 0),), ((1, plan.times[0]),)),
        (((1, 1),), ((0, plan.times[1]),)),
        (((0, 0), (1, 0)), ((1, plan.times[0]), (0, plan.times[0]))),
    ):
        provider = MVTrackerSceneProvider(
            min_shared_queries=1, query_anchor_slots=slots
        )
        provider._datasets[plan.data_root] = _Pool()
        scene = provider(plan)
        assert scene.query_anchors == expected, slots
        resolved_scenes.append(scene)

    # The first anchor is primary: it owns the query observation slot.
    primary = resolved_scenes[0].observations[
        resolved_scenes[0].query_observation_slot
    ]
    assert primary.camera_id == 1
    assert primary.original_time == plan.times[0]


def test_the_provider_attaches_geometry_view_keys_when_its_flags_are_on():
    """The live training chain, EXECUTED: provider -> scene_from_datapoint ->
    build_scene -> _attach_view_geometry.

    The AST wiring test in test_trainer_loop pins the driver's call sites;
    this pins that the chain actually delivers view dicts carrying the keys.
    Severing any of its pass-through points -- the provider's kwargs, the
    scene_from_datapoint forwarding, or the build_scene attach -- leaves the
    rest of the suite green, because every other end-to-end scene test builds
    its scene with build_scene directly, never through the provider. One flag
    per arm, so the arms also pin that each flag attaches only its own key.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    plan = _anchor_plan()

    class _Pool:
        seq_names = ["0000"]

        def __getitem__(self, index):
            datapoint = fixture_datapoint(time_count=4, view_count=2)
            datapoint.sample_track_indices = [0, 1, 2]
            return datapoint, True

    for input_depth, input_camera in ((True, False), (False, True)):
        provider = MVTrackerSceneProvider(
            min_shared_queries=1,
            input_depth=input_depth,
            input_camera_vectors=input_camera,
        )
        provider._datasets[plan.data_root] = _Pool()

        scene = provider(plan)

        for view in scene.views:
            height, width = view["img"].shape[-2:]
            if input_depth:
                assert view["depth_map"].shape == (1, 2, height, width)
                assert view["depth_map"].dtype == torch.float32
            else:
                assert "depth_map" not in view
            if input_camera:
                assert view["camera_vector"].shape == (1, 11)
                assert view["camera_vector"].dtype == torch.float32
            else:
                assert "camera_vector" not in view


def test_an_anchor_slot_outside_the_plans_window_is_a_config_error_not_a_skip():
    """The step loop's skip policy absorbs SceneProviderError as one bad scene;
    a mis-sized anchor spec must kill the run instead, so it raises ValueError.
    (The trainer refuses such a spec at plan time; this is the backstop.)"""

    from arc.training.scene_provider import MVTrackerSceneProvider

    plan = _anchor_plan()
    provider = MVTrackerSceneProvider(query_anchor_slots=((0, 5),))

    with pytest.raises(ValueError, match="0:5") as excinfo:
        provider.resolve_query_anchors(plan)
    assert not isinstance(excinfo.value, SceneProviderError)

    view_provider = MVTrackerSceneProvider(query_anchor_slots=((2, 0),))
    with pytest.raises(ValueError, match="2:0"):
        view_provider.resolve_query_anchors(plan)

    # A negative slot is refused at construction: resolve_query_anchors checks
    # only the upper bound, so -1 would otherwise wrap via Python indexing to
    # the LAST camera and silently anchor a different observation.
    with pytest.raises(ValueError, match="never wrap"):
        MVTrackerSceneProvider(query_anchor_slots=((-1, 0),))

    # And that raise is the default, which --adaptive_query_anchors relaxes.
    assert MVTrackerSceneProvider().adaptive_query_anchors is False


def test_adaptive_drops_the_slots_a_step_cannot_seat_and_keeps_spec_order():
    """The flag turns the spec from a per-run contract into a per-step ceiling.

    The manifest's steps carry 1-6 views, so under the contract one 2-view step
    vetoes camera slot 3 for the whole stream. Here the same 2x2 step keeps the
    slots it can seat and drops only slot 2, and the survivors stay in spec
    order -- which is what makes the first of them primary.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    plan = _anchor_plan()
    assert plan.cameras == (1, 0) and len(plan.times) == 2

    provider = MVTrackerSceneProvider(
        query_anchor_slots=((1, 1), (2, 0), (0, 5), (0, 0)),
        adaptive_query_anchors=True,
    )

    # 2:0 exceeds the views and 0:5 the times; the other two survive, in the
    # order they were declared rather than sorted.
    assert provider.resolve_query_anchors(plan) == (
        (plan.cameras[1], plan.times[1]),
        (plan.cameras[0], plan.times[0]),
    )

    # Negatives are still refused at construction: adaptive drops slots that are
    # too LARGE, and a -1 would wrap rather than not fit.
    with pytest.raises(ValueError, match="never wrap"):
        MVTrackerSceneProvider(
            query_anchor_slots=((-1, 0),), adaptive_query_anchors=True
        )


def test_the_first_surviving_anchor_owns_the_scene_under_adaptive():
    """A dropped primary hands the Sim(3) to the next slot that seats.

    Asserted through scene_from_datapoint rather than on the resolved tuple,
    because "primary" is a property of the built scene: it is the observation
    query_observation_slot points at.
    """

    from arc.training.scene_provider import MVTrackerSceneProvider

    plan = _anchor_plan()

    class _Pool:
        seq_names = ["0000"]

        def __getitem__(self, index):
            datapoint = fixture_datapoint(time_count=4, view_count=2)
            datapoint.sample_track_indices = [0, 1, 2]
            return datapoint, True

    provider = MVTrackerSceneProvider(
        min_shared_queries=1,
        # Slot 2 is declared first and this step cannot seat it.
        query_anchor_slots=((2, 0), (1, 0)),
        adaptive_query_anchors=True,
    )
    provider._datasets[plan.data_root] = _Pool()
    scene = provider(plan)

    assert scene.query_anchors == ((0, plan.times[0]),)
    primary = scene.observations[scene.query_observation_slot]
    assert primary.camera_id == 0 and primary.original_time == plan.times[0]


def test_a_stale_index_refusal_shows_eight_problems_and_counts_the_rest():
    """A re-pack of a 4,970-scene pool can change hundreds of scenes: the
    refusal names the first eight and says how many more there are."""

    from arc.training.scene_provider import _stale_index_message

    problems = [f"{index:04d}: in the pool, not in the index" for index in range(11)]
    message = _stale_index_message("/pool", problems, "kubric")

    assert "0007: in the pool, not in the index" in message
    assert "0008:" not in message
    assert "; and 3 more. A re-pack changed it" in message
