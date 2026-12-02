"""Write held-out predictions in the schema the cluster's scorers already read.

Nothing here scores anything.  ``evaluate_3dpt`` lives in MVTracker's environment,
not this one, so the trainer emits files and a companion job scores them.  That
split is why the schema matters more than usual: a file that looks scorable and
is not costs a whole eval cycle to discover.

The schema and the four cluster scorers that write or read it, all in the cluster
repository (whose ``triton/arrow/bundle.py`` also writes this module's nine keys, from
ARROW's outputs, with a fixed ``tau`` and NaN ``confidence_alpha`` and
``tau_distance_m``):

* ``score.py`` / ``score_joint.py`` write the five-key schema this file extends
  (``pred``, ``gt``, ``occ``, ``query_points``, ``gt_vis_any``) from 4RC's own
  inference outputs, and pass ``evaluate_3dpt(gt, gt_vis_any, pred, ~occ, ...)``
  -- note the scorer wants predicted **visibility**, so the schema stores
  occlusion and the scorer inverts it.  A reader that follows the schema inverts
  ``occ`` the same way, so storing visibility in it would silently invert every
  occlusion metric such a reader computes, as it would the trainer's own
  ``predicted_occluded_fraction`` (the mean of this module's ``occ``); none of
  these scorers reads ``occ`` from a file.
* ``score_official.py`` reads ``gt``, ``pred`` and ``gt_vis_any``, selects the
  points visible at frame 0 (``gt_vis_any[0]``), and runs upstream's
  ``compute_average_pts_within_thresh`` on that subset.
* ``score_curve.py`` scores these files.  It skips one without ``conf`` (a
  five-key file from before the confidence contract) or without any of ``pred``,
  ``gt``, ``query_points`` and ``gt_vis_any``, and thresholds ``conf`` itself at
  ``--tau``, else at the file's own ``tau``, skipping a file whose ``tau`` is NaN
  when no ``--tau`` is given -- see "no operating point" below.  It never reads
  ``occ``.

``conf`` is the artifact; ``occ`` is one operating point on it
-------------------------------------------------------------

``occ`` used to be ``~gt_vis_any``: ground truth, inverted, written into the slot
reserved for a prediction.  Every AJ and OA figure produced from those files was
therefore scored with **oracle visibility** (delta_avg masks on the ground-truth
occlusion alone, so it stands), and the track head's
confidence channel was read by no metric at all.

What this module writes now is the raw per-``(T,N)`` confidence, and *thresholding
is a scoring-side decision* -- swept over a grid downstream, not frozen into a
training run.  ``occ`` ships beside it as a single default operating point, at a
threshold recorded in the same file so a figure can never be separated from what
produced it.

``occ`` is now a **prediction** while ``gt_vis_any`` stays ground truth.  The two
are no longer complements and neither may be substituted for the other.

The reference threshold
-----------------------

::

    tau = confidence_alpha / OCCLUSION_DISTANCE_M

Minimising the confidence term ``conf * err - alpha * log(conf)`` over ``conf``
gives ``conf* = alpha / err`` (see :func:`arc.training.losses.resolve_confidence_alpha`),
so a point's *implied* error is ``alpha / conf``, and calling it occluded when that
implied error exceeds ``d`` is exactly ``conf < alpha / d``.  ``err`` is the
sample's Huber value at ``--huber_delta_m``, averaged over the three axes, so ``d``
is a Huber value too, not a distance: at the default 5 cm knee, 0.10 is reached
near 2 m of error on each axis, not at 10 cm.

A quantile rule -- "tau is the median confidence of the step" -- was considered and
rejected.  The ground-truth occlusion rate on this held-out set is 10.6%, so a
median threshold labels 50% of entries occluded by construction and scores worse
than a model that never predicts occlusion at all: a broken *threshold* that reads
as a broken *channel*.

**``confidence_alpha`` does not violate the no-ground-truth invariant, and must not
be "fixed" back out of this rule.**  The invariant is that nothing computed *from
the eval's ground truth* may enter the predicted visibility of an eval sample.
``confidence_alpha`` is a training-time constant, resolved once at the first
executed step and carried in the checkpoint -- a model parameter, the same as any
learned scale, reused unchanged at inference.  A per-step quantile over samples
selected by ground-truth visibility would not be.  The test of any future variant
is whether it could run on an unlabelled video.

**An inert default threshold on the first real run is expected, not a bug.**  One
archived run resolved its alpha at ``1.0624757247242371``; at
``d = 0.10`` that puts tau at 10.6, below the p05 near 36 that
``arc.training.runtime.confidence_stats`` records for the channel.  So the
default ``occ`` may be all-visible and ``predicted_occluded_fraction`` at or
near zero.  That follows
from where ``d`` sits, not only from a barely supervised channel: at the term's
optimum ``conf = alpha/err``, the default calls a point occluded only once its
own Huber error passes 0.10, about 2 m on each axis.  It is not this file
misbehaving.  **Do not
tune ``d`` to make the number look better** -- sweep tau over ``conf`` instead;
that is what ``conf`` is stored for.

When there is no operating point
--------------------------------

``--confidence_alpha auto`` resolves only inside the confidence term, so a
``--confidence_weight 0`` run never resolves one.  Such a run writes
``confidence_alpha`` and ``tau`` as NaN and **omits ``occ`` entirely**.

Absence, not a sentinel.  The five-key schema presents ``occ`` as the prediction,
so a reader that takes it as given would score an all-occluded array and report
OA near 10.6% beside real numbers, the same kind of silently wrong figure this
module exists to stop producing.  With the key absent, any unguarded ``z["occ"]``
raises ``KeyError`` naming the key.  ``score_curve.py`` never reads ``occ``: it
skips such a file with a message because its ``tau`` is NaN, and scores its
``conf`` at a ``--tau`` given on its command line.

Recomputing ``occ`` downstream
------------------------------

``occ`` is a total function of two arrays in the same file::

    occ = ~(conf >= tau)

Everything is float32 -- ``conf``, ``tau``, ``confidence_alpha`` and
``tau_distance_m`` -- so this reproduces the stored ``occ`` bit for bit whichever
dtype a reader promotes to.  A float64 threshold against a float32 confidence does
not: the two disagree within one ulp, and NEP 50 weak promotion gives a third
answer again.  ``tau == confidence_alpha / tau_distance_m`` holds exactly on
reload for the same reason.

Two details that are easy to get wrong and impossible to notice afterwards:

* ``query_points[:, 0]`` is the index into the **covered timesteps**, not the
  original frame number.  A window that trains on times ``(0, 2, 4)`` writes
  ``0, 1, 2`` here.  Writing the original times instead shifts every query onto
  the wrong row of ``gt``.
* ``occ`` and ``conf`` are per (timestep, track) and must cover every covered
  timestep, not only the supervised ones -- score_curve.py indexes ``conf``
  positionally against ``gt``, and ``occ`` is ``conf`` thresholded, so it shares
  that layout.  A timestep's cameras are reduced into ``conf`` with **max** (under
  ``--merge_synchronized_slots`` the head already emits one ``conf`` per time, so
  the writer reduces nothing), mirroring the ``any`` that reduces them into
  ``gt_vis_any`` and matching the camera max in score_joint.py's own
  ``~(max over cameras of conf > tau)``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# The cluster's five-key schema (score.py writes it), then ours. Named once so the
# writer and its test assert against one definition rather than two hand-copied
# lists.
PREDICTION_KEYS = (
    "pred",
    "gt",
    "occ",
    "query_points",
    "gt_vis_any",
    "conf",
    "tau",
    "confidence_alpha",
    "tau_distance_m",
)

# What a run with no resolved `confidence_alpha` writes: everything but `occ`,
# which such a run has no threshold to compute. Absence rather than a sentinel --
# a reader that indexes `z["occ"]` must raise rather than score an all-occluded
# array; no cluster scorer reads `occ` from a bundle (score_curve.py thresholds
# `conf` itself).
UNTHRESHOLDED_PREDICTION_KEYS = tuple(key for key in PREDICTION_KEYS if key != "occ")

# The value of the confidence term's implied error `alpha/conf` above which a
# point is called occluded. Not a distance, whatever this name and the stored
# `tau_distance_m` say: `alpha/conf` is a Huber value, so at the default 5 cm knee
# 0.10 is reached near 2 m of error on each axis (see the module docstring). A
# module constant and not a flag: sweeping tau over the stored
# `conf` is algebraically the same as sweeping this at fixed alpha, so a flag would
# be a second control surface for one quantity and a way for two runs to differ
# invisibly.
OCCLUSION_DISTANCE_M = 0.10


def _as_array(value, dtype: str | type) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _as_float_array(value, name: str) -> np.ndarray:
    """Cast to float32, but **refuse** a non-floating input rather than convert it.

    ``_as_array`` casts unconditionally, which is right for the arrays whose dtype
    carries no information.  It is wrong for confidence: a boolean visibility mask
    handed in here would become 1.0/0.0, threshold to something, and reproduce the
    ground-truth ``occ`` this module exists to stop writing -- the original defect
    wearing the new API.
    """

    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if not value.dtype.is_floating_point:
            raise ValueError(f"{name} must be a floating tensor, got {value.dtype}")
        value = value.float()
    array = np.asarray(value)
    if not np.issubdtype(array.dtype, np.floating):
        raise ValueError(f"{name} must have a floating dtype, got {array.dtype}")
    return array.astype(np.float32, copy=False)


def _alpha_array(confidence_alpha) -> np.float32:
    """The run's confidence alpha as the float32 the bundle stores, or NaN."""

    if confidence_alpha is None:
        return np.float32(np.nan)
    array = _as_float_array(confidence_alpha, "confidence_alpha")
    if array.ndim != 0:
        raise ValueError(
            "confidence_alpha must be a scalar; one threshold belongs to a whole "
            f"run, not to a scene or a timestep, got shape {array.shape}"
        )
    return np.float32(array)


def reference_tau(confidence_alpha) -> np.float32:
    """The confidence at which the term's implied error ``alpha/conf`` reaches ``d``.

    NaN when the run resolved no alpha: ``--confidence_alpha auto`` resolves only
    inside the confidence term, so a ``--confidence_weight 0`` run never has one.
    A NaN here is the honest statement that the run has no reference operating
    point; ``conf`` is still the artifact and is swept downstream.

    Computed in float32 so ``tau == confidence_alpha / tau_distance_m`` holds
    exactly for a reader that reloads the two stored scalars.
    """

    alpha = _alpha_array(confidence_alpha)
    return np.float32(alpha / np.float32(OCCLUSION_DISTANCE_M))


def _occluded_from_confidence(conf: np.ndarray, tau: np.float32) -> np.ndarray:
    """``occ = ~(conf >= tau)``.  Recomputable verbatim from the two stored arrays.

    The negation of the visible side rather than ``conf < tau`` so a NaN confidence
    lands **occluded**; on finite confidence the two are identical, tie included
    (``conf == tau`` is visible).  ``expp1`` is ``1 + exp(x)`` and overflows to
    ``+inf`` in the head's float32 above a logit of about 88.7, and an infinite
    confidence is a real, enormous one -- it stays visible.  A NaN is the absence
    of a call, and crediting it as a confident visible call would manufacture a
    positive.
    """

    return ~(conf >= tau)


def _validate_shapes(
    *,
    pred: np.ndarray,
    gt: np.ndarray,
    conf: np.ndarray,
    queries: np.ndarray,
    visible: np.ndarray,
    occ: np.ndarray | None,
) -> None:
    """The shape contract the writer's builder checks.

    The cluster repo's ``triton/arrow/bundle.py`` also calls it, loading this
    file by path and passing ``occ``, so its name and keywords are an interface.
    """

    if pred.ndim != 3 or pred.shape[-1] != 3:
        raise ValueError(f"pred must have shape (T,N,3), got {pred.shape}")
    if gt.shape != pred.shape:
        raise ValueError(f"gt {gt.shape} must match pred {pred.shape}")
    time_count, track_count = pred.shape[:2]
    # Checked even though N == the correspondence count: `conf` arrives from
    # `gather_at_correspondences` as (M,S), camera-major over cameras x times, and
    # must be fused first. An unfused conf whose S happened to equal T would
    # transpose the threshold onto the wrong points and still write a valid file.
    if conf.shape != (time_count, track_count):
        raise ValueError(
            f"conf must have shape {(time_count, track_count)}, got {conf.shape}"
        )
    if occ is not None and occ.shape != (time_count, track_count):
        raise ValueError(
            f"occ must have shape {(time_count, track_count)}, got {occ.shape}"
        )
    if visible.shape != (time_count, track_count):
        raise ValueError(
            f"gt_vis_any must have shape {(time_count, track_count)}, got {visible.shape}"
        )
    if queries.ndim != 2 or queries.shape != (track_count, 4):
        raise ValueError(
            f"query_points must have shape {(track_count, 4)}, got {queries.shape}"
        )
    # The covered-timestep convention, checked rather than trusted: a caller that
    # wrote original frame numbers here would otherwise produce a file that scores
    # every query against the wrong row of gt, with no error anywhere.
    times = queries[:, 0]
    if times.size and (times.min() < 0 or times.max() >= time_count):
        raise ValueError(
            f"query_points[:,0] must index the {time_count} covered timesteps, got "
            f"[{times.min()}, {times.max()}]. These are positions in the selected "
            "window, not original frame numbers"
        )
    if not np.allclose(times, np.rint(times), atol=1e-6):
        raise ValueError("query_points[:,0] must hold integer timestep indices")


def build_prediction_arrays(
    *,
    predicted_positions,
    ground_truth_positions,
    confidence,
    confidence_alpha,
    query_points,
    visible_any_camera,
) -> dict[str, np.ndarray]:
    """Validate and cast one scene's prediction bundle.

    Takes the model's confidence channel and the run's ``confidence_alpha``, and
    derives ``tau``, ``tau_distance_m`` and ``occ`` here rather than accepting an
    ``occluded`` array from the caller.  The defect this replaces *was* a caller
    computing ``occ`` from something other than what the file claimed; deriving
    every one of them from a single input makes "``occ`` disagrees with its own
    threshold" unrepresentable, and makes "is there a threshold at all" one
    decision rather than four.

    Split from the writer so the contract can be tested without touching a
    filesystem, and so a caller assembling the arrays gets the error at the point
    it can still fix them.
    """

    pred = _as_array(predicted_positions, np.float32)
    gt = _as_array(ground_truth_positions, np.float32)
    conf = _as_float_array(confidence, "conf")
    queries = _as_array(query_points, np.float32)
    visible = _as_array(visible_any_camera, bool)

    alpha = _alpha_array(confidence_alpha)
    tau = reference_tau(alpha)

    _validate_shapes(
        pred=pred, gt=gt, conf=conf, queries=queries, visible=visible, occ=None
    )

    arrays = {
        "pred": pred,
        "gt": gt,
        "query_points": queries,
        "gt_vis_any": visible,
        "conf": conf,
        "tau": tau,
        "confidence_alpha": alpha,
        "tau_distance_m": np.float32(OCCLUSION_DISTANCE_M),
    }
    if np.isfinite(tau):
        arrays["occ"] = _occluded_from_confidence(conf, tau)
    # Otherwise omitted, deliberately: a run that resolved no `confidence_alpha`
    # has no reference operating point, and absence is the only representation of
    # that which a scorer cannot mistake for a prediction. See the module
    # docstring. Spelled as a branch rather than left to `~(conf >= nan)`, which
    # happens to be True everywhere -- load-bearing behaviour must not depend on
    # NaN comparison semantics a reader has to know to see.
    return arrays


def _expected_keys(arrays) -> tuple[str, ...]:
    """``occ`` is expected exactly when the bundle has a finite reference threshold."""

    tau = arrays.get("tau")
    finite = tau is not None and np.ndim(tau) == 0 and bool(np.isfinite(tau))
    return PREDICTION_KEYS if finite else UNTHRESHOLDED_PREDICTION_KEYS


def write_scene_predictions(path: str | Path, arrays: dict[str, np.ndarray]) -> Path:
    """Write one scene's bundle, compressed, as the scorers expect to find it.

    The expected key set is derived from the bundle's own ``tau``, so the symmetric
    check below runs in both directions: a bundle with a finite threshold and no
    ``occ`` is refused as missing one, and -- the case that matters -- an ``occ``
    handed in beside a NaN ``tau`` is refused as **unexpected**.  An all-occluded
    array therefore cannot reach disk by any route, not merely by the intended one.
    """

    expected = set(_expected_keys(arrays))
    missing = expected - set(arrays)
    unexpected = set(arrays) - expected
    if missing or unexpected:
        raise ValueError(
            f"prediction bundle key mismatch; missing {sorted(missing)}, "
            f"unexpected {sorted(unexpected)}"
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path
