#!/usr/bin/env python3
"""Multi-scene temporal-tracking trainer, replaying MVTracker's sample stream.

The planner, the training step, the schedule, gradient clipping, checkpoint/resume,
signal handling, the occupancy guard, the scene source and the held-out eval are
all here, so ``--manifest`` trains end to end.  Scenes arrive through
:class:`arc.training.scene_provider.MVTrackerSceneProvider`, which replays each
record against MVTracker's own loader rather than a reimplementation.

``--scene_pool`` trains WITHOUT a manifest: a seeded sampler
(:mod:`arc.training.scene_sampler`) draws scenes, view sets and world transforms
from a packed pool the way MVTracker's own loader would, as in-memory records of
the manifest schema, and hands them to the same planner with the same arguments.
Nothing past the plan differs between the two modes; the records are never
written, and ``plan.json`` / ``run_summary.json`` say which source the run had
(``scene_source``).  The pool is read through ``<pool>/pool_index.json``, built
once on CPU by ``--build_pool_index``, so ``--plan_only`` still opens no scene.
``--extra_pool`` mixes a second pool into that stream -- dump-format clips (4I4's
Syn4D conversion), drawn on ``--extra_pool_weight`` of the steps and served by
:class:`arc.training.scene_provider.DumpClipSceneProvider`; each plan goes to the
provider of the pool it came from.  Without the flag nothing here changes.

``WORLD_SIZE > 1`` (pool mode only) trains one process per GPU under srun, without
a DistributedDataParallel wrapper (:mod:`arc.training.data_parallel` says why).
Every rank draws the same ``WORLD_SIZE``-fold stream and trains every
``WORLD_SIZE``-th plan of it; at every accumulation window's close every rank
averages its gradient with the ranks that executed (:func:`close_window_across_ranks`)
and steps on the same average, so the replicas stay identical -- which a digest
check at the start, at every checkpoint boundary and at the end confirms.  Rank 0
owns every file and every run-level line.  ``WORLD_SIZE`` absent or 1 is the
single-process run, unchanged.

``--query_anchors`` supervises several query anchors per step, as relative
slots into each step's own window; the memory mechanism is the per-anchor
track-head pass behind the encoder/head boundary in ``arc.training.runtime``
(see ``train_step``).

**What "replaying the sample stream" claims, at its honest granularity:** the same
scenes, windows, view sets and step ordering as the run being replayed -- and each
run's own tracks and query points, because the eligible pool is rebuilt from
post-crop visibility and the crop is drawn from an unrecorded global RNG stream.
Measured twice on one scene, two draws shared a fifth of their track ids (jaccard
0.256 and 0.219); of the trajectories they did share, 52.5% also landed on the same
query time, so roughly one supervised query point in five is identical between the
runs.  The comparison that carries the result is the held-out curve at
``--eval_every 500``, not a per-step input diff.

``--plan_only`` works on its own and is worth running before any GPU is
allocated: it walks a real manifest and reports what every step *would* select, so
a manifest whose rows this trainer cannot replay shows up at submit time instead
of twelve hours in.

  python train_temporal_tracking.py --manifest run/manifest.jsonl --plan_only
  python train_temporal_tracking.py --scene_pool /data/pool --num_steps 20000 --plan_only
  python train_temporal_tracking.py --scene_pool /data/pool --extra_pool /data/clips \
      --extra_pool_weight 0.3 --num_steps 20000 --plan_only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from arc.croco.utils.misc import get_rank, get_world_size, is_main_process
from arc.models.arc.arc import Arc
from arc.training.checkpoint import base_weights_identity
from arc.training.data_parallel import (
    DEFAULT_COLLECTIVE_TIMEOUT_MINUTES,
    agree_on_stop,
    average_gradients,
    check_replicas,
    gather_objects,
    join_process_group,
    read_launch_environment,
    reduce_window_totals,
    wait_for_every_rank,
    world_size_from_environment,
)
from arc.training.manifest_plan import (
    SKIP_EXCLUDED_DATA_ROOT,
    ManifestPlanError,
    StepPlan,
    plan_identity,
    plan_manifest,
    select_times,
)
from arc.training.runtime import (
    TIME_EMBEDDING_DIM,
    accumulate_weighted,
    anchor_confidence_counts,
    anchor_sample_counts,
    anchor_tracks,
    anchor_velocity_counts,
    assert_frozen_gradients_absent,
    assert_trainable_gradients_finite,
    assert_trainable_parameter_set,
    autocast_context,
    backward_through_cut,
    build_optimizer,
    confidence_stats,
    cut_features,
    encode_views,
    gradient_norm,
    learning_rates_in_effect,
    move_views_to_cuda,
    tracking_only,
    weighted_anchor_total,
)
from arc.training.dump_clip import CLIP_POOL_KIND
from arc.training.dumped_kubric import check_clip, compute_image_transform
from arc.training.sample_manifest import MANIFEST_VERSION, read_manifest
from arc.training.scene_sampler import (
    DEFAULT_VIEW_COUNT_WEIGHTS,
    EXTRA_POOL,
    KUBRIC_POOL,
    LOADER_CLIP_FRAMES,
    SAMPLER_IDENTITY_SOURCES,
    SCENE_POOL,
    ExtraPool,
    ScenePoolError,
    build_clip_pool_index,
    build_pool_index,
    check_view_count_weights,
    compare_sampler_against_manifest,
    format_view_count_weights,
    parse_view_count_weights,
    list_pool,
    plan_pool,
    read_clip_pool_index,
    read_pool_index,
    sampler_identity,
    shard_plans,
    write_pool_index,
)
from arc.training.scene_archive import scene_view_count
from arc.training.scene_provider import (
    SceneProviderError,
    resolve_anchor_slots,
)
from arc.training.schedule import (
    apply_learning_rate,
    capture_base_learning_rates,
    warmup_cosine_scale,
)
from arc.training.sparse_tracking import (
    ELIGIBILITY_REJECTION_STAGES,
    QUERY_ANCHOR_SOURCES,
    DegenerateAlignmentError,
)
from arc.training.trainer_state import (
    build_trainer_state,
    capture_rng_state,
    read_trainer_settings,
    read_trainer_state,
    restore_rng_state,
    save_atomically,
)

# The committed first-run window: 4 cameras x 12 times at stride 2 = 48
# observations. The budget is a measured memory ceiling -- peak ~= 2.55*N + 9.6
# GiB at HEAD, N = cameras x times, and 48 was measured at 132.2 GiB on an
# H200 -- not a preference, so it is a flag with a default rather than a constant.
# Falling back to 40 gives the 4x10 window at 111.7 GiB and an identical
# embedding contract, since the stride does not move.
DEFAULT_OBSERVATION_BUDGET = 48
DEFAULT_STRIDE = 2
# The time-index embedding's row count. A window may not carry more times than
# the table can index, whatever the budget allows.
DEFAULT_MAX_TIME_INDICES = 32
# How many frames every held-out clip carries, so the held-out window can be
# clamped to it at parse time, with no scene load, exactly as select_times clamps
# a training step to its row's seq_len. Loader configuration rather than scene
# data, and the same fact that bounds every sampled training window, so it is
# imported from the sampler module that cites the loader for it (and says what
# must move with a seq_len override) rather than written here a second time.
DEFAULT_VAL_SEQ_LEN = LOADER_CLIP_FRAMES
# Above this share of unreplayable rows the manifest is damaged rather than
# merely untidy, and training on the remainder would be training on a fraction of
# the recorded stream while every other number looked healthy.
DEFAULT_MAX_UNREPLAYABLE_FRACTION = 0.02
# The committed window sits at 94% of an H200's usable memory, measured over two
# steps. A run is thousands, and a CUDA allocator fragments, so a step's peak is
# checked against this fraction of the device rather than trusted -- the point is
# to die with a step index and a number instead of a bare OOM at step 4000.
DEFAULT_MAX_DEVICE_FRACTION = 0.97
# MVTracker's discount over its unrolled iterations, sequence_loss_3d's own
# default (mvtracker/models/core/losses.py:49): pass i of K is weighted
# gamma ** (K - 1 - i) / K, so at 0.8 and K=4 the final pass carries 0.25 and
# the first 0.128. Inert at --refine_iters 1, where the single weight is
# gamma ** 0 / 1 == 1.0 exactly -- which is also why a pre-flag checkpoint
# resolves to this value on resume (see _RESUME_SETTINGS_ABSENT_DEFAULTS).
DEFAULT_REFINE_GAMMA = 0.8


# Set by the signal handlers, read at the top of each accumulation window. A
# handler that wrote a checkpoint from inside the signal context could land
# mid-backward; setting a flag and checkpointing at a known-safe point cannot.
# The safe point is a window top, not any step: between a window's micro-steps
# the model carries half-accumulated gradients that no checkpoint records, so a
# stop there would silently drop part of a window on resume.
_STOP_REQUESTED: list[str] = []


def _request_stop(signal_number, _frame) -> None:
    _STOP_REQUESTED.append(signal.Signals(signal_number).name)


def install_signal_handlers() -> None:
    """SIGUSR1/SIGTERM ask the loop to checkpoint and exit 0.

    SLURM sends USR1 at T-300s (``#SBATCH --signal=USR1@300``), so the grace
    window is what this has to fit inside: flag now, write at the top of the next
    accumulation window, exit 0 so the requeue is a resume rather than a failure.
    At --grad_accum N the flag can wait up to N-1 micro-steps for that window
    top; at ~19s a micro-step that fits 300s through N=8, but N>=16 needs the
    sbatch's signal lead raised to match.

    Under ``WORLD_SIZE > 1`` every rank installs these, and the flag is agreed
    across ranks at each window top (:func:`agree_on_stop`): one rank receiving
    the signal stops every rank at the same step.
    """

    for number in (signal.SIGUSR1, signal.SIGTERM):
        signal.signal(number, _request_stop)


def stop_requested() -> str | None:
    return _STOP_REQUESTED[0] if _STOP_REQUESTED else None


@dataclass
class StepOutcome:
    """What one optimizer step produced, for the log and `run_summary.json`."""

    step: int
    seq_name: str
    loss: float
    metric_error_m: float
    sample_count: int
    alignment_scale: float
    alignment_residual_m: float
    learning_rates: list[float]
    # Measured once per accumulation window, after the last micro-step's backward
    # and the unscale_; `clipped_total` is the total norm the once-per-window clip
    # saw. None on a row that does not close a window -- at --grad_accum 1 every
    # row closes one, so archived histories are unchanged.
    gradient_norms: dict | None
    # Peak CUDA bytes since the window START: the most memory this optimizer
    # step's whole window needed, which is what the observation-budget fit is
    # built on. A mid-window row carries the running peak so far, and a held-out
    # eval that lands inside a window is folded into the reading, since the
    # counter is only reset at the next window start.
    peak_bytes: int = 0
    confidence: dict | None = None
    eligibility: dict | None = None
    # Supervised samples per seated anchor, in spec order. Length is what the
    # step's window seated -- a property of the step, not the spec, under
    # --adaptive_query_anchors. A zero entry is an anchor that seated and won
    # nothing, which best-fit assignment allows even at one shared anchor time
    # (test_best_fitting_anchor_wins_over_an_earlier_worse_one). None from
    # injected step functions, like `eligibility`.
    anchor_sample_counts: list[int] | None = None
    # The step's unweighted per-term values, share-combined across its anchors
    # -- all but `point`, the reconstruction term, which is one value per step:
    # what says whether the chosen weights actually balance the terms, since
    # position and confidence differ by orders of magnitude at their natural
    # scales. Unweighted so runs at different weights stay comparable, which is
    # the same contract compose_tracking_loss's own breakdown keeps. None on a
    # position-only step -- there is nothing to break down.
    loss_breakdown: dict | None = None
    # The alpha this step's confidence term actually used. Resolved once for the
    # whole run, so after the first executed step this repeats; reported per step
    # anyway, because a history file whose alpha is only in the checkpoint cannot
    # be read on its own.
    confidence_alpha: float | None = None
    # Samples the confidence term dropped as non-finite, by cause, summed over the
    # step's anchors. Non-fatal by design -- `expp1` is 1+exp(x), which overflows
    # to inf in the head's float32 above a logit of about 88.7, a property of the
    # released head -- but it is also the only thing that says the per-anchor
    # confidence shares have stopped matching the mask the loss reduced over,
    # since those shares cannot see either prediction-finiteness or
    # confidence-finiteness. None when the term is off.
    # Under --refine_iters K > 1 this is the FINAL pass's count, like every
    # other reported figure: every pass backwards the term, but drops on passes
    # 0..K-2 are not reported anywhere. At K=1 the only pass is the final one.
    confidence_dropped: dict | None = None
    # Velocity-term pair samples per seated anchor, in spec order -- the same
    # shape as anchor_sample_counts and the same derivation, over pairs rather
    # than slots. None when --velocity_weight is 0, which is what distinguishes
    # "the term was off" from a summed 0, i.e. "the term was on and this step's
    # window offered it no pair". The latter is normal on a narrow window and is
    # what run_summary's velocity_term_totals counts.
    anchor_velocity_counts: list[int] | None = None
    # Position Huber per refinement pass, in pass order, share-combined
    # across the step's anchors exactly like `loss` -- same calls, same anchor
    # order -- so its last entry equals `loss` bit for bit. None at
    # --refine_iters 1, like loss_breakdown on a position-only step: a
    # one-pass row carries null here. This is the instrument that says
    # whether pass k+1 came in below pass k, readable from step 1 of any
    # trainer run on real data.
    iteration_losses: list[float] | None = None


def compact_eligibility(eligibility: dict) -> dict:
    """The subset of an eligibility report worth carrying per step and per scene.

    Exactly what :attr:`StepOutcome.eligibility` documents. Shared between the
    step's record and both skip records -- the eval's ``skipped_scenes`` and the
    loop's ``unsupervisable_steps`` -- so they cannot drift into reporting
    different things under the name "the eligibility split".
    """

    return {
        "total_query_count": eligibility["total_query_count"],
        "eligible_query_count": eligibility["eligible_query_count"],
        "rejected": dict(eligibility["rejected"]),
    }


def scene_skip_cause(error: Exception) -> str:
    """Bucket a scene-load failure, so a tally says *what* is wrong.

    The causes have different remedies -- a missing scene usually means the wrong
    ``data_root``, a small pool means a degenerate scene -- so a single "failed"
    count would report the symptom of a broken run and a healthy one identically.
    """

    text = str(error)
    if "is not in the pool" in text:
        return "scene_absent"
    if "eligible tracks" in text:
        return "pool_too_small"
    return "other"


class UnsupervisableSceneError(RuntimeError):
    """A scene that LOADED but that no seated anchor can supervise in its window.

    Raised by ``train_step`` before any backward and absorbed by
    ``run_training``'s skip policy under its own bound,
    ``--max_unsupervisable_fraction``. Deliberately not a SceneProviderError:
    that one means the scene did not load (a data-root fault, tallied by cause,
    bounded by a consecutive rule). This one is an anchor spec reaching nothing
    -- a different tally, a different remedy, a fraction bound only. And no
    longer a bare RuntimeError: the plan is deterministic, so a resume landed on
    the same step and died again, and one such step cost the whole run.
    ``reason`` is what the step's skip record names, one per subclass.
    """

    reason = "no_supervised_sample"

    def __init__(self, message: str, *, scene: str, eligibility: dict):
        super().__init__(message)
        self.scene = scene
        self.eligibility = eligibility


class UnalignableSceneError(UnsupervisableSceneError):
    """A scene whose reconstruction the primary anchor's Sim(3) cannot be fitted to.

    Raised by ``train_step`` when fit_scene_sim3 refuses the step's own
    prediction (DegenerateAlignmentError: too few usable point pairs, collinear
    ones, no finite depth confidence) -- after the forward, before any
    backward, so no gradient has accumulated and nothing needs undoing. Skipped
    and counted like its parent, under the same bound, for the same reason: the
    plan is deterministic, so a fatal raise would end every resume at the same
    step.
    """

    reason = "degenerate_alignment"


def check_scene_skip_rate(
    skips,
    *,
    attempted: int,
    consecutive: int,
    max_fraction: float,
    max_consecutive: int,
    min_attempts: int = 50,
    pool: str | None = None,
) -> None:
    """Abort when scene loads fail systematically, with the tally.

    Skipping is right for one degenerate scene in thousands and wrong for a
    broken ``--data_root``: without a limit, a wrong root produces a run that
    advances its counter for two days, records no gradients and writes a summary
    that reads as complete. That is the failure this guards, and it is the exact
    shape an inherited ``max_videos=30`` cap took before it was fixed.

    **Two rules, because one does not cover both ends of a run.** A *fraction*
    is meaningless early -- one skip in the first two steps is 50% -- so it only
    applies once ``min_attempts`` steps have been tried. A run of *consecutive*
    failures needs no denominator and is what a broken root actually looks like,
    so it catches the same fault within a few steps instead of fifty.

    ``pool`` names the pool when the counts are one pool's of a mixed run: the
    loop applies both rules to each pool's own draws as well as to the run, so
    a broken pool drawn on a small share of the steps cannot hide under the
    other's successes.
    """

    total = sum(skips.values())
    causes = dict(sorted(skips.items()))
    where = "" if pool is None else f"{pool}: "
    if consecutive >= max_consecutive:
        raise RuntimeError(
            f"{where}{consecutive} consecutive steps could not load their scene "
            f"(--max_consecutive_scene_skips {max_consecutive}); causes: {causes}. "
            "A run of failures back to back is a broken data root, not bad luck"
        )
    if attempted < min_attempts or not total:
        return
    fraction = total / attempted
    if fraction <= max_fraction:
        return
    raise RuntimeError(
        f"{where}{total} of {attempted} steps could not load their scene "
        f"({fraction:.1%} > --max_scene_skip_fraction {max_fraction:.1%}); "
        f"causes: {causes}. This is a broken data root or an over-restricted "
        "pool, not a few bad scenes"
    )


def check_unsupervisable_rate(
    reasons: Counter,
    *,
    attempted: int,
    max_fraction: float,
    min_attempts: int = 50,
    pool: str | None = None,
) -> None:
    """Abort when too many attempted steps loaded a scene nothing could supervise.

    ``reasons`` counts the skipped steps by their UnsupervisableSceneError
    reason, so the abort names the split and the remedy of each cause present.

    The training-time twin of the plan-time ``--max_unreplayable_fraction`` and
    of :func:`check_scene_skip_rate`'s fraction rule, with the same floor: below
    ``min_attempts`` the ratio is noise, and without the floor the first such
    step among the first 49 would abort at 1/1 -- today's fatality back again.
    Over steps ATTEMPTED in this invocation, not planned, so a resumed segment
    reads its own rate. No consecutive rule: that rule is what a broken data
    root looks like, and a broken root cannot produce this error, because every
    scene counted here loaded.  ``pool`` names the pool when the counts are one
    pool's of a mixed run, as for :func:`check_scene_skip_rate`.
    """

    skipped = sum(reasons.values())
    if attempted < min_attempts or not skipped:
        return
    fraction = skipped / attempted
    if fraction <= max_fraction:
        return
    where = "" if pool is None else f"{pool}: "
    remedies = {
        UnsupervisableSceneError.reason: (
            "an anchor spec that does not fit the stream: anchoring at another "
            "time reaches queries that do not start at the window's first frame; "
            "anchoring in another camera reaches queries occluded in the first"
        ),
        UnalignableSceneError.reason: (
            "a reconstruction the Sim(3) cannot be fitted to on that many scenes: "
            "a broken model or broken ground-truth depth"
        ),
    }
    causes = "; ".join(
        f"{count} {reason}, {remedies[reason]}"
        for reason, count in sorted(reasons.items())
        if count
    )
    raise RuntimeError(
        f"{where}{skipped} of {attempted} steps loaded a scene they could not "
        f"supervise ({fraction:.1%} > --max_unsupervisable_fraction "
        f"{max_fraction:.1%}). This is not a few bad scenes: {causes}"
    )


def cuda_scene_provider(provider):
    """Wrap a scene provider so loaded scenes arrive on the GPU.

    **The move has to happen inside the loader, and that is forced rather than
    chosen.** :meth:`SceneCache.fingerprint` records ``id(...)`` and the device of
    each view's ``img``, while ``move_views_to_cuda`` *rebinds* ``view["img"]`` to
    a new tensor on a new device. Moving a scene that came *out* of the cache
    therefore trips the mutation guard on the next hit. ``SceneCache.get`` loads
    and only then fingerprints, so a provider that returns an already-moved scene
    is consistent with itself.

    **Only the views move.** ``build_anchor_correspondences`` runs every step and
    takes ``.cpu().numpy()`` of trajectories, visibility, intrinsics, extrinsics
    and a depth slice per anchor; moving the whole scene would turn that into a
    per-step round trip. The loss path already handles the split -- it takes its
    device from the predictions and moves what it needs.
    """

    def load(plan):
        scene = provider(plan)
        if torch.cuda.is_available():
            move_views_to_cuda(scene.views)
        return scene

    return load


class SceneCache:
    """One scene, keyed on the whole window it was built for.

    Keying on the scene *name* alone would be wrong: cameras, times and anchors
    all vary per step, and the correspondences are derived from them, so two
    steps on the same scene with different windows need different objects. The
    key is therefore everything ``build_scene`` consumed, plus the world
    transform the provider applies to the sample before ``build_scene`` sees it.
    The anchor *spec* is deliberately absent from it: the slots are
    run-constant (validated and canonicalized before the loop starts), so each
    step's absolute anchors are a pure function of the spec and the keyed
    window, and adding them would only re-encode the key.

    Size one, and the previous entry is dropped *before* the next load starts —
    with the caller's own reference cleared first, or the loop's local keeps the
    old scene alive across the load and two are resident at the peak.

    **A hit returns the identical object, so a step that mutates a scene in place
    would silently change what the next step trains on.** That is the whole risk
    of caching here, and it is guarded rather than assumed: a fingerprint of the
    mutable per-view state is taken when a scene is stored and re-checked on every
    hit, so a mutating step fails loudly at the next visit instead of quietly
    making a cache hit differ from a reload. Returning a defensive copy instead
    would cost the transfer the cache exists to avoid, and repairing the damage
    silently would be worse than reporting it.
    """

    def __init__(self, loader, size: int = 1):
        if size < 1:
            raise ValueError(f"cache size must be at least 1, got {size}")
        self._loader = loader
        self._size = size
        self._entries: dict[tuple, object] = {}
        self._fingerprints: dict[tuple, tuple] = {}
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(plan: StepPlan) -> tuple:
        # The transform is in the key because the provider applies it to the
        # sample before the window is built: two steps on the same scene,
        # cameras and times under different transforms are different scenes,
        # and without it the second step trained on the first step's geometry.
        # Falsy (None or {}) reads as "no transform", exactly as
        # apply_recorded_scene_transform reads it.
        transform = plan.scene_transform
        return (
            plan.data_root,
            plan.seq_name,
            plan.cameras,
            plan.times,
            None if not transform else tuple(sorted(transform.items())),
        )

    @staticmethod
    def fingerprint(scene) -> tuple:
        """The mutable per-view state a step could plausibly rebind or write.

        Deliberately cheap: identities and shapes of the big tensors (the image
        and, when the run attaches it, the depth-input map), values of the tiny
        index tensors and the 11-entry camera vector. It catches a rebind
        (``view[k] = ...``) and a write to the small tensors, which is the class
        of mutation the step loop can actually perform, without touching a
        pixel.
        """

        state = []
        for view in getattr(scene, "views", []) or []:
            entry = []
            for name in ("img", "depth_map", "time_index", "track_query_idx", "camera_vector"):
                value = view.get(name) if hasattr(view, "get") else None
                if value is None:
                    entry.append(None)
                elif name in ("img", "depth_map"):
                    entry.append((id(value), tuple(value.shape), str(value.device)))
                else:
                    entry.append(tuple(value.reshape(-1).tolist()))
            state.append(tuple(entry))
        return tuple(state)

    def get(self, plan: StepPlan):
        key = self.key(plan)
        cached = self._entries.get(key)
        if cached is not None:
            current = self.fingerprint(cached)
            if current != self._fingerprints[key]:
                raise RuntimeError(
                    f"the cached scene for {plan.seq_name!r} was mutated in place "
                    "since it was stored, so this cache hit would train on "
                    "different content than a reload. A step must not rebind or "
                    "write the scene's view tensors; give it its own shallow "
                    "copies (as the index-reversal probe does) instead."
                )
            self.hits += 1
            return cached
        self.misses += 1
        while len(self._entries) >= self._size:
            # Oldest first: popitem() would take the newest, which at size > 1
            # evicts the entry most likely to be wanted next.
            evicted = next(iter(self._entries))
            self._entries.pop(evicted)
            self._fingerprints.pop(evicted, None)
        scene = self._loader(plan)
        self._entries[key] = scene
        self._fingerprints[key] = self.fingerprint(scene)
        return scene


def finish_window(*, model, optimizer, scaler, grad_clip: float) -> dict:
    """Close an accumulation window: unscale, guard, clip ONCE, step, update.

    Split out of train_step so the clip is structurally once per window: the
    gradients here are the window's accumulated mean, and clipping any earlier
    -- per micro-step, before the average -- would bound each draw instead of
    the update, silently optimizing a different objective than the flags claim.
    The zero-norm guards judge the same summed gradient, so they run here too:
    mid-window there is nothing final to judge. Called by train_step on its
    window_end micro-step, and by run_training directly when a window's closing
    micro-step lost its scene to a skip. Under ``WORLD_SIZE > 1`` it is called by
    :func:`close_window_across_ranks` instead, on every rank, on the gradient
    averaged across ranks -- so the guards, the clip and the step see the same
    numbers everywhere and the replicas stay identical.
    """

    scaler.unscale_(optimizer)
    assert_trainable_gradients_finite(model)
    norms = {
        "time_embedding": gradient_norm(
            model.backbone.pretrained.time_index_embedding.parameters()
        ),
        "motion_decoder": gradient_norm(model.motion_decoder.parameters()),
        "track_head": gradient_norm(model.track_head.parameters()),
    }
    if norms["time_embedding"] == 0:
        raise RuntimeError("Temporal embedding gradient norm is zero")
    if norms["motion_decoder"] == 0 or norms["track_head"] == 0:
        raise RuntimeError("MotionDecoder or track-head gradient norm is zero")
    # The reconstruction heads' share of the window's gradient, only when they
    # train (the geometry presets): the clip below bounds the TOTAL norm, so a
    # large point-term gradient scales the track gradients down, and this is
    # the number that shows it beside clipped_total. Report-only, and taken
    # before the clip like the three above; a disconnected head is already
    # refused by assert_trainable_gradients_finite as a missing gradient.
    reconstruction_parameters = [
        parameter
        for module in (model.head, model.cam_dec)
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    if reconstruction_parameters:
        norms["reconstruction"] = gradient_norm(reconstruction_parameters)
    # Clip after unscale_ and before step, or the threshold is applied to scaled
    # gradients and means nothing.
    norms["clipped_total"] = float(
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], grad_clip
        ).item()
    )
    assert_frozen_gradients_absent(model)
    scaler.step(optimizer)
    scaler.update()
    return norms


@dataclass(frozen=True)
class WindowClose:
    """What one window's close across ranks did, the same on every rank."""

    # Ranks that executed at least one micro-step of the window: the average's
    # divisor, and 0 when no rank stepped.
    executed_ranks: int
    # The window's `loss` mean over every executed micro-step on every rank, for
    # rank 0's step= line. None when no rank executed.
    loss_mean: float | None
    # finish_window's report on the averaged gradient. None when no rank stepped.
    norms: dict | None


def close_window_across_ranks(
    *,
    model,
    optimizer,
    scaler,
    grad_clip: float,
    executed_steps: int,
    loss_sum: float,
    finish_window_fn,
) -> WindowClose:
    """Close an accumulation window on every rank: one average, one step.

    Entered by EVERY rank at every window end -- also by a rank that executed
    nothing in the window, which today's single-process loop would close with no
    call at all and which would here leave the others waiting in the all-reduce.
    In order:

    1. A rank that executed checks its LOCAL gradients for a missing or
       non-finite entry. This has to come first: the zero fill below gives every
       parameter a gradient, so after it a disconnected parameter would pass
       finish_window's own check unseen.
    2. One SUM over [executed at all, loss sum, executed micro-steps].
    3. No rank executed: nothing steps, anywhere -- the all-skipped window of a
       single-process run, run-sized.
    4. Otherwise the gradient average (zero fill on a rank that contributed
       nothing, bucketed SUM, divide by the executing ranks), then
       ``finish_window_fn`` on it -- unscale, guards, norms, the one clip, the
       step -- the same arithmetic on the same numbers on every rank.

    A rank that skipped only some micro-steps of the window still divides by the
    window's ``accum_steps`` on its own side, exactly as a single-process window
    with a skip does; only a rank with nothing at all drops out of the divisor.
    """

    if executed_steps:
        assert_trainable_gradients_finite(model)
    totals = reduce_window_totals(executed_steps=executed_steps, loss_sum=loss_sum)
    if not totals.executed_ranks:
        return WindowClose(executed_ranks=0, loss_mean=None, norms=None)
    average_gradients(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        contributed=bool(executed_steps),
        executed_ranks=totals.executed_ranks,
    )
    norms = finish_window_fn(
        model=model, optimizer=optimizer, scaler=scaler, grad_clip=grad_clip
    )
    return WindowClose(
        executed_ranks=totals.executed_ranks,
        loss_mean=totals.loss_sum / totals.executed_steps,
        norms=norms,
    )


def train_step(
    *,
    model,
    scene,
    plan: StepPlan,
    optimizer,
    scaler,
    precision: str,
    huber_delta_m: float,
    grad_clip: float,
    confidence_weight: float,
    confidence_alpha: float | None,
    sync_weight: float,
    velocity_weight: float,
    point_weight: float,
    learning_rates: list[float],
    step: int,
    accum_steps: int,
    window_start: bool,
    window_end: bool,
    merge_synchronized_slots: bool = False,
    refine_iters: int = 1,
    refine_gamma: float = DEFAULT_REFINE_GAMMA,
    query_anchor_source: str = "predicted",
) -> StepOutcome:
    """One micro-step over one scene, with every guard in ``arc.training.runtime``.

    Reuses the existing machinery unchanged — this adds nothing to
    ``arc/training``'s semantics. There is no within-scene split: `ef8bcff`
    deleted it, so every eligible correspondence is supervised.

    Under ``--grad_accum`` this is one micro-step of an ``accum_steps``-wide
    accumulation window: the forward/backward half runs on every call, with the
    backwarded scalar weighted by ``1/accum_steps`` so the window's summed
    gradient is the mean over its draws; ``window_start`` (the window's first
    *executed* micro-step) gates the zero_grad and the peak-counter reset, and
    ``window_end`` gates :func:`finish_window` — unscale, guards, ONE clip, and
    the optimizer step. Clipping must not run per micro-step: clipping each draw
    before the average silently optimizes a different objective than the flags
    claim. At ``accum_steps=1`` every call is a whole window and the step is
    bit-identical to the pre-accumulation one. Under ``WORLD_SIZE > 1`` the loop
    passes ``window_end=False`` on every call and closes each window itself
    (:func:`close_window_across_ranks`), because a step on this rank's local
    gradient alone would be a different update on every rank.

    Several anchors are supervised one track-head pass at a time: the encoder and
    the reconstruction run once, each anchor's track-head pass backwards
    immediately onto a detached cut of the backbone taps, and the summed cut
    gradients flow through the encoder exactly once afterwards
    (:func:`arc.training.runtime.cut_features` — the chain rule makes that
    identical to one combined backward, while only one track-head graph is ever
    alive; the marginal anchor was measured at a flat ~2.3 GiB where a widened
    Q axis would not fit the card). At a single active anchor the cut is
    bypassed -- at ``--refine_iters 1`` and ``--point_weight 0``; see below --
    and the step runs the exact pre-multi-anchor graph: ``Arc._forward`` is
    encode → reconstruct → per-query track with no other glue, so the
    decomposition changes no kernel and no number.

    Under ``--refine_iters K > 1`` each anchor's head pass is unrolled K times
    on the same encoder taps. Pass k conditions the query patch tokens on pass
    k-1's displacement field, DETACHED (:class:`RefinementInput`; a zero field
    on pass 0), plus a nearest-neighbour read into the model's own predicted
    cloud, built once per step from the same ``predicted_pointmaps`` the Sim(3)
    fit and the anchor gather consume. Correspondences, anchors and the Sim(3)
    are built once before any head pass and shared by every pass, so the K
    losses differ only by the field scored. Every pass is scored by the same
    :func:`sparse_tracking_loss` and backwarded on its own, weighted by
    :func:`refinement_iteration_weights` -- MVTracker's ``gamma ** (K-1-k) / K``
    -- so later passes weigh more and each is trained to improve on the last.
    Every term of a pass (position, and confidence, sync, velocity when on) is
    discounted alike: MVTracker predicts visibility once from its final
    features, but here confidence is a channel of the same head output, so it
    is supervised per pass under the same discount. Backwarding per pass is
    what bounds retention to one head graph, exactly as backwarding per anchor
    does; detaching the carry alone would not, since pass k's graph would stay
    alive until the final pass's backward. It is also why the cut is taken at
    K > 1 even at one anchor: pass k's backward frees the encoder graph pass
    k+1 would otherwise need. ``loss`` and every share-combined figure --
    ``confidence_dropped`` included -- are the FINAL pass's, so their meaning
    is unchanged at any K; ``iteration_losses`` carries all K. At K=1 the
    single weight is exactly 1.0 and the loop body is today's, statement for
    statement.

    ``query_anchor_source`` picks the query anchor every pass's loss composes
    the displacement field on (:func:`gather_query_anchor_points`):
    ``"predicted"``, the model's own reconstruction -- today's step exactly --
    or one of the two ground-truth readings, in the stored frame, which
    :func:`compose_predicted_metric` composes without a second model-to-world
    transform. It is gathered once, detached, from the scene-level
    correspondences before any head pass, like the Sim(3), so every anchor and
    every pass is scored against the same points and no gradient reaches the
    reconstruction through it. Only the loss's composition moves: the refiner
    at K > 1 still reads the model's own cloud and carried field.

    ``point_weight`` adds the point term (:func:`reconstruction_point_loss`):
    every slot's predicted depth unprojected through its predicted camera,
    mapped into the stored world through this step's detached Sim(3), against
    the ground-truth points. It is the one loss that reaches the
    reconstruction heads, which train under the geometry freeze preset. The
    reconstruction then reads the cut leaves -- so the cut is taken even at
    one anchor, for the reason K > 1 takes it -- and the term is backwarded
    once, before the first head pass: its gradient lands on DualDPT,
    CameraDec and the cut, every anchor's joins it there, and
    ``backward_through_cut`` pushes the sum through the encoder once, which
    the chain rule makes one backward of the weighted sum. Backwarding it
    first frees the depth path's graph before any head graph allocates. 0
    builds nothing: today's step exactly.
    """

    from arc.models.arc.heads.motiondecoder import RefinementInput, patch_centre_points
    from arc.models.arc.utils.transform import predicted_pointmaps
    from arc.training import (
        build_anchor_correspondences,
        camera_major_layout,
        fit_scene_sim3,
        gather_query_anchor_points,
        reconstruction_point_loss,
        refinement_iteration_weights,
        sparse_tracking_loss,
    )

    model.train()
    model.head.eval()
    model.cam_dec.eval()
    if window_start:
        optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    # Applied to every backwarded scalar, unconditionally: at accum_steps=1 the
    # factor is exactly 1.0, and IEEE754 multiplication by 1.0 is bit-exact
    # forward and backward, so the default path stays bit-identical without an
    # `if` that would fork the arithmetic in two. The LOSS is scaled, not the
    # grads — under an enabled 16-mixed scaler that is the one correct place,
    # since the scaler's own factor is constant across the window (`update()`
    # only runs at the boundary, inside finish_window).
    window_scale = 1.0 / accum_steps
    # One weight per refinement pass, MVTracker's discount: later passes weigh
    # more so each is trained to improve on the last. At --refine_iters 1 this
    # is exactly (1.0,), and the backward below multiplies by it
    # unconditionally on the same bit-exactness argument as window_scale.
    # Resolved here, before the encoder runs, so a bad count or gamma raises
    # with no GPU work behind it (the helper refuses bool, K < 1 and a gamma
    # outside (0, 1]; _validate_args already refused them by flag name).
    iteration_weights = refinement_iteration_weights(refine_iters, refine_gamma)

    correspondences, eligibility = build_anchor_correspondences(scene)
    # ONE layout proof per step; every V/T-dependent reduction below -- the
    # three count helpers, the loss's target reduction, the shape check --
    # rides on this single assert instead of re-assuming the grid.
    views_per_time = 1
    merged_time_count = None
    if merge_synchronized_slots:
        views_per_time, merged_time_count = camera_major_layout(scene)
    anchor_count = len(scene.anchor_observation_slots)
    per_anchor_correspondences = [
        correspondences.select_query_slot(anchor_index)
        for anchor_index in range(anchor_count)
    ]
    per_anchor_rows = [
        correspondences.anchor_rows(anchor_index)
        for anchor_index in range(anchor_count)
    ]
    sample_counts = anchor_sample_counts(
        scene,
        correspondences,
        anchor_count,
        merge_synchronized_slots=merge_synchronized_slots,
    )
    total_samples = sum(sample_counts)
    if total_samples == 0:
        # Raised before any GPU work, and typed so run_training skips and
        # counts it under its own bound (--max_unsupervisable_fraction) rather
        # than dying on it: the plan is deterministic, so a fatal raise here
        # used to kill every resume at the same step. Still not a
        # SceneProviderError -- this scene loaded, so it must feed neither the
        # load tally nor the consecutive-load rule. Nothing above this line
        # needs undoing on the skip: the mode switches and the window-start
        # zero_grad/peak reset are exactly what the next executed micro-step
        # repeats, since a skipped step does not advance window_executed.
        raise UnsupervisableSceneError(
            "No anchor contributes a supervised sample, so there is nothing to "
            "train on. The eligibility split says why: of "
            f"{eligibility['total_query_count']} queries, rejected="
            f"{eligibility['rejected']}. Anchoring at another time reaches "
            "queries that do not start at the window's first frame; anchoring "
            "in another camera reaches queries occluded in the first.",
            scene=plan.seq_name,
            eligibility=compact_eligibility(eligibility),
        )
    anchor_weights = [count / total_samples for count in sample_counts]
    # The anchors this step runs, with their shares. A seated anchor with no
    # supervised sample contributes no gradient, so it is out of the loop, the
    # shares and the cut decision. Never empty: total_samples == 0 raised above.
    active_anchors = [
        (index, weight) for index, weight in enumerate(anchor_weights) if weight > 0
    ]
    # The confidence term reduces over a different (larger) set than the position
    # term -- it deliberately does not mask on visibility -- so it needs its own
    # shares; see anchor_confidence_counts. Computed from the scene alone, like
    # sample_counts, so this costs no forward and cannot drift from the mask the
    # loss applies. Skipped entirely when the term is off, so a position-only
    # step does exactly the work it did before.
    if confidence_weight > 0:
        confidence_counts = anchor_confidence_counts(
            scene,
            correspondences,
            anchor_count,
            merge_synchronized_slots=merge_synchronized_slots,
        )
        total_confidence = sum(confidence_counts)
        confidence_shares = [
            count / total_confidence if total_confidence else 0.0
            for count in confidence_counts
        ]
    else:
        confidence_shares = [0.0] * anchor_count
    # The velocity term reduces over PAIRS of slots, so its denominator is
    # neither of the two above: a correspondence contributes a pair only where
    # both endpoints pass the visibility mask. Same scene-only derivation, same
    # weight>0 gate -- which is load-bearing beyond cost here, since the CUDA
    # peak counter was reset above and an unconditional pass would move
    # `peak_bytes` on a position-only step.
    if velocity_weight > 0:
        velocity_counts = anchor_velocity_counts(
            scene,
            correspondences,
            anchor_count,
            merge_synchronized_slots=merge_synchronized_slots,
        )
        total_velocity = sum(velocity_counts)
        velocity_shares = [
            count / total_velocity if total_velocity else 0.0
            for count in velocity_counts
        ]
    else:
        velocity_counts = None
        velocity_shares = [0.0] * anchor_count

    with autocast_context(precision):
        images, feats = encode_views(model, scene.views)
        # The cut is decided before the reconstruction runs, because the
        # reconstruction reads whichever taps it is handed.
        if len(active_anchors) == 1 and refine_iters == 1 and point_weight == 0.0:
            # One anchor needs no cut: its backward is the only one and runs
            # straight through the encoder, exactly the pre-multi-anchor graph.
            # The cut is not free — it holds an accumulated .grad on every
            # backbone tap for the whole step — and the committed window was
            # sized against the memory ceiling without one.
            #
            # Any --refine_iters above 1 needs the cut even at one anchor: pass
            # k's backward frees the encoder graph pass k+1 would need, and a
            # second head backward onto freed taps is autograd's "backward
            # through the graph a second time" error. The cut's detached
            # leaves are what let every pass backward onto the same taps.
            #
            # So does the point term, for the same reason: its backward and the
            # anchor's both reach the taps. With the cut, the reconstruction
            # reads the leaves, so the term's gradient joins every anchor's
            # there and crosses the encoder once. At --refine_iters 1 and
            # --point_weight 0 this condition is today's exactly.
            cut_feats, cut_pairs = feats, []
        else:
            cut_feats, cut_pairs = cut_features(feats)
        # The leaves whenever a cut is taken. Under every preset but the
        # geometry one the reconstruction runs under no_grad, and the leaves
        # hold the taps' own storage, so it reads the same values either way.
        recon = model.reconstruct(cut_feats, images)
        try:
            alignment, alignment_report = fit_scene_sim3(recon, scene)
        except DegenerateAlignmentError as error:
            raise UnalignableSceneError(
                f"The step's reconstruction cannot be aligned to the scene: {error}",
                scene=plan.seq_name,
                eligibility=compact_eligibility(eligibility),
            ) from error
        # Gathered ONCE from the scene-level correspondences; each anchor's
        # slice stays aligned with its rebased set via the row mask. A rebased
        # set must never reach gather_query_anchor_points itself — its
        # query_slots are renumbered to 0 and would silently gather anchor 0's
        # pointmaps for every anchor.
        anchors, anchor_frame = gather_query_anchor_points(
            recon, scene, correspondences, source=query_anchor_source
        )
        # The refiner's cloud: one patch-centre point per slot and patch of the
        # model's OWN reconstruction, read once per step because every anchor
        # and every pass reads the same cloud (reconstruct ran once, above).
        # predicted_pointmaps is the unprojection the Sim(3) fit above already
        # consumes, as does the anchor gather at the predicted source -- it
        # runs under no_grad in fp32 itself, so this line is safe inside the
        # autocast block -- and so the cloud the refiner reads into is the
        # gauge the displacement field lives in; the point term below runs the
        # same unprojection with its graph kept, never a second formula. That
        # holds under every --query_anchor_source: a
        # ground-truth source moves only the point the loss composes the field
        # on, never what the refiner reads. None at --refine_iters 1: nothing
        # reads it, and building it would move peak_bytes on the flag-off step,
        # the same reason the velocity counts are gated on their weight.
        key_xyz = (
            None
            if refine_iters == 1
            else patch_centre_points(predicted_pointmaps(recon), model.PATCH_SIZE)
        )

    # The point term, once per step and before the first head pass. Its
    # gradient lands on DualDPT, CameraDec and the cut, where every anchor's
    # joins it for the one backward_through_cut, and backwarding it here frees
    # the depth and camera paths' graph before any head graph allocates: DualDPT
    # records none for its frozen ray branch. Weighted by the term's weight and
    # the window scale only: it is the step's term, not an anchor's or a pass's.
    # None at --point_weight 0, where nothing is built.
    step_point_loss = None
    if point_weight > 0.0:
        point_loss = reconstruction_point_loss(
            recon, scene, alignment, huber_delta_m=huber_delta_m
        )
        scaler.scale(point_loss * point_weight * window_scale).backward()
        step_point_loss = float(point_loss.detach().item())
        del point_loss
    # Nothing reads the reconstruction past this point: its readers are the
    # Sim(3) fit, the anchor gather, the refiner's cloud and the point term,
    # all above. Dropped here rather than after backward_through_cut, where
    # every head pass and the encoder's backward would run beside it. Under
    # every preset it holds its values, about 5.3 MiB per observation at
    # 378 x 504, most of them the ray branch's four levels. Under the geometry
    # preset it also holds depth_conf's graph: no loss reads the channel, so the
    # point backward never ran its own exp node, which saves one fp32 map per
    # observation (about 35 MiB at 48).
    del recon

    stats = None
    step_loss = None
    step_metric_error = None
    step_sync_loss = None
    step_velocity_loss = None
    step_confidence_loss = None
    # Summed over the step's anchors, by cause. anchor_confidence_counts is exact
    # only while nothing goes non-finite -- the two predicates it cannot see are
    # prediction- and confidence-finiteness -- so a nonzero total here is the one
    # signal that the shares above have stopped matching the mask the loss used.
    step_confidence_dropped = None
    # Alpha must not move underneath the optimizer, so it is resolved once and
    # then reused: by every later anchor of this step, and -- through the
    # outcome, which run_training pins -- by every later step of the run. None
    # here only on the first executed step of an --confidence_alpha auto run.
    step_alpha = confidence_alpha
    # Bound before the loop rather than inside it: the refinement carry's zero
    # field needs the output row count before the first head pass has returned
    # one, and the shape check below compares against the same value. Pure
    # Python over names already bound, so the flag-off step computes exactly
    # what it did. R is the merged time count under the merge, else S.
    expected_observation_axis = (
        merged_time_count if merge_synchronized_slots else scene.num_observations
    )
    height, width = images.shape[-2:]
    # Position Huber per refinement pass, share-combined across anchors exactly
    # like step_loss below. None altogether at --refine_iters 1 (like
    # loss_breakdown on a position-only step); at K > 1 a list of None that
    # every active anchor fills at every pass, so no entry is None once the
    # loop ends.
    step_iteration_losses = None if refine_iters == 1 else [None] * refine_iters
    for anchor_index, anchor_weight in active_anchors:
        # The refinement carry: the previous pass's field, detached. None on
        # pass 0, where the refiner reads a zero field. Detaching makes each
        # pass's graph end at its own head pass; the per-pass backward below
        # is what frees that graph before the next pass allocates.
        previous_field = None
        for iteration, iteration_weight in enumerate(iteration_weights):
            final_iteration = iteration == refine_iters - 1
            with autocast_context(precision):
                # Branched so the flag-off call keeps its exact spelling:
                # injected fakes bind today's anchor_tracks surface, which
                # has no `refinement` keyword.
                if refine_iters == 1:
                    raw = anchor_tracks(
                        model,
                        cut_feats,
                        images,
                        scene,
                        anchor_index,
                        views_per_time=views_per_time,
                        merge=merge_synchronized_slots,
                    )
                else:
                    # The zero field is fp32 on the images' device, the dtype
                    # the track head returns (its autocast region is fp32),
                    # so pass 0 and pass k hand the refiner one dtype. The
                    # anchor's own patch centres are the query anchor's slot
                    # of the cloud -- the S-grid slot index, the same one
                    # anchor_tracks passes as track_query_idx.
                    refinement = RefinementInput(
                        previous_field=(
                            torch.zeros(
                                (1, expected_observation_axis, height, width, 3),
                                device=images.device,
                                dtype=torch.float32,
                            )
                            if previous_field is None
                            else previous_field
                        ),
                        anchor_xyz=key_xyz[
                            :, scene.anchor_observation_slots[anchor_index]
                        ],
                        key_xyz=key_xyz,
                    )
                    raw = anchor_tracks(
                        model,
                        cut_feats,
                        images,
                        scene,
                        anchor_index,
                        views_per_time=views_per_time,
                        merge=merge_synchronized_slots,
                        refinement=refinement,
                    )
                    # The dataclass is a second holder of the carry (its
                    # previous_field IS the tensor `previous_field` names), so
                    # dropping the local after the loop would not free it:
                    # on the final pass this name would keep pass K-2's field
                    # -- (1, R, H, W, 3) fp32, about 209 MiB at R=96 -- alive
                    # through backward_through_cut and finish_window.
                    # Released here, once the call has consumed it; the
                    # autograd graph of `raw` holds the field until this
                    # pass's backward, and `del raw` below ends that.
                    del refinement
                if raw["track_multi"].shape[2] != expected_observation_axis:
                    raise RuntimeError(
                        "Output observation axis does not match the scene's inputs"
                        + (
                            " (merged: one slot per time index expected)"
                            if merge_synchronized_slots
                            else ""
                        )
                    )
                if stats is None and final_iteration:
                    # The step's first anchor, not necessarily anchor 0:
                    # active_anchors drops one with no supervised samples. Its
                    # FINAL pass, so the reported channel is the one the eval
                    # bundles carry; at K=1 that is pass 0, as today.
                    stats = confidence_stats(raw)
                # Rebound rather than filtered for the call alone, and after the
                # stats above have read the channel. At --confidence_weight 0
                # nothing backwards conf_track_multi, and while the dict held it,
                # its never-run graph kept the track head's per-row checkpoints
                # alive -- with the four motion-decoder outputs they recompute
                # from, about 1.07 GiB fp32 at the 48-observation window --
                # through this pass's backward (into the encoder's too, on a
                # step without a cut). Rebinding drops the old dict, the
                # channel's last holder, so that graph goes before the backward
                # allocates. At a nonzero weight the loss reads the channel, so
                # its backward runs that graph and frees the checkpoints; `del
                # raw` below frees the tensor. Sync needs only track_multi,
                # which survives either way.
                raw = tracking_only(raw, keep_confidence=confidence_weight > 0)
                result = sparse_tracking_loss(
                    raw,
                    scene,
                    per_anchor_correspondences[anchor_index],
                    alignment,
                    anchors[per_anchor_rows[anchor_index].to(anchors.device)],
                    query_anchor_frame=anchor_frame,
                    huber_delta_m=huber_delta_m,
                    confidence_weight=confidence_weight,
                    confidence_alpha=step_alpha,
                    # UNDIVIDED here on purpose: this weight is only the gate that
                    # decides whether the term is built at all, and the total it
                    # composes is discarded by the multi-anchor path. The share
                    # belongs to weighted_anchor_total below.
                    sync_weight=sync_weight,
                    velocity_weight=velocity_weight,
                    collect_diagnostics=False,
                    merge_synchronized_slots=merge_synchronized_slots,
                )
                # Whatever the first active anchor resolved, every later one reuses.
                # Guarded rather than assigned: an anchor whose confidence mask came
                # back empty reports None, and letting that overwrite a resolved
                # alpha would silently unpin the run one anchor into a step. Under
                # 'auto' the pin therefore comes from the first anchor's FIRST
                # pass, and every later pass and anchor descends toward it.
                if result.confidence_alpha is not None:
                    step_alpha = result.confidence_alpha
                # Each term's share of the step, so backwarding per anchor equals one
                # combined reduction="mean". Position, confidence and velocity are
                # shares of their own supervised samples -- three different masks,
                # hence three different counts; velocity's is a reduction over PAIRS
                # of slots, so it is not proportional to the position count either.
                # Sync is a share of the ACTIVE ANCHORS: every anchor's
                # sync_loss is a mean over an identical 1*P*H*W*3 element count (P, H
                # and W depend on the window, never on which anchor), so equal
                # denominators make the stacked-Q mean the plain mean of the
                # per-anchor means. All three sets of shares sum to 1 whatever this
                # step's anchor count turned out to be, which is what keeps the terms'
                # balance fixed under --adaptive_query_anchors.
                anchor_total = weighted_anchor_total(
                    result,
                    position_weight=anchor_weight,
                    confidence_weight=confidence_weight * confidence_shares[anchor_index],
                    sync_weight=sync_weight / len(active_anchors),
                    velocity_weight=velocity_weight * velocity_shares[anchor_index],
                )
            # Backward per anchor AND per pass, so this pass's track-head graph
            # is freed before the next one allocates its own; the gradient
            # lands on the cut and is pushed through the encoder once, after
            # the loop. The window scale and the pass weight ride on the
            # backwarded scalar only: the reported step_loss and friends below
            # stay this micro-step's own undivided means, because 1/N is a
            # cross-step weight and the discount a cross-pass one, neither a
            # property of this scene's samples. Every term of the pass is
            # discounted by the same weight (see the docstring). At
            # --refine_iters 1 the weight is exactly 1.0, and IEEE754
            # multiplication by 1.0 is bit-exact forward and backward -- the
            # window_scale argument again -- so the default path does not fork.
            scaler.scale(anchor_total * window_scale * iteration_weight).backward()
            # The carry for the next pass: this pass's field, detached,
            # (1, R, H, W, 3) fp32. It shares storage with raw["track_multi"],
            # so the `del raw` below frees the rest of the dict and keeps only
            # the field alive. Assigned only when a next pass exists to read
            # it: at K=1, and on the final pass at any K, nothing would, and
            # holding a field across the next anchor's forward would move
            # peak_bytes on the flag-off step.
            if not final_iteration:
                previous_field = raw["track_multi"][:, 0].detach()
            if step_iteration_losses is not None:
                step_iteration_losses[iteration] = accumulate_weighted(
                    step_iteration_losses[iteration], result.loss, anchor_weight
                )
            if final_iteration:
                # The reported figures are the FINAL pass's, so `loss` keeps
                # its meaning at any K and equals iteration_losses[-1] bit for
                # bit (same calls, same anchor order). confidence_dropped too:
                # earlier passes' drops are not reported (see the StepOutcome
                # field). At K=1 the only pass is the final one and every line
                # below runs as before.
                step_loss = accumulate_weighted(step_loss, result.loss, anchor_weight)
                step_metric_error = accumulate_weighted(
                    step_metric_error, result.metric_error, anchor_weight
                )
                # The same shares the objective used, so the reported figures are the
                # step's own means rather than one anchor's. accumulate_weighted passes
                # None through, so a disabled term needs no branch here.
                step_sync_loss = accumulate_weighted(
                    step_sync_loss, result.sync_loss, 1.0 / len(active_anchors)
                )
                step_velocity_loss = accumulate_weighted(
                    step_velocity_loss, result.velocity_loss, velocity_shares[anchor_index]
                )
                step_confidence_loss = accumulate_weighted(
                    step_confidence_loss,
                    result.confidence_loss,
                    confidence_shares[anchor_index],
                )
                if result.confidence_dropped is not None:
                    if step_confidence_dropped is None:
                        step_confidence_dropped = dict(result.confidence_dropped)
                    else:
                        for cause, count in result.confidence_dropped.items():
                            step_confidence_dropped[cause] += count
            del raw, result, anchor_total
        # The local's last value is pass K-2's field at K > 1 (None at K=1),
        # and with the dataclass released above this name is its last holder;
        # unbound here or it lives through backward_through_cut and
        # finish_window.
        del previous_field

    # Unweighted, in the order sparse_tracking_loss composes its own terms, so
    # this reads like its loss_breakdown, and the point term last: it is the
    # step's own term, composed by no anchor's loss. None when nothing but
    # position ran: an all-None dict would claim a breakdown that has no terms.
    loss_breakdown = {"position": step_loss}
    if step_sync_loss is not None:
        loss_breakdown["sync"] = step_sync_loss
    if step_velocity_loss is not None:
        loss_breakdown["velocity"] = step_velocity_loss
    if step_confidence_loss is not None:
        loss_breakdown["confidence"] = step_confidence_loss
    if step_point_loss is not None:
        loss_breakdown["point"] = step_point_loss
    if len(loss_breakdown) == 1:
        loss_breakdown = None

    backward_through_cut(cut_pairs)
    del cut_feats, cut_pairs, feats, images
    # The ternary binds `norms` on both paths for the unbound-name gate
    # (tests/test_static_analysis.py).
    norms = (
        finish_window(
            model=model, optimizer=optimizer, scaler=scaler, grad_clip=grad_clip
        )
        if window_end
        else None
    )

    return StepOutcome(
        step=step,
        seq_name=plan.seq_name,
        # Sample-count-weighted sum of per-anchor means: the combined mean over
        # every supervised sample. At one anchor the weight is exactly 1.0, so
        # this is the pre-multi-anchor number bit for bit. The weights sum to 1
        # at any anchor count, so a stream whose count varies step to step (what
        # --adaptive_query_anchors produces) still reports each step's own mean
        # over its own samples, with no 1/anchor_count anywhere.
        loss=float(step_loss),
        metric_error_m=float(step_metric_error),
        sample_count=total_samples,
        alignment_scale=float(alignment_report["scale"]),
        alignment_residual_m=float(alignment_report["median_residual_metric"]),
        learning_rates=list(learning_rates),
        gradient_norms=norms,
        peak_bytes=(
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        ),
        confidence=stats,
        eligibility=compact_eligibility(eligibility),
        anchor_sample_counts=sample_counts,
        loss_breakdown=loss_breakdown,
        confidence_alpha=step_alpha,
        confidence_dropped=step_confidence_dropped,
        anchor_velocity_counts=velocity_counts,
        iteration_losses=step_iteration_losses,
    )


def evaluate_held_out(
    *,
    model,
    plans,
    scene_provider,
    precision: str,
    huber_delta_m: float,
    step: int,
    output_dir: Path,
    query_anchors,
    confidence_alpha: float | None,
    query_anchor_source: str,
    emit_predictions: bool = True,
    merge_synchronized_slots: bool = False,
    eval_query_anchor_source: str = "predicted",
    refine_iters: int = 1,
    visual_scenes: frozenset[str] = frozenset(),
    visual_stride: int = 4,
    run_identity: dict | None = None,
    eval_query_anchors: list[str] | None = None,
    benchmark: dict | None = None,
) -> dict:
    """Score the held-out scenes without leaving a trace on the training run.

    ``query_anchors`` is the spec the held-out window actually seats (the
    canonical ``VIEWSLOT:TIMESLOT`` strings), recorded in the metrics so an eval
    curve is never read against the wrong supervision scheme; the scenes
    themselves already carry the resolved anchors, because their provider
    resolves those same seated slots -- the training provider instance for
    --val_scenes_file's scenes, the benchmark's own for a benchmark's.  What
    SEATED, not what was asked for:
    under ``--adaptive_query_anchors`` the run's spec is a ceiling sized for the
    training stream's 2-6 views, and the fixed held-out window drops whatever it
    cannot hold -- so recording the full spec here would label the curve with
    supervision this eval never applied.  The two are identical whenever the
    whole spec fits the window, which is every non-adaptive run.

    Two things are restored afterwards, and both matter. The **RNG streams**,
    because an eval that consumed randomness would shift every subsequent
    training draw and make a run with `--eval_every` differ from one without --
    which is exactly what work-order test 5 asserts. And the **module modes**: the
    step loop leaves `model.head` and `model.cam_dec` in `eval()` while the root
    is in `train()`, so a bare `model.train()` here would silently re-enable the
    geometry heads' training behaviour for every step after the first eval.

    Predictions are written in the cluster scorers' schema and **not scored** --
    ``evaluate_3dpt`` lives in the other environment.

    ``confidence_alpha`` is the run's frozen alpha, which sets the bundles'
    reference occlusion threshold at ``alpha / OCCLUSION_DISTANCE_M``. It is a
    property of the RUN, not of this step, so every scene of every step writes the
    same threshold and two eval points are comparable. ``None`` on a run that never
    resolved one -- ``--confidence_alpha auto`` resolves only inside the confidence
    term, so a ``--confidence_weight 0`` run has no alpha -- and those bundles then
    carry ``conf`` with no ``occ`` at all. Required rather than defaulted: a caller
    that forgot it would silently produce that unthresholded form.

    A held-out scene whose anchor set reaches nothing, or whose reconstruction
    the Sim(3) cannot be fitted to (DegenerateAlignmentError), is **skipped and
    recorded**, never fatal. ``train_step`` skips and records the same
    conditions, but under a rate bound (``--max_unsupervisable_fraction``); the
    eval needs none, because the held-out set is fixed and the preflight
    already refuses one no anchor reaches at all. One such held-out scene must
    not end a 4-5 segment run, and the skip is reported in ``skipped_scenes``
    with its reason and the split that says why, so a later reader can tell a
    scene that was skipped from one that scored zero.

    ``query_anchor_source`` is the query anchor the RUN trained against (see
    :func:`gather_query_anchor_points`), recorded in the metrics and the visual
    dump and read by nothing else: a curve trained against a ground-truth
    anchor measures a different model from one trained against its own, and
    must never be read against it.  Required rather than defaulted, like
    ``query_anchors`` and ``confidence_alpha``: a caller that forgot it would
    label a ground-truth-trained curve ``"predicted"``.

    ``eval_query_anchor_source`` is the anchor THIS eval composes the tracks
    on.  The run hands it ``--eval_query_anchor_source``, or by default its
    own training source (see ``_eval_query_anchor_source``), so a model is
    scored on the anchor it trained against unless the flag says otherwise;
    this function anchors at exactly what it is handed.  The same anchors feed
    both arms and the written bundle, so under a ground-truth reading ``pred``
    moves and nothing else does -- ``query_points`` was ground truth already.
    On a head trained against its own anchor, either ground-truth reading
    measures how much the head depends on that anchor, not what correct
    geometry buys; training against the reading is what measures that.
    Recorded in the metrics by name.

    ``refine_iters`` is the run's own count, threaded so the held-out forward
    runs the SAME unrolled refinement the step trains -- MVTracker scores at
    its training count on the Hydra path (train_iters = eval_iters = 4) -- and
    both arms, plain and shuffled, run it. Every intermediate field of the
    plain arm is scored too, as ``iteration_position_losses``: entry k is the
    position Huber of pass k on the same correspondences, anchors and Sim(3)
    as the final one, so the list says whether each pass improved on the last
    on held-out data; None at 1, like the step record. The written bundle and
    every other figure read the FINAL pass, which is what ``track_multi``
    holds. The whole thing runs under the existing ``no_grad`` block, so K
    passes cost K head forwards and no retained graph -- but each arm's
    forward returns Q x K dense fields (about 0.44 GB at the held-out window
    under the merge -- four validation cameras, 12 times, Q=4, K=4, fp32 --
    and about 1.6 GiB per-slot at that window's 48 slots), so the plain arm's
    stack is popped as soon as its passes are scored, before the shuffled
    forward, and the shuffled arm's
    right after its forward, and an eval that lands inside an accumulation
    window is folded into that window's ``peak_bytes`` (see StepOutcome).

    Two readouts ride every scored scene, because every arm is judged on them.
    ``drift`` is the plain arm's full ``reconstruction_drift_report`` against
    the scene's own fitted Sim(3): the camera baseline, ``base_ratio`` per
    anchor, and depth at time 0. ``anchor_error_m`` is the metric distance from
    the MODEL's own query anchor to the tracked point's true position, per
    anchor -- under either ground-truth eval source the scored anchor is
    ground truth, so the model's is gathered again at source ``"predicted"``,
    and the readout reads the same whatever the eval scores on. Both are keyed
    by absolute ``camera:time``, not by the ``VIEWSLOT:TIMESLOT`` strings in
    ``query_anchors``, and pooled over the scored scenes into the run-level
    keys of :func:`_readout_aggregates`. Neither draws randomness, and every
    other figure, ``history.jsonl`` and the written bundles are untouched by
    them.

    ``visual_scenes`` names the scored scenes whose plain arm is also written
    for the multi-view viewer, to ``visual/<scene>.npz`` beside
    ``metrics.json`` (see :mod:`arc.training.visual_dump`):

    * the reconstruction, both camera sets and the model's own anchors, from
      :func:`arc.training.visual_geometry` -- the same ``raw``, Sim(3) and
      scene-level correspondences the readouts read, every cloud at
      ``visual_stride``;
    * the scored tracks, the bundle's own arrays whether or not
      ``emit_predictions`` writes the bundle;
    * metadata: ``run_identity`` (checkpoint dir and commit, read once per
      run, so required whenever a scene is named), the anchor the run trained
      against, the head settings and the anchor this eval ran, and the
      scene's two readouts.

    The anchors are the model's own under either ground-truth eval source, as
    the anchor readout's are; the tracks are what was scored. The dump draws no
    randomness and feeds nothing back, so every other output is
    byte-identical with it on; empty, the default, it writes nothing. A
    skipped scene has nothing to dump.

    ``eval_query_anchors`` adds anchors behind ``query_anchors``: the
    canonical ``VIEWSLOT:TIMESLOT`` strings of ``--eval_query_anchors``,
    resolved against each plan's window, or None -- the default -- for none.
    They are how a query that starts after the window's first frame is
    scored, since an anchor admits only the queries starting at its own time.
    Everything above is computed exactly as without them: forward A is the
    forward the seated anchors always ran, and every per-scene and pooled
    figure reads it. :func:`_eval_anchor_rows` does the rest -- a priority
    tier keeps every seated anchor's rows, an extra anchor that receives no
    query is dropped before any head pass, and the kept ones run a forward B
    of their own. Their rows follow the seated anchors' in the bundle, and
    their readouts and counts go to the scene's ``eval_anchors`` entry. The
    full spec, seated then extra, is recorded as ``eval_query_anchors``; None
    when off.

    ``benchmark`` says the plans are a benchmark's test scenes, and is what
    ``eval_benchmark`` records about it -- its identity and the window -- or
    None. A benchmark is scored on all of its queries, so each bundle then
    holds one row per dataset query in the dataset's order: the scored row
    where an anchor admitted the query, and otherwise the fallback row of
    :func:`_benchmark_columns`, its query point held still at confidence 0
    (predicted occluded throughout). A scene no seated anchor reaches, or one
    whose alignment is degenerate, is skipped as above but still writes such a
    bundle, every row the fallback.
    Each scene's admitted and unanchored queries by start time, and the
    unanchored ones' rejection split, go to ``eval_benchmark``'s
    ``per_scene``.

    With either on, one line per scene reports the anchors run, the rows
    written and the seconds the scene took.
    """

    from arc.training import (
        build_anchor_correspondences,
        build_visual_arrays,
        fit_scene_sim3,
        gather_query_anchor_points,
        query_anchor_errors,
        reconstruction_drift_report,
        sparse_tracking_loss,
        visual_geometry,
        write_visual_dump,
    )
    from arc.training.dumped_kubric import CAMERA_VECTOR_KEY, DEPTH_INPUT_KEY
    from arc.training.predictions import (
        build_prediction_arrays,
        reference_tau,
        write_scene_predictions,
    )
    from arc.training.runtime import shuffled_index_views

    if visual_scenes and run_identity is None:
        raise ValueError(
            "visual_scenes needs run_identity: a dump that cannot name the "
            "checkpoint and commit behind it cannot say which model is on screen"
        )
    rng = capture_rng_state()
    modes = {name: module.training for name, module in model.named_modules()}
    directory = Path(output_dir) / "eval" / f"step-{step}"
    per_scene: list[dict] = []
    # Each scored scene's per-row anchor errors, beside per_scene, for the
    # pooled statistics: a median does not pool from per-scene medians.
    scene_anchor_errors: list[dict] = []
    skipped: list[dict] = []
    # Non-finite confidences in the seated anchors' rows of every bundle this eval
    # writes; an extra anchor's rows (--eval_query_anchors) are not counted.
    # `expp1` is 1+exp(x), which overflows to inf in the head's float32 above a
    # logit of about 88.7. Where a bundle has a finite tau, its `occ` calls an
    # infinite confidence visible and a NaN occluded, so this says how many of
    # the seated rows' calls came from a non-finite value.
    confidence_nonfinite = 0
    # The extra anchors' slots, parsed once; the spec was validated against the
    # window before the run began.
    eval_slots = (
        parse_query_anchor_slots(eval_query_anchors, flag="--eval_query_anchors")
        if eval_query_anchors
        else ()
    )
    # One counts record per benchmark scene, skipped ones included.
    benchmark_scenes: list[dict] = []
    reports_scenes = eval_query_anchors is not None or benchmark is not None

    def skip_scene(plan, scene, eligibility, *, reason, detail, rejected, started):
        """Record a held-out scene nothing was scored on, and carry on.

        ``rejected`` is every query's furthest stage, so a benchmark's admitted
        (none) and unanchored still sum to its query count; a benchmark scene
        still writes its bundle, every row the fallback.
        """

        skipped.append(
            {
                "scene": plan.seq_name,
                "reason": reason,
                "eligibility": compact_eligibility(eligibility),
            }
        )
        print(f"eval step={step} scene={plan.seq_name} skipped: {detail}")
        if benchmark is not None:
            unscored = torch.zeros(0, dtype=torch.long)
            if emit_predictions:
                write_scene_predictions(
                    directory / "pred" / f"{plan.seq_name}.npz",
                    build_prediction_arrays(
                        **_benchmark_columns(scene, None, unscored),
                        confidence_alpha=confidence_alpha,
                    ),
                )
            benchmark_scenes.append(
                _benchmark_scene_counts(scene, plan, unscored, rejected, skipped=True)
            )
        if reports_scenes:
            print(
                _scene_report_line(
                    step=step,
                    scene=scene,
                    plan=plan,
                    extra_seated=len(eval_slots),
                    extra_run=0,
                    seated_rows=0,
                    extra_rows=0,
                    benchmark=benchmark is not None,
                    seconds=time.perf_counter() - started,
                )
            )

    try:
        model.eval()
        for plan in plans:
            started = time.perf_counter()
            scene = scene_provider(plan)
            correspondences, eligibility = build_anchor_correspondences(scene)
            if correspondences.count == 0:
                # Skipped and recorded rather than fatal -- see the docstring.
                # Checked HERE, before any GPU work: gather_query_anchor_points
                # reduces `rows.min()` unguarded, so an empty set dies inside
                # torch with a reduction error that names neither the scene nor
                # the reason. The narrow condition is deliberate; a broad
                # `except ValueError` around the scene would also swallow the
                # shape and wiring errors below, which must stay fatal.
                skip_scene(
                    plan,
                    scene,
                    eligibility,
                    reason="no_eligible_correspondences",
                    detail=(
                        "no anchor reaches an eligible query. The eligibility "
                        "split says why: of "
                        f"{eligibility['total_query_count']} queries, rejected="
                        f"{eligibility['rejected']}"
                    ),
                    rejected=eligibility["rejected"],
                    started=started,
                )
                del scene
                continue
            # Conditional so the flag-off call stays verbatim: injected models
            # in the CPU tests bind today's (views, force_no_output_conversion)
            # surface.
            forward_kwargs = (
                {"merge_synchronized_slots": True} if merge_synchronized_slots else {}
            )
            # Same rule for the pass count: only a K above 1 is spelled. The
            # shuffled arm below reuses this dict, so both arms run one K.
            if refine_iters > 1:
                forward_kwargs["refine_iters"] = refine_iters
            with torch.no_grad(), autocast_context(precision):
                raw = model(scene.views, force_no_output_conversion=True, **forward_kwargs)
                try:
                    alignment, alignment_report = fit_scene_sim3(raw, scene)
                except DegenerateAlignmentError as error:
                    # The model's own prediction, not the wiring: skipped and
                    # recorded like a scene no anchor reaches, so one degenerate
                    # held-out scene cannot end the run at every eval boundary
                    # (and every resume). Its eligible queries were never
                    # scored, so they count as rejected at this stage.
                    # Rebound rather than deleted: released before the next
                    # scene loads, as below.
                    raw = None
                    skip_scene(
                        plan,
                        scene,
                        eligibility,
                        reason="degenerate_alignment",
                        detail=(
                            "the reconstruction cannot be aligned to the scene: "
                            f"{error}"
                        ),
                        rejected={
                            **eligibility["rejected"],
                            "degenerate_alignment": eligibility["eligible_query_count"],
                        },
                        started=started,
                    )
                    scene = None
                    continue
                # The camera baseline every arm is judged on, from this plain
                # arm alone: the shuffled arm below is a control on the time
                # conditioning, not the model being measured. Reads only depth
                # and pose_enc, against the alignment fitted just above.
                drift = reconstruction_drift_report(raw, scene, alignment)
                anchors, anchor_frame = gather_query_anchor_points(
                    raw, scene, correspondences, source=eval_query_anchor_source
                )
                # The anchor error describes the model's OWN anchor whatever
                # anchored the scored tracks. A "world" frame means the eval
                # scores on a ground-truth source, so the model's is gathered
                # again at the predicted source; otherwise the scored anchor is
                # the model's and is reused.
                model_anchors = (
                    anchors
                    if anchor_frame == "model"
                    else gather_query_anchor_points(raw, scene, correspondences)[0]
                )
                anchor_errors = query_anchor_errors(
                    model_anchors, scene, correspondences, alignment
                )
                result = sparse_tracking_loss(
                    tracking_only(raw),
                    scene,
                    correspondences,
                    alignment,
                    anchors,
                    query_anchor_frame=anchor_frame,
                    huber_delta_m=huber_delta_m,
                    merge_synchronized_slots=merge_synchronized_slots,
                )
                # One position Huber per refinement pass, on the same
                # correspondences, anchors and Sim(3) as `result`, so the
                # entries differ only by the field scored. None at
                # --refine_iters 1, where the model emits no pass stack
                # (`track_multi_iterations` is absent at K=1, as loss_breakdown
                # is None on a position-only step). The last entry IS
                # result.loss: the stack's final slice is asserted identical to
                # track_multi rather than re-scored, so the two cannot disagree
                # by a reduction-order ulp and the last entry needs no second
                # loss pass.
                if refine_iters == 1:
                    iteration_position_losses = None
                else:
                    # Popped, not read: `raw` is the stack's only holder, and
                    # nothing after this block reads it. What reads `raw` below
                    # -- confidence_stats, _prediction_columns, _eval_anchor_rows
                    # and visual_geometry -- reads the final fields and the
                    # reconstruction, never the stack. The shuffled forward
                    # below returns a stack of its own, so this one must be
                    # gone by then or the two are resident together.
                    stacked = raw.pop("track_multi_iterations")
                    # Zero-tolerance allclose with equal_nan, not torch.equal:
                    # the final slice and track_multi are the same values, and
                    # they must compare equal even where the head emitted a NaN
                    # at a pixel no correspondence supervises. torch.equal is
                    # False on any NaN, a tensor against its own clone
                    # included, and would turn a non-finite pixel the loss
                    # tolerates (sparse_tracking_loss checks finiteness at
                    # supervised pixels only) into a fatal wiring error at an
                    # eval boundary. At rtol=atol=0 the comparison is exact:
                    # one ulp apart is False.
                    if stacked.shape[2] != refine_iters or not torch.allclose(
                        stacked[:, :, -1],
                        raw["track_multi"],
                        rtol=0.0,
                        atol=0.0,
                        equal_nan=True,
                    ):
                        raise RuntimeError(
                            "track_multi_iterations must hold every pass and end "
                            f"in track_multi: got {tuple(stacked.shape)} against "
                            f"{tuple(raw['track_multi'].shape)} at "
                            f"refine_iters={refine_iters}"
                        )
                    iteration_position_losses = []
                    for k in range(refine_iters - 1):
                        iteration_result = sparse_tracking_loss(
                            tracking_only(
                                {
                                    "track_multi": stacked[:, :, k],
                                    "track_query_idx": raw["track_query_idx"],
                                }
                            ),
                            scene,
                            correspondences,
                            alignment,
                            anchors,
                            query_anchor_frame=anchor_frame,
                            huber_delta_m=huber_delta_m,
                            merge_synchronized_slots=merge_synchronized_slots,
                        )
                        iteration_position_losses.append(
                            float(iteration_result.loss.item())
                        )
                        del iteration_result
                    iteration_position_losses.append(float(result.loss.item()))
                    del stacked
                entry = {
                    "scene": plan.seq_name,
                    "position_loss": float(result.loss.item()),
                    "metric_error_m": float(result.metric_error.item()),
                    "sample_count": int(result.sample_count),
                    "alignment_scale": float(alignment_report["scale"]),
                    "confidence": confidence_stats(raw),
                    # Reported whatever --velocity_weight is, which is the point:
                    # at weight 0 this is the baseline a weighted run is read
                    # against. Metres per INDEX step, so it is comparable across
                    # this run's windows but not against a different --stride.
                    "velocity_consistency": result.velocity_stats,
                    # Per pass; see above. Everything else in this entry and
                    # the written bundle read the final pass.
                    "iteration_position_losses": iteration_position_losses,
                }

                # The index-advantage arm: the same model scored with one camera's
                # time indices reversed. None when the window has no cross-camera
                # synchronization to break, and reported as None rather than 0.
                shuffled = shuffled_index_views(scene)
                if shuffled is not None:
                    # The merged grouping is positional (slot = camera*T + t),
                    # so the reversal below permutes only the time CONDITIONING
                    # within each camera -- the pooled key sets stay physically
                    # correct and the derivation accepts a per-camera
                    # permutation by design.
                    shuffled_raw = model(
                        shuffled, force_no_output_conversion=True, **forward_kwargs
                    )
                    # Same forward, same K, same stack -- and this arm scores
                    # its final field only, so the stack goes before the loss
                    # allocates. A plain pop: the plain arm above already
                    # proved the model emits the key at this K.
                    if refine_iters > 1:
                        shuffled_raw.pop("track_multi_iterations")
                    shuffled_result = sparse_tracking_loss(
                        tracking_only(shuffled_raw),
                        scene,
                        correspondences,
                        alignment,
                        anchors,
                        query_anchor_frame=anchor_frame,
                        huber_delta_m=huber_delta_m,
                        merge_synchronized_slots=merge_synchronized_slots,
                    )
                    entry["position_loss_shuffled"] = float(shuffled_result.loss.item())
                    # The sharpest read there is on whether the velocity term
                    # taught temporal ORDER rather than mere smoothness.
                    # `shuffled_index_views` reverses every non-primary camera's
                    # time CONDITIONING and leaves `slot_time_indices` alone, so
                    # the pairs and their gaps are identical to the line above
                    # and the two numbers are directly comparable; within a
                    # reversed camera the mapping t -> T-1-t preserves adjacency
                    # and flips its direction, which is exactly the structure
                    # this term supervises. The untouched primary camera is the
                    # within-scene control.
                    entry["velocity_consistency_shuffled"] = (
                        shuffled_result.velocity_stats
                    )
                    del shuffled_raw, shuffled_result
                else:
                    entry["position_loss_shuffled"] = None
                    entry["velocity_consistency_shuffled"] = None

                # One assembly serves both writers, so the visual dump carries
                # exactly the arrays the bundle holds -- what was scored --
                # built the same way whether or not the bundle is written.
                dumped = plan.seq_name in visual_scenes
                columns = (
                    _prediction_columns(
                        raw,
                        scene,
                        correspondences,
                        alignment,
                        anchors,
                        anchor_frame=anchor_frame,
                        merge_synchronized_slots=merge_synchronized_slots,
                    )
                    if emit_predictions or dumped
                    else None
                )
                # The seated anchors' rows alone: the bundle itself without
                # either flag, and what the two confidence figures below read
                # with or without other rows beside them.
                arrays = (
                    None
                    if columns is None
                    else build_prediction_arrays(
                        **columns, confidence_alpha=confidence_alpha
                    )
                )
                admitted = correspondences.trajectory_indices
                eval_record = None
                eval_columns = None
                if eval_query_anchors is not None:
                    # Forward A's fields have been scored and read into
                    # `columns`; only its reconstruction is read past here, so
                    # the fields go before forward B allocates its own.
                    raw.pop("track_multi")
                    raw.pop("conf_track_multi")
                    eval_record, eval_columns, eval_rows = _eval_anchor_rows(
                        model=model,
                        raw=raw,
                        scene=scene,
                        plan=plan,
                        alignment=alignment,
                        slots=eval_slots,
                        forward_kwargs=forward_kwargs,
                        eval_query_anchor_source=eval_query_anchor_source,
                        merge_synchronized_slots=merge_synchronized_slots,
                    )
                    if eval_rows is not None:
                        admitted = torch.cat([admitted, eval_rows])
                # The bundle: the seated anchors' rows, then the extra anchors'
                # when any ran, laid out one row per dataset query on a
                # benchmark. Without either flag it is `arrays` itself.
                if columns is not None and (
                    eval_columns is not None or benchmark is not None
                ):
                    if eval_columns is not None:
                        columns = _concatenate_columns([columns, eval_columns])
                    if benchmark is not None:
                        columns = _benchmark_columns(scene, columns, admitted)
                    written = build_prediction_arrays(
                        **columns, confidence_alpha=confidence_alpha
                    )
                else:
                    written = arrays
                if emit_predictions:
                    # None, not 0.0, on a run with no operating point: the bundle
                    # carries no `occ` to take a fraction of, and a zero here would
                    # read as "the model called nothing occluded", which is a
                    # measurement rather than the absence of one.
                    entry["predicted_occluded_fraction"] = (
                        float(arrays["occ"].mean()) if "occ" in arrays else None
                    )
                    confidence_nonfinite += int((~np.isfinite(arrays["conf"])).sum())
                    write_scene_predictions(
                        directory / "pred" / f"{plan.seq_name}.npz", written
                    )
                # Last, so every field above keeps its position in the entry.
                entry["drift"] = drift
                entry["anchor_error_m"] = {
                    key: _distance_summary(errors)
                    for key, errors in anchor_errors.items()
                }
                if eval_record is not None:
                    # After every key a run without the flag writes, so each of
                    # those keeps its position.
                    entry["eval_anchors"] = eval_record
                if dumped:
                    # The plain arm's raw, Sim(3) and scene-level
                    # correspondences, the ones the readouts above read; the
                    # model's own anchors whatever anchored the scored tracks.
                    write_visual_dump(
                        directory / "visual" / f"{plan.seq_name}.npz",
                        build_visual_arrays(
                            geometry=visual_geometry(
                                raw,
                                scene,
                                correspondences,
                                alignment,
                                model_anchors,
                                stride=visual_stride,
                            ),
                            tracks=written,
                            metadata={
                                "scene": plan.seq_name,
                                "step": step,
                                "output_dir": str(output_dir),
                                "checkpoint_dir": run_identity["checkpoint_dir"],
                                "commit": run_identity["commit"],
                                "merge_synchronized_slots": bool(
                                    merge_synchronized_slots
                                ),
                                "refine_iters": int(refine_iters),
                                # What this forward actually received, read off
                                # the views it was handed.
                                "depth_input": DEPTH_INPUT_KEY in scene.views[0],
                                "camera_input": CAMERA_VECTOR_KEY in scene.views[0],
                                "query_anchor_source": query_anchor_source,
                                "eval_query_anchor_source": eval_query_anchor_source,
                                "query_anchors": list(query_anchors),
                                "base_ratio": drift["base_ratio"],
                                "anchor_error_m": entry["anchor_error_m"],
                            },
                        ),
                    )
            per_scene.append(entry)
            scene_anchor_errors.append(anchor_errors)
            if benchmark is not None:
                benchmark_scenes.append(
                    _benchmark_scene_counts(
                        scene,
                        plan,
                        admitted,
                        (
                            compact_eligibility(eligibility)
                            if eval_record is None
                            else eval_record["eligibility"]
                        )["rejected"],
                        skipped=False,
                    )
                )
            if reports_scenes:
                print(
                    _scene_report_line(
                        step=step,
                        scene=scene,
                        plan=plan,
                        extra_seated=len(eval_slots),
                        extra_run=(
                            0
                            if eval_record is None
                            else sum(
                                anchor["head_pass"]
                                for anchor in eval_record["per_anchor"].values()
                            )
                        ),
                        seated_rows=correspondences.count,
                        extra_rows=int(admitted.numel()) - correspondences.count,
                        benchmark=benchmark is not None,
                        seconds=time.perf_counter() - started,
                    )
                )
            del raw, scene
    finally:
        restore_rng_state(rng)
        for name, module in model.named_modules():
            module.training = modes[name]

    losses = [entry["position_loss"] for entry in per_scene]
    errors = [entry["metric_error_m"] for entry in per_scene]
    # K-long per scored scene at --refine_iters K > 1, None at 1; averaged per
    # pass below. Every scored scene ran the same K, so the columns line up.
    iteration_losses = [
        entry["iteration_position_losses"]
        for entry in per_scene
        if entry["iteration_position_losses"] is not None
    ]
    shuffled_losses = [
        entry["position_loss_shuffled"]
        for entry in per_scene
        if entry["position_loss_shuffled"] is not None
    ]
    velocity_errors = [
        entry["velocity_consistency"]["mean_m"]
        for entry in per_scene
        if entry["velocity_consistency"] is not None
    ]
    velocity_errors_shuffled = [
        entry["velocity_consistency_shuffled"]["mean_m"]
        for entry in per_scene
        if entry["velocity_consistency_shuffled"] is not None
    ]
    metrics = {
        "step": step,
        "query_anchors": list(query_anchors),
        "scenes": len(per_scene),
        "position_loss": sum(losses) / len(losses) if losses else None,
        # Per refinement pass, meaned over the scored scenes: entry k is the
        # held-out position Huber of pass k, and the last entry is
        # position_loss above (same scenes, same floats, same order). None at
        # --refine_iters 1, and None rather than [] when no scene scored, on
        # position_loss's own convention.
        "iteration_position_losses": (
            [sum(column) / len(column) for column in zip(*iteration_losses)]
            if iteration_losses
            else None
        ),
        "metric_error_m": sum(errors) / len(errors) if errors else None,
        # None, not 0, when no scene had a synchronized pair to break: a zero here
        # would read as "reversal costs nothing", which is a finding rather than
        # an absence of one.
        "position_loss_shuffled": (
            sum(shuffled_losses) / len(shuffled_losses) if shuffled_losses else None
        ),
        # The velocity term's own residual, in metres per index step, reported
        # whether or not the term is trained -- at --velocity_weight 0 this is the
        # baseline a later weighted run is read against. The shuffled figure is
        # scored over the identical pair set (reversal moves the conditioning, not
        # slot_time_indices), so the pair says whether the model's velocities
        # depend on time ORDER or are merely smooth. None, not 0, when no scene
        # offered a pair, on the same convention as the line above.
        "velocity_error_m": (
            sum(velocity_errors) / len(velocity_errors) if velocity_errors else None
        ),
        "velocity_error_shuffled_m": (
            sum(velocity_errors_shuffled) / len(velocity_errors_shuffled)
            if velocity_errors_shuffled
            else None
        ),
        # The operating point every bundle of this step was written at, so an eval
        # curve can be read without opening a single .npz. Both None on a run that
        # resolved no alpha, whose bundles carry no `occ` at all.
        "confidence_alpha": (
            None if confidence_alpha is None else float(confidence_alpha)
        ),
        "confidence_tau": (
            None
            if confidence_alpha is None
            else float(reference_tau(confidence_alpha))
        ),
        "confidence_nonfinite": confidence_nonfinite,
        # Held-out scenes no anchor could supervise, or whose alignment was
        # degenerate, each with its reason and the split that says why.
        # "scenes" above counts the SCORED ones, so a reader can tell a
        # scene that was skipped from one that scored zero -- which the averages,
        # reducing over per_scene alone, would otherwise conflate.
        "skipped_scenes": skipped,
        "per_scene": per_scene,
        # The camera-baseline and anchor-error readouts pooled over the scored
        # scenes; after per_scene so every key above keeps its position.
        **_readout_aggregates(per_scene, scene_anchor_errors),
        # Last, for the same reason: the anchor the run trained against and
        # the one this eval scored on. A curve trained against a ground-truth
        # anchor measures a different model from one trained against its own.
        "query_anchor_source": query_anchor_source,
        "eval_query_anchor_source": eval_query_anchor_source,
        # After those, for the same reason. The anchors this eval seated --
        # the spec's seated ones, then the extra ones of --eval_query_anchors
        # -- or None without that flag; per scene, which extra ones ran and
        # what they read is the scene's eval_anchors entry.
        "eval_query_anchors": (
            None
            if eval_query_anchors is None
            else list(query_anchors) + list(eval_query_anchors)
        ),
        # The benchmark the plans came from, its window and each scene's
        # admitted and unanchored counts; None for --val_scenes_file's scenes.
        "eval_benchmark": (
            None if benchmark is None else {**benchmark, "per_scene": benchmark_scenes}
        ),
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def _distance_summary(values) -> dict:
    """``{median, mean, p90, count}`` over per-row distances in metres.

    Over no rows the three statistics are None and ``count`` is 0, so every
    anchor carries the same four fields and the zero says why the numbers are
    absent. A NaN row makes all three NaN rather than dropping out, so a broken
    anchor cannot hide inside a median. ``p90`` is ``np.percentile(..., 90.0)``,
    as the drift report's depth p90 is.
    """

    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {"median": None, "mean": None, "p90": None, "count": 0}
    return {
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "p90": float(np.percentile(values, 90.0)),
        "count": int(values.size),
    }


def _readout_aggregates(per_scene: list[dict], scene_anchor_errors: list[dict]) -> dict:
    """The run-level camera-baseline and anchor-error readouts, over scored scenes.

    ``per_scene`` entries carry each scene's ``drift`` and ``alignment_scale``;
    ``scene_anchor_errors`` holds the same scenes' per-row anchor errors, in
    the same order and keyed ``camera:time`` like ``drift["base_ratio"]``, kept
    out of the entries because a median does not pool from per-scene medians.

    * ``anchor_error_m``: ``{median, mean, p90, count}`` over every row of
      every scene; ``anchor_error_m_by_camera`` the same per anchor camera.
    * ``base_ratio``: ``{median, count}`` over every scene-anchor ratio there
      is; ``base_ratio_by_camera`` the median per camera, None for a camera
      that never had one -- the reference camera above all.
    * ``alignment_scale_over_baseline_scale``: the median over scenes of the
      pointmap-fitted scale over the camera-fitted one. It reads in
      base_ratio's direction -- below 1 the predicted baseline is short --
      pooled over every cross-camera slot instead of the anchors alone. A scene
      whose ``baseline_scale`` is None or exactly 0.0 has no reciprocal and is
      skipped; its own ``drift`` still shows the value.
    * ``relative_rotation_deg`` and ``relative_center_error_m``: the mean over
      scenes of each figure's ``cross_camera`` mean, the anchor-referenced pose
      error between cameras.

    Every one is None when no scene contributed to it -- none scored, or none
    had the figure -- on ``position_loss``'s convention: a zero would read as
    a measurement. Per-camera dicts list cameras in first-seen order, which is
    spec order. Nothing here draws randomness: this runs after the eval has
    restored the RNG streams.
    """

    rows_by_camera: dict[str, list[np.ndarray]] = {}
    for anchor_errors in scene_anchor_errors:
        for key, errors in anchor_errors.items():
            rows_by_camera.setdefault(key.partition(":")[0], []).append(errors)
    has_rows = any(errors.size for rows in rows_by_camera.values() for errors in rows)

    ratios_by_camera: dict[str, list[float]] = {}
    for entry in per_scene:
        for key, ratio in entry["drift"]["base_ratio"].items():
            ratios = ratios_by_camera.setdefault(key.partition(":")[0], [])
            if ratio is not None:
                ratios.append(ratio)
    pooled_ratios = [ratio for ratios in ratios_by_camera.values() for ratio in ratios]

    poses = [(entry["alignment_scale"], entry["drift"]["pose"]) for entry in per_scene]
    scale_ratios = [
        alignment_scale / pose["baseline_scale"]
        for alignment_scale, pose in poses
        if pose["baseline_scale"] is not None and pose["baseline_scale"] != 0.0
    ]
    rotations = [
        pose["relative_rotation_deg"]["cross_camera"]["mean"]
        for _, pose in poses
        if pose["relative_rotation_deg"]["cross_camera"] is not None
    ]
    centers = [
        pose["relative_center_error_m"]["cross_camera"]["mean"]
        for _, pose in poses
        if pose["relative_center_error_m"]["cross_camera"] is not None
    ]
    return {
        "anchor_error_m": (
            _distance_summary(
                np.concatenate([e for rows in rows_by_camera.values() for e in rows])
            )
            if has_rows
            else None
        ),
        "anchor_error_m_by_camera": (
            {
                camera: _distance_summary(np.concatenate(rows))
                for camera, rows in rows_by_camera.items()
            }
            if has_rows
            else None
        ),
        "base_ratio": (
            {"median": float(np.median(pooled_ratios)), "count": len(pooled_ratios)}
            if pooled_ratios
            else None
        ),
        "base_ratio_by_camera": (
            {
                camera: float(np.median(ratios)) if ratios else None
                for camera, ratios in ratios_by_camera.items()
            }
            if pooled_ratios
            else None
        ),
        "alignment_scale_over_baseline_scale": (
            float(np.median(scale_ratios)) if scale_ratios else None
        ),
        "relative_rotation_deg": (
            sum(rotations) / len(rotations) if rotations else None
        ),
        "relative_center_error_m": sum(centers) / len(centers) if centers else None,
    }


def _prediction_columns(
    raw, scene, correspondences, alignment, anchors,
    *,
    anchor_frame: str = "model",
    merge_synchronized_slots: bool = False,
):
    """Assemble one scene's bundle columns in the scorers' schema.

    **The axis change is the substance here.** This repo's observation axis ``S``
    is camera-major over ``cameras x times``; the scorers' axis is ``T``
    timesteps with the cameras already fused, and their ``gt_vis_any`` is
    visibility reduced with ``any`` over cameras. So each covered timestep's
    cameras are combined before writing.

    Under ``merge_synchronized_slots`` there is nothing left to combine: the
    merged head already emits one field per time -- the model is trained on
    the exact quantity the scorers read -- so this function transposes rather
    than fuses, and ``conf`` is the model's own per-time channel with no
    max-over-cameras step.

    **Positions** fuse by a **confidence-weighted mean**, mirroring `score_joint.py`
    verbatim (``clip(conf, 1e-6)`` then a weighted average) rather than inventing
    a rule: that is what the existing joint-pass numbers were produced with, so a
    different rule here would make these files incomparable with them.

    **Confidence itself** fuses by **max**, from the *unclamped* channel. Two
    reasons, and they agree: the cluster scorer's own occlusion call is
    ``~(max over cameras of conf > tau)``, and ``gt_vis_any`` is ``any`` over
    cameras -- max is the confidence analogue of ``any``, so the predicted and
    ground-truth channels answer the same question. A mean would not; a point
    tracked confidently in one camera of four would average down while
    ``gt_vis_any`` still called it visible.

    Returns the inputs of
    :func:`arc.training.predictions.build_prediction_arrays` less
    ``confidence_alpha``: the run's frozen alpha, which sets the reference
    threshold there, is not read per sample, and nothing about it depends on
    this eval's ground truth. The build is the caller's, so the held-out eval
    can lay several anchor sets' rows side by side -- and a benchmark's out in
    dataset order -- before validating and casting them once.

    ``anchor_frame`` is the frame half of :func:`gather_query_anchor_points`'s
    return, mirroring the loss's ``query_anchor_frame``; both route through
    :func:`arc.training.compose_predicted_metric`, so the writer and the loss
    cannot compose the same anchors differently. ``"model"`` is the archived
    default.
    """

    from arc.training import (
        compose_predicted_metric,
        gather_at_correspondences,
        sparse_targets,
        sparse_targets_per_time,
    )

    if merge_synchronized_slots:
        positions, visible, _finite, _mask = sparse_targets_per_time(
            scene, correspondences
        )
    else:
        positions, visible, _finite, _mask = sparse_targets(scene, correspondences)
    metric = float(scene.track_upscaling_factor)
    # From the predictions, matching `sparse_tracking_loss` (`device =
    # tracks.device`). Taking it from `positions` inverts that: targets follow the
    # correspondences, which `build_anchor_correspondences` builds on CPU, so this
    # would gather a CUDA `track_multi` with CPU indices once the views move.
    device = raw["track_multi"].device
    # `sparse_targets` returns on the correspondences' device, which is CPU once
    # only the views have moved. Everything below indexes these with slot indices
    # derived from `device`, so they are co-located here rather than at each use.
    positions = positions.to(device)
    visible = visible.to(device)

    displacement = gather_at_correspondences(
        raw["track_multi"], correspondences.to(device)
    )
    predicted = compose_predicted_metric(
        torch.as_tensor(anchors, device=device, dtype=torch.float32),
        displacement,
        alignment.to(device=device, dtype=torch.float32),
        anchor_frame=anchor_frame,
        metric_factor=metric,
    )
    target = positions * metric

    # Unguarded, and a KeyError here is the intended failure. `Arc._forward` sets
    # `track_multi` and `conf_track_multi` in the same `inference_track` branch, so
    # if the dereference two lines above succeeded this one does too. The former
    # `is None -> ones_like` fallback is gone: under the confidence contract it
    # fabricated a measurement, since an all-ones conf is indistinguishable in the
    # written file from a real, saturated model.
    gathered = gather_at_correspondences(
        raw["conf_track_multi"], correspondences.to(device)
    )

    slot_times = scene.slot_times.to(device)
    covered = sorted({int(value) for value in slot_times.tolist()})
    if merge_synchronized_slots:
        # One model row per semantic time already; covered (sorted original
        # times) equals semantic order because scene.times is strictly
        # increasing, and camera_major_layout proved the grid inside
        # sparse_targets_per_time above.
        if len(covered) != predicted.shape[1]:
            raise RuntimeError(
                f"{len(covered)} covered times for {predicted.shape[1]} merged rows"
            )
        predicted_tn = predicted.transpose(0, 1)
        target_tn = target.transpose(0, 1)
        visible_tn = visible.transpose(0, 1)
        # The model's own per-time channel, raw and unclamped -- the 1e-6 clamp
        # below exists only to weight the per-slot position fusion, which this
        # path does not perform.
        confidence_tn = gathered.transpose(0, 1)
    else:
        # Clamped for the position weights only. What gets STORED is the raw channel.
        weights = gathered.clamp_min(1e-6)
        fused, fused_gt, fused_visible, fused_conf = [], [], [], []
        for original_time in covered:
            slots = (slot_times == original_time).nonzero(as_tuple=True)[0]
            weight = weights[:, slots]
            fused.append(
                (predicted[:, slots] * weight[..., None]).sum(dim=1)
                / weight.sum(dim=1)[..., None]
            )
            # The target does not depend on which camera saw it, so any slot of this
            # instant carries it; taking the first is exact, not an approximation.
            fused_gt.append(target[:, slots[0]])
            fused_visible.append(visible[:, slots].any(dim=1))
            # Max, matching the `any` on the line above -- see the docstring.
            fused_conf.append(gathered[:, slots].amax(dim=1))

        predicted_tn = torch.stack(fused, dim=0)
        target_tn = torch.stack(fused_gt, dim=0)
        visible_tn = torch.stack(fused_visible, dim=0)
        confidence_tn = torch.stack(fused_conf, dim=0)

    # Column 0 is the index into the covered timesteps, never the original frame.
    position_of_time = {value: index for index, value in enumerate(covered)}
    query_times = [
        position_of_time[int(value)] for value in correspondences.query_times.tolist()
    ]
    query_xyz = (
        scene.trajectories_world.to(device)[
            correspondences.query_times.to(device),
            correspondences.trajectory_indices.to(device),
        ]
        * metric
    )
    queries = torch.cat(
        [
            torch.tensor(query_times, device=device, dtype=torch.float32)[:, None],
            query_xyz,
        ],
        dim=1,
    )

    return {
        "predicted_positions": predicted_tn,
        "ground_truth_positions": target_tn,
        # The model's own channel. `occ` is derived from it in the build, at
        # `confidence_alpha / d`, and stored as occlusion because the five-key
        # schema the cluster's score.py writes stores it so; score_curve.py
        # never reads `occ` and thresholds this channel itself.
        "confidence": confidence_tn,
        "query_points": queries,
        "visible_any_camera": visible_tn,
    }


def _concatenate_columns(parts: list[dict]) -> dict:
    """Bundle columns of several anchor sets side by side, in ``parts`` order.

    On the CPU, in the dtypes the build stores -- float32 and bool, so no value
    moves: the cast is exact for every dtype the head emits -- with the track
    axis second for the ``(T, N)`` arrays and first for ``query_points``.
    """

    def gathered(key, dtype, dim):
        return torch.cat(
            [
                torch.as_tensor(part[key]).detach().cpu().to(dtype)
                for part in parts
            ],
            dim=dim,
        )

    return {
        "predicted_positions": gathered("predicted_positions", torch.float32, 1),
        "ground_truth_positions": gathered("ground_truth_positions", torch.float32, 1),
        "confidence": gathered("confidence", torch.float32, 1),
        "query_points": gathered("query_points", torch.float32, 0),
        "visible_any_camera": gathered("visible_any_camera", torch.bool, 1),
    }


def _benchmark_columns(scene, columns, admitted) -> dict:
    """A benchmark scene's bundle columns: one row per dataset query, in order.

    ``columns`` are the scored rows (None when the scene scored none) and
    ``admitted`` the trajectory index each belongs to, so row ``n`` of the
    result is query ``n`` of the dataset whatever anchor scored it.  Every
    query no anchor admitted gets the fallback row instead:

    * ``pred`` is its query point -- its trajectory at its own start frame,
      as a scored row's ``query_points`` writes it -- held still over every
      covered time, and ``conf`` is 0 throughout, so ``occ`` calls it occluded
      at every time: no prediction was made, and none is claimed;
    * ``gt`` and ``gt_vis_any`` are what a scored row carries: its trajectory
      at the covered times, and visibility reduced with ``any`` over the
      window's cameras;
    * ``query_points[:, 0]`` is the last covered time at or before its start.
      MVTracker's first-mode scorer evaluates AJ, OA and delta strictly after
      that index (metrics.py:117-127 at 4002795), which is exactly the covered
      frames after the start, wherever the start falls: on a covered time it
      is that time's index, as every scored row's is; between two (an odd
      frame at stride 2) it is the one before, which the track has not reached;
      past the window's last time it is T-1, and the row drops out of every
      subset for want of two visible frames from there (metrics.py:345).  The
      window starts at frame 0, so the index always exists.

    Lifted to metres by the scene's track upscaling factor, as every row is.
    """

    metric = float(scene.track_upscaling_factor)
    covered = sorted({int(value) for value in scene.slot_times.tolist()})
    trajectories = scene.trajectories_world.detach().cpu().to(torch.float32)
    track_count = int(trajectories.shape[1])
    # Integral by construction: build_anchor_correspondences refuses anything else.
    starts = torch.from_numpy(
        np.rint(scene.query_points[:, 0].detach().cpu().numpy()).astype(np.int64)
    )
    query_xyz = trajectories[starts, torch.arange(track_count)] * metric
    last_covered = (
        torch.searchsorted(torch.tensor(covered), starts, right=True) - 1
    ).to(torch.float32)
    predicted = query_xyz[None].expand(len(covered), -1, -1).clone()
    ground_truth = trajectories[covered] * metric
    visible = (
        scene.visibility.detach().cpu()[list(scene.cameras)][:, covered].any(dim=0)
    )
    confidence = torch.zeros((len(covered), track_count), dtype=torch.float32)
    queries = torch.cat([last_covered[:, None], query_xyz], dim=1)
    if columns is not None:
        rows = torch.as_tensor(admitted).detach().cpu().long()
        predicted[:, rows] = (
            torch.as_tensor(columns["predicted_positions"]).cpu().float()
        )
        ground_truth[:, rows] = (
            torch.as_tensor(columns["ground_truth_positions"]).cpu().float()
        )
        confidence[:, rows] = torch.as_tensor(columns["confidence"]).cpu().float()
        visible[:, rows] = torch.as_tensor(columns["visible_any_camera"]).cpu().bool()
        queries[rows] = torch.as_tensor(columns["query_points"]).cpu().float()
    return {
        "predicted_positions": predicted,
        "ground_truth_positions": ground_truth,
        "confidence": confidence,
        "query_points": queries,
        "visible_any_camera": visible,
    }


def _eval_anchor_rows(
    *,
    model,
    raw,
    scene,
    plan,
    alignment,
    slots,
    forward_kwargs: dict,
    eval_query_anchor_source: str,
    merge_synchronized_slots: bool,
):
    """One scene's extra held-out anchors: their record, bundle columns and rows.

    ``scene`` is the window anchored at the training spec's seated slots and
    ``raw`` its forward A, already scored; ``slots`` are the extra
    ``--eval_query_anchors`` slots, resolved against this plan's window on the
    scene's camera ids, behind the seated ones.

    * Correspondences are rebuilt on the window anchored at both, with the
      seated anchors a priority tier (:func:`build_anchor_correspondences`): an
      extra anchor receives only the queries no seated one can supervise, so
      every seated row, count and figure stays exactly what forward A scored.
    * An extra anchor that receives no query is dropped here, before any head
      pass, and stays in the record with ``head_pass`` false.
    * The kept ones run forward B: the same window anchored at them alone, so
      no seated anchor's field is computed twice. Its fields compose on forward
      A's pointmaps and Sim(3) -- the scene's one reconstruction and one
      alignment -- at the eval's anchor source, as the seated rows do.

    Returns ``(record, columns, rows)``. ``record`` is the scene's
    ``eval_anchors`` entry: the eligibility split of every anchor seated with
    the tier; per extra anchor, keyed ``camera:time`` like every per-anchor
    readout, its eligible and assigned counts and whether it ran a head pass;
    and for the ones that ran, the anchor error and ``base_ratio`` measured
    exactly as the seated anchors' are, against the same primary. ``columns``
    are their bundle columns (:func:`_prediction_columns`) and ``rows`` each
    row's trajectory index, both None when none ran.
    """

    from arc.training import (
        SparseCorrespondences,
        build_anchor_correspondences,
        gather_query_anchor_points,
        query_anchor_errors,
        reconstruction_drift_report,
        with_query_anchors,
    )
    # The one place a per-anchor readout key is formatted.
    from arc.training.sparse_tracking import _anchor_key

    seated = scene.query_anchors
    # Resolved on the scene's camera ids, in plan order: a clip set's plan names
    # view positions (BenchmarkClipSceneProvider), which only coincide with ids
    # when its view_ids are 0..V-1. Everywhere else the two are one tuple.
    extended = with_query_anchors(
        scene,
        seated
        + resolve_anchor_slots(
            slots, replace(plan, cameras=scene.camera_ids), adaptive=False
        ),
    )
    correspondences, eligibility = build_anchor_correspondences(
        extended, priority_anchor_count=len(seated)
    )
    per_anchor = eligibility["per_anchor"]
    extra = range(len(seated), len(extended.query_anchors))
    kept = [index for index in extra if per_anchor[index]["assigned"] > 0]
    record = {
        "eligibility": compact_eligibility(eligibility),
        "per_anchor": {
            _anchor_key(*extended.query_anchors[index]): {
                "eligible": per_anchor[index]["eligible"],
                "assigned": per_anchor[index]["assigned"],
                "head_pass": index in kept,
            }
            for index in extra
        },
        "anchor_error_m": {},
        "base_ratio": {},
    }
    if not kept:
        return record, None, None

    # The kept anchors' rows, renumbered onto the window anchored at them
    # alone. Rows arrive anchor-major and the renumbering is monotone, so
    # their order is kept.
    position = {index: renumbered for renumbered, index in enumerate(kept)}
    taken = correspondences.query_slots >= len(seated)
    eval_correspondences = SparseCorrespondences(
        trajectory_indices=correspondences.trajectory_indices[taken],
        query_slots=torch.tensor(
            [
                position[int(slot)]
                for slot in correspondences.query_slots[taken].tolist()
            ],
            dtype=torch.long,
        ),
        query_times=correspondences.query_times[taken],
        rows=correspondences.rows[taken],
        columns=correspondences.columns[taken],
    )
    kept_anchors = tuple(extended.query_anchors[index] for index in kept)
    eval_scene = with_query_anchors(scene, kept_anchors)

    # The same forward the seated anchors ran, refinement passes included; its
    # final field is what track_multi holds and what is scored.
    raw_b = model(eval_scene.views, force_no_output_conversion=True, **forward_kwargs)
    anchors, anchor_frame = gather_query_anchor_points(
        raw, eval_scene, eval_correspondences, source=eval_query_anchor_source
    )
    model_anchors = (
        anchors
        if anchor_frame == "model"
        else gather_query_anchor_points(raw, eval_scene, eval_correspondences)[0]
    )
    anchor_errors = query_anchor_errors(
        model_anchors, eval_scene, eval_correspondences, alignment
    )
    # Against the primary, as the seated anchors' ratios are: the drift report
    # measures every anchor's offset from the window's first anchor.
    base_ratio = reconstruction_drift_report(
        raw, with_query_anchors(scene, seated + kept_anchors), alignment
    )["base_ratio"]
    record["anchor_error_m"] = {
        key: _distance_summary(errors) for key, errors in anchor_errors.items()
    }
    record["base_ratio"] = {key: base_ratio[key] for key in anchor_errors}
    columns = _prediction_columns(
        raw_b,
        eval_scene,
        eval_correspondences,
        alignment,
        anchors,
        anchor_frame=anchor_frame,
        merge_synchronized_slots=merge_synchronized_slots,
    )
    return record, columns, eval_correspondences.trajectory_indices


def _count_by_frame(frames) -> dict:
    """``{"<frame>": count}`` in frame order, for the benchmark's per-scene counts."""

    counts = Counter(int(frame) for frame in frames)
    return {str(frame): counts[frame] for frame in sorted(counts)}


def _benchmark_scene_counts(scene, plan, admitted, rejected, *, skipped: bool) -> dict:
    """One benchmark scene's query accounting, by original start frame.

    ``admitted`` are the trajectory indices some anchor scored, ``rejected``
    the eligibility split of the anchor set that ran -- every other query, by
    the furthest stage it reached -- so admitted and unanchored sum to the
    scene's query count.  Start frames are original clip frames, not covered
    indices, so the queries a window cannot hold (odd frames at stride 2,
    frames past its end) show by name.
    """

    starts = np.rint(scene.query_points[:, 0].detach().cpu().numpy()).astype(np.int64)
    taken = np.zeros(starts.shape[0], dtype=bool)
    taken[torch.as_tensor(admitted).detach().cpu().numpy()] = True
    return {
        "scene": plan.seq_name,
        "query_count": int(starts.shape[0]),
        "skipped": bool(skipped),
        "admitted_by_start_time": _count_by_frame(starts[taken]),
        "unanchored_by_start_time": _count_by_frame(starts[~taken]),
        "unanchored_rejected": dict(rejected),
    }


def _scene_report_line(
    *,
    step,
    scene,
    plan,
    extra_seated: int,
    extra_run: int,
    seated_rows: int,
    extra_rows: int,
    benchmark: bool,
    seconds: float,
) -> str:
    """The per-scene line --eval_query_anchors and the benchmark print.

    ``anchors=<seated>+<extra run>/<extra seated>`` and ``rows=<seated
    rows>+<extra rows>``, then ``/<queries>`` on a benchmark, where every query
    is written: the measured cost of the extra anchors, scene by scene.
    """

    queries = f"/{int(scene.query_points.shape[0])}" if benchmark else ""
    return (
        f"eval step={step} scene={plan.seq_name} "
        f"anchors={len(scene.query_anchors)}+{extra_run}/{extra_seated} "
        f"rows={seated_rows}+{extra_rows}{queries} seconds={seconds:.1f}"
    )


def check_device_headroom(peak_bytes: int, *, step: int, max_fraction: float) -> None:
    """Fail with a number and a step index rather than a bare CUDA OOM."""

    if not torch.cuda.is_available() or peak_bytes <= 0:
        return
    # The current device, not device 0: under WORLD_SIZE > 1 each rank's peak is
    # its own GPU's, and the device was chosen by LOCAL_RANK before anything moved.
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    fraction = peak_bytes / total
    if fraction > max_fraction:
        raise RuntimeError(
            f"step {step}: peak {peak_bytes / 2**30:.1f} GiB is {fraction:.1%} of "
            f"the device's {total / 2**30:.1f} GiB, over --max_device_fraction "
            f"{max_fraction:.1%}. The committed window sits near this ceiling by "
            "design; lower --observation_budget, or lower the DPT head's "
            "frames_chunk_size for more recompute and a lower peak."
        )


def parse_query_anchor_slots(values, *, flag: str) -> tuple[tuple[int, int], ...]:
    """Parse ``VIEWSLOT:TIMESLOT`` pairs, preserving the caller's order.

    Rejected explicitly rather than coerced: a silently mis-parsed anchor would
    supervise the wrong observation and still produce plausible numbers.  Order
    is never normalized away, because it is stream-defining: the first anchor
    owns the scene Sim(3) and best-anchor assignment tiebreaks on anchor index,
    so ``1:0 0:0`` and ``0:0 1:0`` are different training streams.  ``flag``
    names the option the values came from, in every refusal.
    """

    pairs: list[tuple[int, int]] = []
    for value in values:
        parts = str(value).strip().split(":")
        # Plain ASCII decimals only. int() alone would admit '+1', ' 1 ',
        # '1_0' (ten!) and unicode digits -- every one either misleading or a
        # slot the user never typed.
        if len(parts) != 2 or not all(
            part.isascii() and part.isdigit() for part in parts
        ):
            raise ValueError(
                f"{flag} entries must look like VIEWSLOT:TIMESLOT, "
                f"with plain decimal slots, got {value!r}"
            )
        view_slot, time_slot = (int(part) for part in parts)
        if (view_slot, time_slot) in pairs:
            raise ValueError(
                f"{flag} {view_slot}:{time_slot} is listed more than once"
            )
        pairs.append((view_slot, time_slot))
    if not pairs:
        raise ValueError(
            f"{flag} must contain at least one VIEWSLOT:TIMESLOT pair"
        )
    return tuple(pairs)


def check_anchor_slots_seat(planned, anchor_slots, *, adaptive: bool) -> None:
    """The anchor spec must fit the planned stream, checked at submit time.

    View slots are already guaranteed by ``--min_views``; time slots are not --
    a step's window length is ``budget // views``, capped -- so an unseatable
    time slot would otherwise surface as an error at whatever step first plans
    a short window, hours into an allocation.  Pure arithmetic on the tally: no
    RNG, no GPU, no ``--output_dir``, so it runs under ``--plan_only`` and the
    verdict arrives at submit time.

    What "fits" means follows the spec's meaning.  **Strict**: every planned
    step seats every slot, because the provider raises on one that does not.
    **Adaptive**: the provider drops what a step cannot seat, so the same rule
    would veto the flag's whole purpose.  Two weaker ones replace it, and
    together they still refuse everything the strict rule caught for a reason:

    * every declared slot seats on at least one planned step -- a slot no step
      can seat is a typo, and adaptive would otherwise leave it silently inert
      for the entire run rather than reporting it;
    * at least one declared slot seats on *every* planned step -- otherwise
      some step drops all of them, and an empty anchor tuple dies inside
      ``build_scene`` mid-run.  ``0:0`` satisfies this for free.
    """

    if not adaptive:
        for plan in planned:
            for view_slot, time_slot in anchor_slots:
                if view_slot < len(plan.cameras) and time_slot < len(plan.times):
                    continue
                raise ValueError(
                    f"--query_anchors {view_slot}:{time_slot} does not fit "
                    f"step={plan.step} scene={plan.seq_name!r}, which seats "
                    f"{len(plan.cameras)} views x {len(plan.times)} times. Slots "
                    "are relative to each step's own window, and the spec must fit "
                    "every planned step"
                )
        return

    # One pass, both facts per slot: dict rather than two comprehensions over
    # `planned`, which at ~69k plans would walk the tally once per slot.
    seats_somewhere = dict.fromkeys(anchor_slots, False)
    seats_everywhere = dict.fromkeys(anchor_slots, True)
    for plan in planned:
        for slot in anchor_slots:
            view_slot, time_slot = slot
            if view_slot < len(plan.cameras) and time_slot < len(plan.times):
                seats_somewhere[slot] = True
            else:
                seats_everywhere[slot] = False

    unseatable = [slot for slot, seats in seats_somewhere.items() if not seats]
    if unseatable:
        listed = " ".join(f"{view}:{time}" for view, time in unseatable)
        raise ValueError(
            f"--query_anchors {listed} seats on none of the {len(planned)} "
            "planned steps, so --adaptive_query_anchors would drop it at every "
            "one and it would supervise nothing. Slots are relative to each "
            "step's own window; the widest planned step seats "
            # default=0 so an empty tally reports rather than dying on max()'s
            # own "empty sequence" -- main() refuses that case before reaching
            # here, but this function is callable on its own.
            f"{max((len(plan.cameras) for plan in planned), default=0)} views x "
            f"{max((len(plan.times) for plan in planned), default=0)} times"
        )
    if not any(seats_everywhere.values()):
        raise ValueError(
            f"no --query_anchors slot seats on all {len(planned)} planned "
            "steps, so some step would drop every one of them and resolve to no "
            "anchor at all. Under --adaptive_query_anchors the spec needs at "
            "least one slot every step can seat; 0:0 always can, because "
            "--min_views is at least 1 and every planned step seats a time"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Train 4RC temporal tracking by replaying an MVTracker sample manifest "
            "(--manifest) or by sampling a packed scene pool (--scene_pool)"
        )
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help=(
            "MVTracker manifest.jsonl to replay, in file order. Exactly one of "
            "--manifest and --scene_pool is required. A --resume compares the "
            "steps it plans, not the path: a changed planned step is refused, "
            "and rows appended since resume with a warning unless the run "
            "already wrapped past the old end and the new rows plan steps. A "
            "checkpoint written before the steps were stored resumes with a "
            "warning"
        ),
    )
    parser.add_argument(
        "--observation_budget",
        type=int,
        default=DEFAULT_OBSERVATION_BUDGET,
        help=(
            "Maximum cameras x times per step. Peak memory depends only on this "
            "product, not on how it splits, so it is the one knob that bounds a "
            "step's footprint (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=DEFAULT_STRIDE,
        help=(
            "Frames between consecutive selected times. Fixed for the whole run "
            "so embedding row k always means k*stride frames after the anchor; a "
            "run at a different stride trains a different embedding and its "
            "patch is not loadable here (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--max_time_indices",
        type=int,
        default=DEFAULT_MAX_TIME_INDICES,
        help="Rows in the time-index embedding (default: %(default)s)",
    )
    parser.add_argument(
        "--min_views",
        type=int,
        default=2,
        help=(
            "Records with fewer views are skipped. Below two there is no "
            "synchronized cross-view pair, so the run cannot measure the thing "
            "temporal indexing exists for (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--query_anchors",
        nargs="+",
        default=["0:0"],
        metavar="VIEWSLOT:TIMESLOT",
        help=(
            "Observations owning a dense query field, as relative slot pairs "
            "into each replayed step's ordered view list and time window -- "
            "not absolute CAMERA:TIME pairs, because "
            "every step has its own cameras and times. In priority order; the "
            "first is primary and owns the scene Sim(3). Every planned step "
            "must seat every slot: view slots are validated against "
            "--min_views, the only per-step floor on how many views a step "
            "seats, and time slots against every planned step's own window, at "
            "plan time -- see --adaptive_query_anchors to relax that to a "
            "per-step ceiling instead. Each query is supervised "
            "once, from the anchor it fits best. Default %(default)s is "
            "exactly the single-anchor behaviour every archived run trained "
            "under"
        ),
    )
    parser.add_argument(
        "--adaptive_query_anchors",
        action="store_true",
        help=(
            "Treat --query_anchors as a per-step ceiling rather than a per-run "
            "contract: a step that cannot seat a slot drops it instead of "
            "vetoing the whole run. The manifest's steps carry 1-6 views, so "
            "under the contract one 2-view step refuses camera slot 3 for the "
            "entire stream, and the only way to get four camera anchors is "
            "--min_views 4, which deletes a quarter of the replayable rows. "
            "Survivors keep spec order, so the first one a step seats is "
            "primary and owns its Sim(3), and the realized counts land in "
            "run_summary.json. Off, the default, is exactly today's behaviour"
        ),
    )
    parser.add_argument(
        "--exclude_data_root",
        action="append",
        default=[],
        metavar="PATH",
        help=(
            "Skip records whose data_root matches, repeatable. A run's "
            "static-pretraining epoch draws from other datasets and is marked by "
            "nothing else; these are replayable rows this trainer declines, not "
            "damage, and they are counted separately"
        ),
    )
    parser.add_argument(
        "--max_unreplayable_fraction",
        type=float,
        default=DEFAULT_MAX_UNREPLAYABLE_FRACTION,
        help=(
            "Abort if more than this share of considered records are "
            "unreplayable. Deliberate exclusions leave both sides of the ratio, "
            "so excluding a large epoch cannot mask real damage "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--plan_only",
        action="store_true",
        help=(
            "Report what every step would select and exit. Needs no GPU, no "
            "checkpoint and no scene data"
        ),
    )
    parser.add_argument(
        "--max_records",
        type=int,
        default=None,
        help=(
            "Plan only the first N records; for eyeballing a long manifest "
            "(manifest mode only: a sampled plan is exactly --num_steps long). "
            "A --resume compares the steps the kept rows plan, as for --manifest: "
            "raising it on a run that has not wrapped resumes like an append"
        ),
    )
    parser.add_argument("--json_out", help="Write the plan report as JSON")

    pool = parser.add_argument_group(
        "scene pool",
        "Train WITHOUT a manifest: sample scenes, view sets and world transforms "
        "from a packed pool the way MVTracker's loader draws them, and plan them "
        "with the same planner. The pool is read through <pool>/pool_index.json",
    )
    pool.add_argument(
        "--scene_pool",
        metavar="DIR",
        default=None,
        help=(
            "Packed scene pool to sample from: the directory a manifest row names "
            "as data_root, holding <scene>.zip archives or scene directories. "
            "Needs DIR/pool_index.json (see --build_pool_index). Exactly one of "
            "--manifest and --scene_pool is required"
        ),
    )
    pool.add_argument(
        "--sampler_seed",
        type=int,
        default=None,
        help=(
            "Seed of the sampler's own RandomState, which decides the whole "
            "stream: epoch order, view counts, view sets and transforms. Part of "
            "the checkpoint's refused resume identity (default: --seed)"
        ),
    )
    pool.add_argument(
        "--view_count_weights",
        metavar="COUNT:WEIGHT,...",
        default=None,
        help=(
            "Per-step view-count distribution. Per scene, the counts above the "
            "scene's own view count are dropped and the rest renormalised, so the "
            "weights need not sum to one, and a scene no listed count fits is "
            "skipped that epoch. A listed count below --min_views is refused, "
            "because the planner would skip every step drawn at it. '1:1.0' with "
            "--min_views 1 is the single-view control; "
            "'1:0.20,2:0.10,3:0.10,4:0.25,5:0.10,6:0.25' with --min_views 1 is "
            "MVTracker's own draw, monocular mass included "
            f"(default: {DEFAULT_VIEW_COUNT_WEIGHTS}, that draw at --min_views 2)"
        ),
    )
    pool.add_argument(
        "--transform_probability",
        type=float,
        default=None,
        help=(
            "Share of sampled steps carrying a world transform, drawn as "
            "MVTracker draws it: scale U(0.8, 1.5), rotation about x then y, each "
            "U(-15, 15) degrees. The values are drawn for every step and this "
            "only decides whether a step carries them, so two runs differing in "
            "it see the same scenes and views (default: 1.0, as every replayed "
            "manifest row carries one)"
        ),
    )
    pool.add_argument(
        "--extra_pool",
        metavar="DIR",
        default=None,
        help=(
            "A second pool mixed into the --scene_pool stream: dump-format clips "
            "(meta.npz, depth_full.npz and frames.zip in <clip>/ or at the root of "
            "<clip>.zip), listed by name. Each step draws from it with probability "
            "--extra_pool_weight, from its own epoch shuffle; needs "
            "DIR/pool_index.json (see --build_pool_index). Refused beside --manifest"
        ),
    )
    pool.add_argument(
        "--extra_pool_weight",
        type=float,
        metavar="P",
        default=None,
        help=(
            "Per-step probability of drawing from --extra_pool, in (0, 1]; "
            "required with it. Part of the checkpoint's refused resume identity"
        ),
    )
    pool.add_argument(
        "--build_pool_index",
        action="store_true",
        help=(
            "Action: scan each pool given -- --scene_pool and/or --extra_pool -- "
            "once on CPU, write DIR/pool_index.json (names in the pool's order, view "
            "count per scene, a content hash) and exit. Sampling refuses a pool "
            "without it, which is what keeps --plan_only reading no scene data. An "
            "extra-pool clip that seats none of --view_count_weights' counts (the "
            "default if not given) is refused, naming it"
        ),
    )
    pool.add_argument(
        "--check_clips",
        action="store_true",
        help=(
            "With --extra_pool --build_pool_index: also check every clip against "
            "the format contract while indexing -- meta.npz in full, "
            "depth_full.npz's shape from its header, the frames.zip member list, at "
            "least the 24-frame planned window -- and write no index if one fails. "
            "Off by default: the converter checks every clip as it writes it"
        ),
    )
    pool.add_argument(
        "--sampler_from_manifest",
        metavar="PATH",
        default=None,
        help=(
            "Diagnostic, not a training mode: feed every planned row of this "
            "manifest -- its scene, views, frame_start and transform -- through "
            "the sampler's record builder and check that the result plans field "
            "for field as the manifest replay does. Takes neither --manifest nor "
            "--scene_pool; exits 1 on any difference"
        ),
    )

    training = parser.add_argument_group("training")
    training.add_argument(
        "--checkpoint_dir",
        help=(
            "Released 4RC weights to start from: a directory or a Hub id. A "
            "--resume compares them by a hash of the config.json and "
            "model.safetensors the load reads, not by the path (a Hub id is "
            "hashed over the files it resolves to), and refuses a different "
            "base; a checkpoint written before the hash was stored resumes with "
            "a warning instead. The patch loaders of inference.py and "
            "eval/track/launch.py refuse a different base the same way"
        ),
    )
    training.add_argument(
        "--output_dir",
        help=(
            "Checkpoints, logs and run_summary.json. A run without --resume "
            "refuses one that already holds another run's train_state.pt or a "
            "non-empty history.jsonl, which it would overwrite or append to"
        ),
    )
    training.add_argument(
        "--num_steps",
        type=int,
        default=20000,
        help=(
            "Micro-steps to train. With --manifest the loop replays "
            "plans[step %% len(plans)]; with --scene_pool the sampled plan is "
            "exactly this long, so give the --plan_only pass the training value. "
            "Under WORLD_SIZE > 1 each step trains WORLD_SIZE scenes, one per "
            "rank, from a WORLD_SIZE-fold draw -- give the --plan_only pass the "
            "same WORLD_SIZE (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--warmup_steps",
        type=int,
        default=500,
        help="Linear warmup before the cosine decay begins (default: %(default)s)",
    )
    training.add_argument(
        "--grad_accum",
        type=int,
        default=1,
        help=(
            "Micro-steps averaged into one optimizer step. Every step count on "
            "this CLI stays in MICRO-steps (one manifest row each): the "
            "optimizer takes ceil(num_steps/N) steps and warms up over "
            "ceil(warmup_steps/N) of them, so at N=8 the default 500-row warmup "
            "is only 63 optimizer steps -- raise --warmup_steps if that is "
            "shorter than you meant. Prefer num_steps, eval_every and "
            "save_every divisible by N (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--lr",
        type=float,
        default=1e-5,
        help=(
            "Peak learning rate of the decoder group: the motion decoder (with "
            "its refiner when --refine_iters trains it), the track head and any "
            "trained depth or camera injection. The other groups default from "
            "it: --embedding_lr to it, --encoder_lr to 0.1 x it, --geometry_lr to "
            "the encoder blocks' rate. AdamW without weight decay; the warmup and "
            "cosine schedule scales every group's rate by the same factor. Must "
            "be finite and positive. A --resume keeps the checkpoint's base "
            "rates, and only warns when this or another rate flag changed them; "
            "run_summary.json records the base rates the run trained under "
            "(default: %(default)s)"
        ),
    )
    training.add_argument(
        "--embedding_lr",
        type=float,
        default=None,
        help=(
            "Rate of the time-index table's own optimizer group; must be finite "
            "and positive. Default: --lr. A --resume keeps the checkpoint's rate, "
            "as for --lr"
        ),
    )
    training.add_argument(
        "--time_embedding_init",
        choices=("zeros", "orthogonal"),
        default="orthogonal",
        help=(
            "How to re-seed the time-index embedding after loading. 'orthogonal' "
            "writes mutually orthogonal rows scaled to the checkpoint's time "
            "token, so the indices are distinct from step 0; 'zeros' keeps the "
            "constructor state, under which the table cannot grow into a signal "
            "within a short run (AdamW moves each weight by about lr per step)."
        ),
    )
    training.add_argument(
        "--time_embedding_init_scale",
        type=float,
        default=0.3,
        help=(
            "Row norm of the orthogonal init as a fraction of ||time_token||. "
            "The init-scale sweep settled the usable band at 0.2-0.4: neutrality "
            "breaks between 0.7 and 1.0, and same-index cross-view disagreement "
            "degrades at 0.5 and above (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--encoder_lr",
        type=float,
        default=None,
        help=(
            "Default 0.1 x --lr; low because the geometry heads read these "
            "features, pretrained against them and frozen under every preset "
            "but the geometry one. Must be finite and positive"
        ),
    )
    training.add_argument(
        "--geometry_lr",
        type=float,
        default=None,
        help=(
            "Rate of the geometry heads' own optimizer group -- DualDPT's depth "
            "path and CameraDec without its fov head -- under --freeze_mode "
            "temporal_tracking_global_attention_geometry, the one preset that "
            "trains them; refused under any other. Default: the encoder blocks' "
            "rate (--encoder_lr, else 0.1 x --lr), since they are pretrained "
            "weights, not fresh capacity. Must be finite and positive"
        ),
    )
    training.add_argument(
        "--min_lr_scale",
        type=float,
        default=0.0,
        help="Cosine floor as a fraction of the base rate (default: %(default)s)",
    )
    training.add_argument(
        "--grad_clip",
        type=float,
        default=1.0,
        help=(
            "Largest total gradient norm, over every trainable parameter at "
            "once, applied once per optimizer step to the gradient averaged over "
            "the --grad_accum window (and across ranks under WORLD_SIZE > 1). "
            "Must be finite and positive. A --resume that changes it is refused; "
            "a checkpoint written before it was stored resumes with a warning "
            "instead. history.jsonl records the norm before clipping as "
            "gradient_norms.clipped_total (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--huber_delta_m",
        type=float,
        default=0.05,
        help=(
            "Huber knee in metres: quadratic below, linear above. The one knee of "
            "the position term, of the sync, velocity, point and confidence "
            "terms, and of the held-out losses. A --resume that changes it is "
            "refused; a checkpoint written before the knee was stored resumes "
            "with a warning instead, since any value could have trained it "
            "(default: %(default)s)"
        ),
    )
    training.add_argument(
        "--sync_weight",
        type=float,
        default=0.0,
        help=(
            "Weight of the dense synchronized-pair consistency term: same-time "
            "observation slots owe identical displacement fields at every pixel. "
            "0 (the default) skips the term entirely, keeping archived runs "
            "reproducible. The term builds a dense difference over every "
            "synchronized pair on each head pass (once per anchor at "
            "--refine_iters 1, K times per anchor at K > 1); measured on 6-view "
            "steps it peaks under 1 GiB, intermediates and backward buffers "
            "included, all freed by that pass's own backward."
        ),
    )
    training.add_argument(
        "--merge_synchronized_slots",
        action="store_true",
        help=(
            "Pool the track head's cross-attention keys by time index: for "
            "each of the window's T times, the anchor's query row attends over "
            "ALL cameras' patch tokens of that instant (each camera's block "
            "prefixed by that slot's encoder camera token -- an existing "
            "per-slot activation, so no new parameter and the released "
            "checkpoint loads unchanged) and the head emits ONE displacement "
            "field per time instead of one per observation slot. Cross-view "
            "correspondence then happens in attention rather than being "
            "penalised after the fact, which is why --sync_weight is refused "
            "alongside it: the merged head leaves no synchronized slot pair "
            "for that term to compare. Targets reduce to per-time (visibility "
            "by any-camera), the velocity term pairs adjacent times directly, "
            "and eval bundles are written per time with no camera fusion "
            "step -- the model is trained on the quantity it is scored on. "
            "Off, the default, is exactly today's behaviour."
        ),
    )
    training.add_argument(
        "--depth_input",
        action="store_true",
        help=(
            "Feed each view's depth map to the encoder: resampled to the model "
            "grid by the same index gather the anchor pointmaps use, encoded "
            "as depth/--kubric_max_depth in (0, 1] plus a validity channel, "
            "with non-finite, non-positive and beyond---kubric_max_depth "
            "entries zeroed in both channels -- the same invalidation the "
            "loader already applies to the label depth. Metric scale kept; no "
            "per-view normalisation. Added to the RGB patch tokens through a "
            "zero-initialised patch conv, so the released checkpoint loads "
            "bit-identically and one checkpoint runs with the flag on or off. "
            "Off, the default, is exactly today's behaviour."
        ),
    )
    training.add_argument(
        "--camera_input",
        action="store_true",
        help=(
            "Feed each view's ground-truth camera to the encoder: an 11-vector "
            "(camera-to-world pose encoding plus the model-grid principal "
            "point) added into the camera token through a zero-initialised "
            "projection; no new token slot. NOTE the injected pose also changes "
            "the camera decoder's OUTPUT (pose_enc -> predicted "
            "pointmaps -> Sim(3) -> the query anchor), so this arm's gain does "
            "not arrive purely through the track head: score it ALSO with "
            "--eval_query_anchor_source gt_depth so the anchor path and the "
            "track-head path separate. Off, the default, is exactly today's "
            "behaviour."
        ),
    )
    training.add_argument(
        "--refine_iters",
        type=int,
        default=1,
        help=(
            "Unrolled track refinement: run the motion decoder (all four taps) "
            "and the track head this many times per anchor on the same encoder "
            "taps, each pass conditioning the query patch tokens on the "
            "previous pass's displacement field (detached) through a "
            "zero-initialised patch conv plus a 16-nearest-neighbour "
            "correlation read into the model's OWN predicted point cloud -- "
            "MVTracker's mechanism, which it runs at iters=4 for training and "
            "for its Hydra-path eval (the hubconf predictor defaults to 6). "
            "Every pass is supervised by the same sparse loss, discounted by "
            "--refine_gamma so later passes weigh more, and backwarded on its "
            "own so only one head graph is ever alive. 1, the default, is "
            "exactly today's behaviour: one pass, the refiner frozen, no extra "
            "term. The held-out eval runs the same count and scores every pass "
            "(iteration_position_losses), as does the step record "
            "(iteration_losses). Refused on resume alongside --refine_gamma, "
            "so this lever needs a fresh run, never a resume of a one-pass arm "
            "(default: %(default)s)"
        ),
    )
    training.add_argument(
        "--refine_gamma",
        type=float,
        default=DEFAULT_REFINE_GAMMA,
        help=(
            "Discount over the per-pass losses under --refine_iters K: pass i "
            "is weighted gamma**(K-1-i)/K, MVTracker's sequence_loss_3d at its "
            "default 0.8, so the final pass weighs most and each pass is "
            "trained to improve on the last; the division is by K, not by the "
            "weight sum. Inert at --refine_iters 1, where the single weight is "
            "exactly 1.0. Refused on resume like the loss weights: it "
            "reweights the objective, and the reported loss -- the final "
            "pass's Huber -- would not show the switch (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--query_anchor_source",
        choices=QUERY_ANCHOR_SOURCES,
        default="predicted",
        help=(
            "The query anchor every training step composes the predicted "
            "displacement on. Training against a ground-truth anchor is what "
            "measures what correct geometry is worth: a head trained against "
            "its own anchor compensates it, so swapping a ground-truth anchor "
            "in at eval time measures that compensation instead. 'predicted' "
            "is the model's own reconstruction, exactly today's step; "
            "'query_position' is the "
            "tracked point's true position at its query time; 'gt_depth' is "
            "the loaded depth map -- ground truth under the default "
            "--dataset_name -- unprojected through the ground-truth camera at "
            "the anchor pixel, what MVTracker receives. The anchor stays "
            "detached, so no gradient reaches the reconstruction through it "
            "(only --point_weight trains DualDPT and CameraDec), and the refiner "
            "under --refine_iters "
            "keeps reading the model's own cloud. The held-out eval scores on "
            "the same source unless --eval_query_anchor_source says otherwise; "
            "inference has no ground truth, so score a ground-truth-trained "
            "run with --eval_query_anchor_source predicted as well. Refused on "
            "resume: it changes what the loss is computed against "
            "(default: %(default)s)"
        ),
    )
    training.add_argument(
        "--velocity_weight",
        type=float,
        default=0.0,
        help=(
            "Weight of the supervised velocity term -- the second half of the "
            "paper's Eq. 8, the first temporal derivative of the displacement "
            "field. Differenced along ONE CAMERA's own sequence (Eq. 8 is a "
            "monocular objective, and cross-camera pairs would fold the "
            "synchronized-consistency residual in, making this weight "
            "unreadable against --sync_weight). 0 (the default) skips the term "
            "entirely, keeping archived runs reproducible. Costs no new model "
            "output: the base geometry cancels in the difference, so it reads "
            "the same sparse positions the Huber does. Note the quantity is "
            "metres PER INDEX STEP, so at --stride 2 it is a two-frame "
            "displacement and is not comparable with a stride-1 run's. Its "
            "residual is reported in the held-out eval whatever this is set to, "
            "so read velocity_error_m at weight 0 first."
        ),
    )
    training.add_argument(
        "--point_weight",
        type=float,
        default=0.0,
        help=(
            "Weight of the point term, the one loss that trains the "
            "reconstruction: every slot's predicted depth unprojected through "
            "its predicted camera (intrinsics detached -- the focal length is "
            "not trained), mapped into the stored world through the step's "
            "detached Sim(3) and compared with the ground-truth points by the "
            "position term's Huber in metres (--huber_delta_m), one mean over "
            "the valid pixels of every slot. Requires --freeze_mode "
            "temporal_tracking_global_attention_geometry, which in turn requires "
            "a positive weight; the track loss still sends no gradient into the "
            "reconstruction. Under --depth_input or --camera_input the encoder "
            "receives the very ground truth this term supervises, so the heads "
            "can learn to copy it: such an arm measures oracle geometry, not the "
            "reconstruction. 0 (the default) builds nothing, exactly today's "
            "step. Refused on resume like the other loss weights."
        ),
    )
    training.add_argument(
        "--confidence_weight",
        type=float,
        default=0.0,
        help=(
            "Weight of the DUSt3R-style confidence-weighted regression term. "
            "0 (the default) trains positions only, exactly as before the term "
            "existed, so archived runs stay reproducible. Note the two terms have "
            "very different natural scales -- the confidence term carries an "
            "alpha*log(conf) that is order hundreds when confidence is order "
            "hundreds, against a position loss of order 0.03 -- so 1.0 is not "
            "'equal weight'. Start small and read loss_breakdown in history.jsonl. "
            "The forward computes conf_track_multi at any weight -- one fp32 value "
            "per output row and pixel, about 35 MiB at the committed "
            "48-observation window, fewer rows under --merge_synchronized_slots. "
            "At weight 0 nothing backwards it, so each head pass drops it before "
            "its backward: held, its graph would keep the track head's per-row "
            "checkpoints alive, with the four motion-decoder outputs they "
            "recompute from (about 1.07 GiB fp32 at that window), through the "
            "rest of that pass's backward -- the decoder's and, on a step "
            "without a cut (one anchor, --refine_iters 1, --point_weight 0), "
            "the encoder's. A nonzero weight keeps it until that pass's backward "
            "has returned; the backward runs its graph, which frees the "
            "checkpoints with the head's part, and the term adds only its "
            "sparse tensors and, during that backward, dense gradients about "
            "twice conf_track_multi's size, so it is no memory risk."
        ),
    )
    training.add_argument(
        "--confidence_alpha",
        default="auto",
        help=(
            "Log-confidence regularizer weight. 'auto' (the default) resolves it to "
            "mean(initial confidence) * mean(initial error), which puts the term's "
            "optimum conf*=alpha/err at the released checkpoint's operating point so "
            "confidence is re-ordered without being level-shifted. Downstream "
            "occlusion thresholds confidence absolutely, so the level matters. "
            "Resolved once, at the first active anchor of the first executed step, "
            "and then frozen for the run and carried across --resume: a target that "
            "moved every step would not be one the optimizer could descend."
        ),
    )
    training.add_argument(
        "--freeze_mode",
        # The presets Arc.set_freeze accepts besides 'none', which this trainer
        # cannot run, and the same three its trainable-set table keys. A typo,
        # or 'none', dies here instead of after the checkpoint load.
        choices=Arc.TEMPORAL_FREEZE_MODES,
        default="temporal_tracking_global_attention",
        help=(
            "Which parameters train: temporal_tracking (the time table, motion "
            "decoder and track head), temporal_tracking_global_attention (plus "
            "the encoder's global-attention blocks), or "
            "temporal_tracking_global_attention_geometry (the global-attention "
            "set plus DualDPT's depth path and CameraDec without its fov head, "
            "trained by --point_weight alone: the two flags require each "
            "other) (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--precision",
        choices=("32", "16-mixed", "bf16-mixed"),
        default="bf16-mixed",
        help=(
            "CUDA autocast of the forward passes: bf16-mixed (bfloat16), "
            "16-mixed (float16 with a GradScaler, whose skip of an overflowing "
            "step never runs: the finite-gradient check stops the run first) or "
            "32 (no autocast). A --resume that changes it is refused, and so is "
            "16-mixed under WORLD_SIZE > 1 (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--seed",
        type=int,
        default=0,
        help=(
            "Seeds Python's, NumPy's and torch's global RNGs and the time-index "
            "table's orthogonal init. With --scene_pool it also seeds the sampler "
            "unless --sampler_seed is given, and a --resume refuses a changed "
            "sampler seed (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--save_every",
        type=int,
        default=1000,
        help=(
            "Write train_state.pt every this many micro-steps, at the next "
            "optimizer-step boundary under --grad_accum. The run's end, or a stop "
            "on SIGUSR1/SIGTERM, writes it too, but an exception or guard abort "
            "does not; 0 leaves only that last write, so a run that aborts writes "
            "no train_state.pt (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--resume",
        help=(
            "Trainer checkpoint to continue from. Deliberately explicit: "
            "auto-resuming from the lexicographically highest file in an output "
            "directory has already caused problems on the MVTracker side"
        ),
    )
    training.add_argument(
        "--max_device_fraction",
        type=float,
        default=DEFAULT_MAX_DEVICE_FRACTION,
        help=(
            "Fail if a step's peak crosses this fraction of device memory "
            "(default: %(default)s). The committed window runs near it by design"
        ),
    )
    training.add_argument(
        "--encoder_local_checkpointing",
        action="store_true",
        help=(
            "Also activation-checkpoint the encoder's local-attention blocks, "
            "26 of the 40 at alt_start=13. In training only the 13 after block 13 "
            "hold a graph (all 26 under --depth_input, whose patch embedding "
            "trains), and they hold most of what the encoder retains: measured on "
            "CPU in fp32 with the full ViT-g on two frames of 280 x 504 (height x "
            "width), without --depth_input (which frees more), retained "
            "activations fell from 1973 to 296 MiB, about 6.7x. Under the default "
            "bf16-mixed, at the default 48-observation window, an estimated 4-5x: "
            "the checkpointed inputs stay fp32 while most of what those blocks "
            "saved is bf16 (not measured on CUDA). The 14 global-attention blocks "
            "are already checkpointed in training mode whether this is set or "
            "not. Recomputing costs one extra forward over the blocks that hold a "
            "graph: under a third of one encoder forward (under two thirds with "
            "--depth_input), and less the more observations a step holds, since a "
            "local block attends within its frame and a global one across all of "
            "them -- by FLOP count about an eighth at the default 48-observation "
            "window of 378 x 504 frames (a quarter with --depth_input). NOT of a "
            "step: a step is forward plus a backward "
            "running roughly twice forward, across the motion decoder and track "
            "head as well (the depth head, DualDPT, and the camera head add a "
            "forward only, outside the geometry preset), so the step-level cost "
            "is a small fraction of that. May be switched on "
            "across a --resume, which warns and continues rather than refusing, "
            "so an out-of-memory run can be rescued from its last checkpoint "
            "instead of restarted. Off, the default, is exactly today's behaviour"
        ),
    )
    training.add_argument(
        "--scene_cache",
        type=int,
        default=1,
        help=(
            "How many built training windows to keep for reuse, keyed on scene, "
            "cameras, times and world transform and evicted oldest first; at "
            "least 1. run_summary.json counts the hits and misses "
            "(default: %(default)s)"
        ),
    )
    training.add_argument(
        "--collective_timeout_minutes",
        type=int,
        default=DEFAULT_COLLECTIVE_TIMEOUT_MINUTES,
        help=(
            "Under WORLD_SIZE > 1: how long a rank may wait inside one collective "
            "before the process group aborts. Rank 0 runs the held-out eval, its "
            "visual dump and every checkpoint write alone while the other ranks "
            "wait at their next collective, so this bounds those too; NCCL's own "
            "default of 10 minutes does not. Inert at one rank "
            "(default: %(default)s)"
        ),
    )
    training.add_argument(
        "--max_scene_skip_fraction",
        type=float,
        default=0.02,
        help=(
            "Abort if more than this share of steps cannot load their scene "
            "(default: %(default)s). Skipping absorbs a few degenerate scenes; "
            "above this the root is wrong and the run would otherwise advance "
            "its counter for days while recording no gradients"
        ),
    )
    training.add_argument(
        "--max_unsupervisable_fraction",
        type=float,
        default=0.02,
        help=(
            "Abort if more than this share of attempted steps load a scene they "
            "cannot supervise -- no seated anchor reaches a query, or the step's "
            "reconstruction cannot be aligned to the scene (too few usable or "
            "collinear points for the Sim(3)) -- (default: %(default)s). Such "
            "steps are skipped and recorded with their reason. One such scene is "
            "degenerate; a stream of them is an anchor spec that does not fit the "
            "data, or a broken model, and the run would otherwise advance for days "
            "recording no gradient"
        ),
    )
    training.add_argument(
        "--max_consecutive_scene_skips",
        type=int,
        default=10,
        help=(
            "Abort after this many scene loads fail back to back (default: "
            "%(default)s). Needs no denominator, so it catches a broken root "
            "within a few steps rather than waiting for a rate to be meaningful"
        ),
    )
    training.add_argument(
        "--dataset_name",
        default="kubric-multiview-v3",
        help=(
            "Dataset name MVTracker parses its loading options from -- the depth "
            "source and depth noise among them -- parsed by MVTracker's own "
            "parser before the model load, so a name it refuses is refused there. "
            "It no longer decides which cameras a step sees: the provider loads "
            "every view and indexes the record's own. A --resume that changes it "
            "is refused; a checkpoint written before it was stored resumes with a "
            "warning instead (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--size",
        type=int,
        default=512,
        help=(
            "Working resolution, cut as upstream's load_images cuts it: above 392 "
            "the long side is resized to this and the frame centre-cropped to "
            "whole 14-pixel patches, a square frame to 4:3 (504 wide by 378 high "
            "at 512). That 4:3 crop exists only when size // 14 is a multiple of "
            "4. At 392 or below the short side is resized to it and the crop is "
            "square. A size whose crop of a square frame (Kubric's are square) is "
            "not a whole number of patches on both axes is refused when the flags "
            "are parsed: above 392, any whose size // 14 is not a multiple of 4 "
            "(518 included); at 392 or below, any whose crop, the size rounded "
            "down to even, is not a multiple of 14 (256 and 384 included). Every "
            "scene the run loads uses it. A --resume "
            "that changes it is refused; a checkpoint written before it was "
            "stored resumes with a warning instead (default: %(default)s)"
        ),
    )
    training.add_argument(
        "--min_shared_queries",
        type=int,
        default=64,
        help=(
            "Skip a step whose scene has a smaller eligible track pool than "
            "(default: %(default)s) -- too small to be worth a step. A real "
            "scene's pool is thousands, so this catches a broken scene rather "
            "than trimming a distribution; 0 never skips. A --resume that "
            "changes it is refused; a checkpoint written before it was stored "
            "resumes with a warning instead"
        ),
    )
    training.add_argument(
        "--kubric_max_depth",
        type=float,
        default=24.0,
        help=(
            "Depth beyond which the loader marks depth invalid, in the scene's "
            "stored units rather than metres: Kubric units; on an "
            "--eval_benchmark_clips set, its traj3d_world's units (DexYCB's "
            "are metres x6, so 24 is 4 m; Panoptic's are metres x2.5, so 24 "
            "is 9.6 m). Mirrors the "
            "paired run's configs/train.yaml datasets.train.kubric_max_depth; "
            "a --manifest replay reads the paired run's resolved value from "
            ".hydra/config.yaml beside the manifest and refuses another cap "
            "(a warning when that file is absent). "
            "MVTracker's loader defaults to 1000 whenever it is built without "
            "training args, which is every replay, and the difference is silent "
            "-- it moves geometry and labels rather than appearance "
            "(default: %(default)s)"
        ),
    )

    evaluation = parser.add_argument_group("held-out eval")
    evaluation.add_argument(
        "--eval_every",
        type=int,
        default=500,
        help=(
            "Steps between held-out evals; 0 switches the eval off, and with it "
            "every read of --val_scenes_file. Pinned to MVTracker's "
            "CURVE_EVAL_FREQ so the two curves overlay step for step "
            "(default: %(default)s)"
        ),
    )
    evaluation.add_argument(
        "--val_scenes_file",
        help=(
            "JSON list of held-out scene names: distinct, non-empty strings. "
            "Unless --eval_benchmark_clips replaces it or --eval_every is 0, it "
            "is read, and each name looked up in the pool at --val_data_root, "
            "before the model load, so a malformed list or a name the pool "
            "lacks is refused there"
        ),
    )
    evaluation.add_argument(
        "--val_data_root",
        help=(
            "Directory the held-out scenes sit directly under -- the same kind of "
            "resolved path a manifest row's data_root carries, not a split root. "
            "Required whenever --val_scenes_file is given"
        ),
    )
    evaluation.add_argument(
        "--val_cameras",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3],
        help=(
            "Cameras for the held-out window; kubric-multiview-v3-views0123. "
            "For --eval_benchmark_clips only their count matters: the window "
            "takes each clip's views by position, and a clip's view_ids name "
            "its cameras. "
            "Under --adaptive_query_anchors this count also caps the eval's "
            "anchors, because the window drops every slot it cannot seat, so a "
            "resume that changes it is refused: it would move what the curve "
            "measures while the step counter continues (default: %(default)s)"
        ),
    )
    evaluation.add_argument(
        "--val_seq_len",
        type=int,
        default=DEFAULT_VAL_SEQ_LEN,
        help=(
            "Frames in every held-out clip. Caps the held-out window alongside "
            "--observation_budget and --max_time_indices, exactly as a manifest "
            "row's seq_len caps a training step. Loader configuration rather "
            "than scene data -- MVTracker's Kubric loader gives every "
            "--val_scenes_file scene 24 frames, so a larger value is refused "
            "there; an --eval_benchmark_clips set crops nothing, so each of its "
            "scenes must hold at least this many frames and is scored on its "
            "first ones -- so the window is decided at parse time and under "
            "--plan_only (default: %(default)s)"
        ),
    )
    evaluation.add_argument(
        "--eval_query_anchor_source",
        choices=QUERY_ANCHOR_SOURCES,
        default=None,
        help=(
            "Eval-only: the query anchor every held-out track is composed on, "
            "one of the readings --query_anchor_source takes, and by default "
            "the run's own training source. On a run trained against its own "
            "anchor, either ground-truth reading measures how much the head "
            "depends on that "
            "anchor, not what correct geometry buys -- training with "
            "--query_anchor_source is what measures that; of the two, "
            "'query_position' is the more accurate reading, with no pixel "
            "quantisation and no depth-map sampling. The anchor-error and "
            "base_ratio readouts keep measuring the model's own anchor "
            "whatever this says. Changes no gradient and is not stored in the "
            "checkpoint, so a resume may switch it freely; the eval's "
            "metrics.json and run_summary.json record it. Needs a held-out "
            "set (--val_scenes_file or --eval_benchmark_clips)"
        ),
    )
    evaluation.add_argument(
        "--eval_visual_scenes",
        nargs="*",
        default=[],
        metavar="SCENE",
        help=(
            "Eval-only: at every held-out eval, also write what the plain arm "
            "saw of these held-out scenes -- the aligned reconstruction, the "
            "predicted and ground-truth cameras, the model's own query anchors "
            "and the scored tracks, in metres in the stored world -- to "
            "eval/step-<N>/visual/<scene>.npz, for python -m "
            "arc.viz.viser_multiview_eval. Takes held-out scene names, or "
            "'all'; empty, the default, writes nothing. Written at EVERY eval, "
            "so the disk cost multiplies: a 20000-step run at --eval_every 500 "
            "writes each scene 40 times. Changes no gradient, figure or other "
            "output and is not stored in the checkpoint, so a resume may switch "
            "it freely. Needs a held-out set (--val_scenes_file or "
            "--eval_benchmark_clips) and a nonzero "
            "--eval_every. A name outside the held-out set is refused before "
            "the model load; one no anchor can supervise, after the held-out "
            "preflight"
        ),
    )
    evaluation.add_argument(
        "--eval_visual_stride",
        type=int,
        default=4,
        help=(
            "Pixel stride of the clouds --eval_visual_scenes writes: every "
            "stride-th row and column of the model grid, a fixed subsample with "
            "no randomness. Tracks and anchors are written in full. Eval-only "
            "and not stored in the checkpoint, like --eval_visual_scenes "
            "(default: %(default)s)"
        ),
    )
    evaluation.add_argument(
        "--eval_query_anchors",
        nargs="+",
        default=None,
        metavar="VIEWSLOT:TIMESLOT",
        help=(
            "Eval-only: extra query anchors for the held-out eval, so the "
            "queries that start after the window's first frame are scored too. "
            "'all' adds every (camera slot, time slot) pair of the held-out "
            "window the training spec does not already seat, time-major; "
            "VIEWSLOT:TIMESLOT strings add those slots. They sit behind the "
            "training spec's seated anchors, which keep the primary, the Sim(3) "
            "and every row and figure they produce: an extra anchor receives "
            "only the queries no training anchor can supervise, and one that "
            "receives none runs no head pass. Their rows are appended to each "
            "bundle and their readouts recorded per scene, while the pooled "
            "readouts stay on the training anchors. Changes no gradient and is "
            "not stored in the checkpoint, so a resume may switch it freely. "
            "Needs a held-out set (--val_scenes_file or --eval_benchmark_clips); "
            "a slot must fit the held-out window and "
            "must not repeat a seated one"
        ),
    )
    evaluation.add_argument(
        "--eval_benchmark_clips",
        default=None,
        metavar="DIR",
        help=(
            "Eval-only: score a benchmark written as a clip set (4I4's "
            "prepare_clips.py) as the held-out set, in place of "
            "--val_scenes_file's -- every clip under DIR (a clip directory or "
            "<name>.zip, listed as --extra_pool lists its clips) in name order, "
            "read by this repo's clip reader with nothing imported from "
            "MVTracker. The window takes a clip's views by position, so each "
            "clip must hold len(--val_cameras) views (its view_ids name the "
            "cameras; --val_cameras' values are not compared) and at least "
            "--val_seq_len frames, a longer one scored on its first ones. Label "
            "depth is capped at --kubric_max_depth in the clip's own units. "
            "Every query is written to the bundle in clip order; one no anchor "
            "supervises is written as its query point held still at confidence "
            "0. DIR/benchmark.json, the rule that wrote the set, is recorded "
            "with every eval. Not stored in the checkpoint. Needs a nonzero "
            "--eval_every"
        ),
    )
    return parser


def _parse_confidence_alpha(value) -> float | None:
    """Return None for 'auto', otherwise the explicit positive float.

    ``None`` maps to ``None`` so the parse is idempotent, like the anchor-spec
    canonicalization it sits beside: ``_validate_args`` writes its result back
    onto ``args``, and running the validator twice over one namespace must not
    reject what the first pass produced.  Nothing reaches this from the CLI --
    argparse hands over a string -- so accepting it costs no real coverage.
    """

    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() == "auto":
        return None
    try:
        alpha = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"--confidence_alpha must be 'auto' or a float, got {value!r}"
        ) from None
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("--confidence_alpha must be finite and positive")
    return alpha


def _validate_args(args: argparse.Namespace) -> None:
    # Derived, like scene_sampler below: how many processes train this run, one
    # per GPU, read from the launch environment rather than a flag -- srun's
    # tasks are what the run is, and a flag could disagree with them. Absent or
    # 1 is the single-process run, unchanged.
    args.world_size = world_size_from_environment(os.environ)
    if args.collective_timeout_minutes < 1:
        raise ValueError(
            "--collective_timeout_minutes must be at least 1, got "
            f"{args.collective_timeout_minutes}"
        )
    if args.observation_budget < 1:
        raise ValueError("--observation_budget must be positive")
    if args.grad_accum < 1:
        raise ValueError(f"--grad_accum must be at least 1, got {args.grad_accum}")
    # Each count on its own first, so the refusal names the flag and the derived
    # comparison below only ever sees non-negative counts: a warmup between
    # -grad_accum and 0 derives 0 there and would train with no warmup at all,
    # and a manifest run of no steps would pass every gate it reports.
    if args.num_steps < 1:
        raise ValueError(f"--num_steps must be at least 1, got {args.num_steps}")
    if args.warmup_steps < 0:
        raise ValueError(
            f"--warmup_steps must be non-negative, got {args.warmup_steps}"
        )
    # The schedule's warmup>=total refusal, but against the DERIVED optimizer
    # counts and at submit time: warmup_cosine_scale would raise the same
    # verdict, but only at the first loop iteration, after the model load and
    # the provider preflight. Raw counts passing while derived ones refuse is
    # exactly the case --grad_accum introduces.
    if -(-args.warmup_steps // args.grad_accum) >= -(-args.num_steps // args.grad_accum):
        raise ValueError(
            f"--warmup_steps {args.warmup_steps} against --num_steps "
            f"{args.num_steps} derives "
            f"{-(-args.warmup_steps // args.grad_accum)} warmup optimizer steps "
            f"of {-(-args.num_steps // args.grad_accum)} total at --grad_accum "
            f"{args.grad_accum}; a run that never leaves warmup has no schedule"
        )
    if args.stride < 1:
        raise ValueError("--stride must be at least 1")
    if args.max_time_indices < 1:
        raise ValueError("--max_time_indices must be positive")
    if (
        args.time_embedding_init == "orthogonal"
        and args.max_time_indices > TIME_EMBEDDING_DIM
    ):
        raise ValueError(
            f"--max_time_indices {args.max_time_indices} is more rows than the "
            f"{TIME_EMBEDDING_DIM} mutually orthogonal ones --time_embedding_init "
            "orthogonal can seed in the encoder's width"
        )
    if args.min_views < 1:
        raise ValueError("--min_views must be at least 1")
    if not 0 <= args.max_unreplayable_fraction <= 1:
        raise ValueError("--max_unreplayable_fraction must be in [0, 1]")
    if not 0 <= args.max_unsupervisable_fraction <= 1:
        raise ValueError("--max_unsupervisable_fraction must be in [0, 1]")
    if args.max_records is not None and args.max_records < 1:
        raise ValueError("--max_records must be positive")
    # The guards and the loop's cadences, all read only once steps run, so a
    # bad value would otherwise surface hours in, or never: a NaN device
    # fraction switches the headroom guard off, a NaN or negative skip fraction
    # aborts at the first failed load once 50 steps have run, a skip limit below
    # 1 acts as 1, and a negative cadence acts as its absolute value (the modulo
    # fires where -n does), --eval_every's recorded negative.
    if not 0 < args.max_device_fraction <= 1:
        raise ValueError(
            f"--max_device_fraction must be in (0, 1], got {args.max_device_fraction} "
            "(1 switches the headroom guard off)"
        )
    if not 0 <= args.max_scene_skip_fraction <= 1:
        raise ValueError("--max_scene_skip_fraction must be in [0, 1]")
    if args.max_consecutive_scene_skips < 1:
        raise ValueError(
            "--max_consecutive_scene_skips must be at least 1, got "
            f"{args.max_consecutive_scene_skips}"
        )
    if args.scene_cache < 1:
        raise ValueError(f"--scene_cache must be at least 1, got {args.scene_cache}")
    if args.min_shared_queries < 0:
        raise ValueError(
            f"--min_shared_queries must be non-negative, got {args.min_shared_queries}"
        )
    if args.eval_every < 0:
        raise ValueError(
            f"--eval_every must be non-negative (0 switches the held-out eval off), "
            f"got {args.eval_every}"
        )
    if args.save_every < 0:
        raise ValueError(
            f"--save_every must be non-negative (0 writes only the last state), "
            f"got {args.save_every}"
        )
    if args.observation_budget < args.min_views:
        raise ValueError(
            f"--observation_budget {args.observation_budget} cannot seat even one "
            f"time at --min_views {args.min_views}"
        )
    # Which scene source the run has, settled before the sampler flags are read:
    # every one of them is refused or resolved against it. The one shape with
    # neither --manifest nor --scene_pool is indexing the extra pool on its own.
    index_only = (
        args.build_pool_index
        and args.extra_pool is not None
        and args.manifest is None
        and args.scene_pool is None
    )
    if args.sampler_from_manifest is not None:
        if (
            args.manifest is not None
            or args.scene_pool is not None
            or args.extra_pool is not None
        ):
            raise ValueError(
                "--sampler_from_manifest is a diagnostic over one manifest and "
                "takes neither --manifest nor --scene_pool nor --extra_pool"
            )
    elif not index_only and (args.manifest is None) == (args.scene_pool is None):
        raise ValueError(
            "exactly one of --manifest and --scene_pool is required: a manifest "
            "replays MVTracker's recorded stream, a pool samples one"
        )
    pool_mode = args.scene_pool is not None
    if args.build_pool_index and not pool_mode and args.extra_pool is None:
        raise ValueError(
            "--build_pool_index needs --scene_pool or --extra_pool: it indexes each "
            "pool given"
        )
    if args.check_clips and not (args.build_pool_index and args.extra_pool is not None):
        raise ValueError(
            "--check_clips needs --extra_pool --build_pool_index: it checks the "
            "extra pool's clips while indexing them"
        )
    if not pool_mode and not index_only:
        # Refused rather than ignored: a submit script that passed one beside
        # --manifest would otherwise believe it took effect.
        for flag in (
            "sampler_seed",
            "view_count_weights",
            "transform_probability",
            "extra_pool",
            "extra_pool_weight",
        ):
            if getattr(args, flag) is not None:
                raise ValueError(
                    f"--{flag} needs --scene_pool: it configures the scene "
                    "sampler, and a replayed manifest already fixes every draw"
                )
    elif pool_mode:
        if args.max_records is not None:
            raise ValueError(
                "--max_records needs --manifest: a sampled plan is exactly "
                "--num_steps long, so there is no record list to truncate"
            )
        excluded = {str(root) for root in args.exclude_data_root}
        if str(args.scene_pool) in excluded:
            raise ValueError(
                f"--exclude_data_root {str(args.scene_pool)!r} names --scene_pool "
                "itself; every sampled record carries the pool as its data_root, "
                "so the run would plan nothing"
            )
        if args.extra_pool is not None:
            if str(args.extra_pool) in excluded:
                raise ValueError(
                    f"--exclude_data_root {str(args.extra_pool)!r} names --extra_pool "
                    "itself; every record drawn from it carries it as its data_root, "
                    "so that pool would plan nothing"
                )
            # Two flags, one directory: both indexes would be one pool_index.json.
            if Path(args.extra_pool).resolve() == Path(args.scene_pool).resolve():
                raise ValueError(
                    f"--extra_pool {str(args.extra_pool)!r} is the --scene_pool "
                    "directory; each pool keeps its own pool_index.json, so the two "
                    "must be different directories"
                )
        elif args.extra_pool_weight is not None:
            raise ValueError(
                "--extra_pool_weight needs --extra_pool: it is the share of steps "
                "drawn from that pool"
            )
    # The sampler's own settings, resolved only when a stream will be drawn:
    # --build_pool_index reads none of them, so a --min_views the weights
    # cannot meet must not refuse building the index it would need anyway.
    if pool_mode and not args.build_pool_index:
        if args.sampler_seed is None:
            args.sampler_seed = args.seed
        # RandomState's own range, refused here by flag name rather than as
        # numpy's ValueError from inside the first draw.
        if not 0 <= args.sampler_seed <= 2**32 - 1:
            raise ValueError(
                f"--sampler_seed {args.sampler_seed} is outside [0, 2**32 - 1], "
                "the range numpy's RandomState accepts (it defaults to --seed)"
            )
        if args.transform_probability is None:
            args.transform_probability = 1.0
        if not (
            math.isfinite(args.transform_probability)
            and 0 <= args.transform_probability <= 1
        ):
            raise ValueError("--transform_probability must be in [0, 1]")
        args.transform_probability = float(args.transform_probability)
        weights = parse_view_count_weights(
            DEFAULT_VIEW_COUNT_WEIGHTS
            if args.view_count_weights is None
            else args.view_count_weights
        )
        check_view_count_weights(
            weights, min_views=args.min_views, budget=args.observation_budget
        )
        # Canonical form, recorded everywhere the weights are recorded: the
        # checkpoint compares settings, not spellings ("2:0.10" is "2:0.1").
        args.view_count_weights = format_view_count_weights(weights)
        if args.extra_pool is not None:
            if args.extra_pool_weight is None:
                raise ValueError(
                    "--extra_pool needs --extra_pool_weight P in (0, 1]: the share "
                    "of steps drawn from it has no default"
                )
            if not (
                math.isfinite(args.extra_pool_weight)
                and 0 < args.extra_pool_weight <= 1
            ):
                raise ValueError("--extra_pool_weight must be in (0, 1]")
            args.extra_pool_weight = float(args.extra_pool_weight)
    # Derived, like resolved_confidence_alpha: None here, and main() fills in
    # the sampler's identity once the pool index is read -- before any
    # checkpoint or summary reads it. None IS the answer in manifest mode.
    args.scene_sampler = None
    # Derived the same way: main() fills in the base weights' identity after
    # the plan-only return, from the --checkpoint_dir it trains from; a plan
    # loads no model and carries None.
    args.base_weights = None
    # And the replayed records' identity, which main() fills in once the
    # manifest is read. None IS the answer in pool mode.
    args.manifest_records = None
    # numpy's global seed takes [0, 2**32 - 1], and main() seeds it only after
    # the plan pass; pool mode refused an out-of-range value above when the
    # sampler seed defaulted to it.
    if not 0 <= args.seed <= 2**32 - 1:
        raise ValueError(
            f"--seed {args.seed} is outside [0, 2**32 - 1], the range numpy's global "
            "seed accepts"
        )
    if (
        not math.isfinite(args.time_embedding_init_scale)
        or args.time_embedding_init_scale <= 0
    ):
        raise ValueError("--time_embedding_init_scale must be finite and positive")
    # The decoder group's rate, and the one every other group defaults from.
    # AdamW checks only its own default rate, never a group's, so 0 would train
    # nothing and a negative rate would ascend, with no guard raising: they judge
    # the gradient, never the step taken with it.
    if not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("--lr must be finite and positive")
    # clip_grad_norm_ multiplies every gradient by min(1, grad_clip / norm): 0
    # zeroes each one, a negative threshold flips its sign, and NaN makes it
    # NaN -- all after the finite-gradient guard has passed it.
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError("--grad_clip must be finite and positive")
    # The knee every term and held-out loss is computed at, and the cosine
    # floor: the losses and the schedule refuse a bad value themselves, but only
    # at the first step, after the model load.
    if not math.isfinite(args.huber_delta_m) or args.huber_delta_m <= 0:
        raise ValueError("--huber_delta_m must be finite and positive")
    if not 0 <= args.min_lr_scale <= 1:
        raise ValueError(f"--min_lr_scale must be in [0, 1], got {args.min_lr_scale}")
    # What the loader builds every scene with. The size is checked against the
    # crop every training load applies, Kubric's frames being square: a size
    # whose square crop is not a whole number of patches on both axes dies at
    # the first scene build or forward. The depth cap must be a cap: at 0 or
    # below it zeroes every label depth, and NaN or inf switch it off.
    if args.size < 1:
        raise ValueError(f"--size must be positive, got {args.size}")
    try:
        square = compute_image_transform(
            1, 1, size=args.size, patch_size=Arc.PATCH_SIZE
        )
    except ValueError as error:
        raise ValueError(f"--size {args.size}: {error}") from None
    if (
        not square.output_height
        or square.output_height % Arc.PATCH_SIZE
        or square.output_width % Arc.PATCH_SIZE
    ):
        raise ValueError(
            f"--size {args.size} crops a square frame to {square.output_width} x "
            f"{square.output_height}, not a whole number of {Arc.PATCH_SIZE}-pixel "
            "patches on both axes"
        )
    if not math.isfinite(args.kubric_max_depth) or args.kubric_max_depth <= 0:
        raise ValueError("--kubric_max_depth must be finite and positive")
    # The rate the re-seeded table trains under. A zero or non-finite rate leaves
    # it at its init or destroys it, and either way reproduces the structurally
    # zero readout the init exists to prevent -- by a different route, and with
    # nothing raising, since the gradient guard sees a live gradient regardless.
    if args.embedding_lr is not None and (
        not math.isfinite(args.embedding_lr) or args.embedding_lr <= 0
    ):
        raise ValueError("--embedding_lr must be finite and positive")
    if args.encoder_lr is not None and (
        not math.isfinite(args.encoder_lr) or args.encoder_lr <= 0
    ):
        raise ValueError("--encoder_lr must be finite and positive")
    if not math.isfinite(args.confidence_weight) or args.confidence_weight < 0:
        raise ValueError("--confidence_weight must be finite and non-negative")
    if not math.isfinite(args.sync_weight) or args.sync_weight < 0:
        raise ValueError("--sync_weight must be finite and non-negative")
    if not math.isfinite(args.velocity_weight) or args.velocity_weight < 0:
        raise ValueError("--velocity_weight must be finite and non-negative")
    if not math.isfinite(args.point_weight) or args.point_weight < 0:
        raise ValueError("--point_weight must be finite and non-negative")
    if args.geometry_lr is not None and (
        not math.isfinite(args.geometry_lr) or args.geometry_lr <= 0
    ):
        raise ValueError("--geometry_lr must be finite and positive")
    # refinement_iteration_weights repeats both checks, but at the first
    # executed step, after the model load and the provider preflight; refused
    # here by flag name like the weights above. bool is rejected explicitly:
    # True would otherwise pass as one pass and False as zero, and a Namespace
    # can carry either even though the parser's int type never produces one.
    if (
        isinstance(args.refine_iters, bool)
        or not isinstance(args.refine_iters, int)
        or args.refine_iters < 1
    ):
        raise ValueError(
            f"--refine_iters must be an integer of at least 1, got {args.refine_iters!r}"
        )
    if not math.isfinite(args.refine_gamma) or not 0 < args.refine_gamma <= 1:
        raise ValueError("--refine_gamma must be finite and in (0, 1]")
    # Parsed in place, like the anchor spec below: everything downstream --
    # train_step, the checkpoint, the summary -- reads a float or None, never
    # the flag's string.
    args.confidence_alpha = _parse_confidence_alpha(args.confidence_alpha)
    # The run's frozen alpha. Seeded from the request so an explicit value is
    # already pinned; under 'auto' it stays None until the first executed step
    # resolves it, and a resume restores it before that step runs.
    args.resolved_confidence_alpha = args.confidence_alpha
    # What one process per GPU cannot train identically on every rank, refused
    # before any rank touches a GPU -- every rank parses the same flags, so every
    # rank refuses alike.
    if args.world_size > 1:
        if args.manifest is not None:
            raise ValueError(
                f"--manifest cannot train under WORLD_SIZE {args.world_size}: the "
                "replay pairs its step k with MVTracker's step k, and sharding the "
                "stream across ranks breaks that pairing. Data parallelism trains "
                "--scene_pool"
            )
        if args.precision == "16-mixed":
            raise ValueError(
                f"--precision 16-mixed cannot train under WORLD_SIZE "
                f"{args.world_size}: its GradScaler seats its scale on a rank's "
                "first scaled backward, so a rank that has executed nothing since "
                "the start or a resume dies in the window close every rank shares. "
                "Use bf16-mixed (the default) or 32"
            )
        # Only with the term on: at weight 0 alpha never resolves, so 'auto' --
        # the default -- pins nothing and every rank agrees on None. A resume
        # restores the pinned value from the checkpoint, the same file on every
        # rank.
        if (
            args.confidence_weight > 0
            and args.confidence_alpha is None
            and not args.resume
        ):
            raise ValueError(
                f"--confidence_alpha auto cannot start a run under WORLD_SIZE "
                f"{args.world_size} with --confidence_weight "
                f"{args.confidence_weight}: auto resolves from the first executed "
                "step's own scene, so every rank would pin a different alpha and "
                f"the averaged gradient would mix {args.world_size} objectives. "
                "Pass the value a single-GPU run resolved (resolved_confidence_alpha "
                "in its run_summary.json)"
            )
    # A window whose slots share no time index has no synchronized pair, and
    # synchronized_differences raises rather than returning an empty mean. That
    # would kill the run mid-step, and not as a SceneProviderError the loop's
    # skip policy could absorb. Two cameras is the only thing that guarantees a
    # pair, which is what --min_views already reasons about.
    if args.sync_weight > 0 and args.min_views < 2:
        raise ValueError(
            "--sync_weight needs --min_views >= 2: the synchronized-consistency "
            "term compares slots that share a time index, and a single-camera "
            "window has no such pair for it to reduce over"
        )
    # The merged head leaves the sync term nothing to compare -- and rather
    # than a silent no-op, synchronized_differences would raise deep inside
    # the first step, after a full model load. Refused here instead, by name.
    if args.sync_weight > 0 and args.merge_synchronized_slots:
        raise ValueError(
            "--sync_weight cannot be combined with --merge_synchronized_slots: "
            "the merged head emits one displacement field per time index, so "
            "there are no synchronized slot pairs for the consistency term to "
            "compare; drop one of the two flags"
        )
    # The point term and the geometry preset require each other, refused here
    # rather than one model load later. Any other preset runs the
    # reconstruction under no_grad, so the term would have no graph to
    # backward; and the preset unfreezes DualDPT and CameraDec, which nothing
    # but the term reaches, so at weight 0 the first window's guard would stop
    # the run on their missing gradients. --geometry_lr sets the rate of the
    # group only that preset fills, so anywhere else it would change nothing.
    geometry_preset = args.freeze_mode in Arc.GEOMETRY_FREEZE_MODES
    if args.point_weight > 0 and not geometry_preset:
        raise ValueError(
            f"--point_weight {args.point_weight} needs --freeze_mode "
            f"{Arc.GEOMETRY_FREEZE_MODES[0]}: every other preset keeps DualDPT "
            "and CameraDec frozen and runs them under no_grad, so the point "
            "term would have nothing to train"
        )
    if geometry_preset and args.point_weight == 0:
        raise ValueError(
            f"--freeze_mode {args.freeze_mode} needs --point_weight > 0: the "
            "preset unfreezes DualDPT and CameraDec, and the point term is the "
            "only loss that reaches them"
        )
    if args.geometry_lr is not None and not geometry_preset:
        raise ValueError(
            f"--geometry_lr needs --freeze_mode {Arc.GEOMETRY_FREEZE_MODES[0]}: "
            "it sets the rate of the geometry heads' optimizer group, which only "
            "that preset trains, so under any other it would change nothing"
        )
    # Refused HERE, at parse time, and not where the plans are built: that call
    # sits after the --plan_only return, so the plan pass -- the submit-time
    # gate -- would let a missing flag through to the run itself.
    #
    # Never guessed, either: the manifest's rows name the *training* directory
    # and the held-out set is a different one by construction, so any fallback
    # would silently score training scenes and file them as held-out.
    if args.val_scenes_file and not args.val_data_root:
        raise ValueError(
            "--val_scenes_file needs --val_data_root: the held-out scenes live in "
            "their own directory, and it cannot be derived from the manifest, "
            "whose rows name the training directory"
        )
    # The --val_scenes_file window's cameras and clip length. Duplicate or
    # negative camera ids were refused by the scene build only at the held-out
    # preflight, after the model load, and so was a length past the frames
    # MVTracker's Kubric loader gives a held-out scene, once the window reached
    # it (short of that, it recorded a length no scene has); a length below 1
    # only by select_times, without the flag's name. A benchmark clip set reads
    # only the cameras' count and bounds the length by its own clips.
    if args.eval_benchmark_clips is None and (
        min(args.val_cameras) < 0 or len(set(args.val_cameras)) != len(args.val_cameras)
    ):
        raise ValueError(
            "--val_cameras must be distinct non-negative camera ids, got "
            f"{list(args.val_cameras)}"
        )
    if args.val_seq_len < 1:
        raise ValueError(f"--val_seq_len must be at least 1, got {args.val_seq_len}")
    if (
        args.val_scenes_file
        and args.eval_benchmark_clips is None
        and args.val_seq_len > LOADER_CLIP_FRAMES
    ):
        raise ValueError(
            f"--val_seq_len {args.val_seq_len} exceeds the {LOADER_CLIP_FRAMES} "
            "frames MVTracker's Kubric loader gives a --val_scenes_file scene"
        )
    # The benchmark is the other held-out source, so it is checked before
    # anything asks whether a held-out set exists. What its flags alone decide
    # is refused here; what needs the clip set opened -- the directory, each
    # clip's format, view count and length, and benchmark.json -- is refused
    # where main() opens it, still before the model load.
    #
    # Its value is compared to None, not tested for truth: an empty DIR from an
    # unset submit variable is then refused where main() opens it instead of
    # silently meaning no held-out set.
    if args.eval_benchmark_clips is not None:
        if not args.eval_every:
            raise ValueError(
                "--eval_benchmark_clips needs a nonzero --eval_every: "
                "--eval_every 0 switches the held-out eval off, so the clips "
                "would be checked and never scored"
            )
    # Same parse-time refusal, same reason, for the eval's anchor flag. The
    # readings can train now, through --query_anchor_source, but this flag
    # touches only the held-out eval, so without a held-out set it is silently
    # inert -- while run_summary.json would still file the run as scored on
    # that reading when nothing was measured.
    if args.eval_query_anchor_source is not None and not _has_held_out(args):
        raise ValueError(
            "--eval_query_anchor_source needs a held-out set (--val_scenes_file "
            "or --eval_benchmark_clips): the flag only "
            "ever reaches the held-out eval, so without one it changes nothing "
            "and would label a run it never measured"
        )
    # The visual dump rides the held-out eval, so a flag that can never reach
    # one is refused here rather than silently writing nothing. Scene names
    # are checked against the held-out set itself once main() has read it,
    # before the model load (_check_visual_scenes_held_out), and against what
    # the held-out preflight can supervise after it (_resolve_visual_scenes).
    if args.eval_visual_scenes:
        if not _has_held_out(args):
            raise ValueError(
                "--eval_visual_scenes needs a held-out set (--val_scenes_file "
                "or --eval_benchmark_clips): the dump is "
                "written by the held-out eval, so without one nothing would ever "
                "be written"
            )
        if not args.eval_every:
            raise ValueError(
                "--eval_visual_scenes needs a nonzero --eval_every: --eval_every 0 "
                "switches the held-out eval off, so the dump would silently never "
                "be written"
            )
        if "all" in args.eval_visual_scenes and len(args.eval_visual_scenes) > 1:
            raise ValueError(
                "--eval_visual_scenes takes held-out scene names or 'all' alone, "
                f"got {args.eval_visual_scenes}"
            )
        duplicates = sorted(
            name for name, count in Counter(args.eval_visual_scenes).items() if count > 1
        )
        if duplicates:
            raise ValueError(f"--eval_visual_scenes names {duplicates} more than once")
    if args.eval_visual_stride < 1:
        raise ValueError(
            f"--eval_visual_stride must be at least 1, got {args.eval_visual_stride}"
        )

    anchor_slots = parse_query_anchor_slots(args.query_anchors, flag="--query_anchors")
    if not args.adaptive_query_anchors:
        for view_slot, _time_slot in anchor_slots:
            # --min_views is the only per-step floor on how many views a planned
            # step seats, so it is the only parse-time guarantee a view slot can
            # rest on. Time slots have no such floor and are checked against the
            # actual plans, in main().
            #
            # Skipped under --adaptive_query_anchors, and this check is exactly
            # what the flag exists to lift: a slot no longer has to be seatable
            # on every step, so a per-run floor cannot decide it. The plan-time
            # check takes over, on the real windows and for both axes at once.
            if view_slot >= args.min_views:
                raise ValueError(
                    f"--query_anchors view slot {view_slot} needs --min_views >= "
                    f"{view_slot + 1}; min_views is the only per-step guarantee on "
                    "how many views a planned step seats"
                )
    if _has_held_out(args):
        # A window of more cameras than the budget seats no time at all; said
        # by flag here rather than by select_times, which names neither.
        if len(args.val_cameras) > args.observation_budget:
            raise ValueError(
                f"--val_cameras lists {len(args.val_cameras)} cameras, more than "
                f"--observation_budget {args.observation_budget} can seat at one "
                "time each in the held-out window"
            )
        # The held-out window derives purely from flags, so its seating is
        # checkable here rather than at plan time.
        #
        # Strict under a contract, adaptive under a ceiling -- the same split the
        # flag makes everywhere else. Without --adaptive_query_anchors the window
        # is one fixed shape the whole spec must fit, so an anchor it cannot seat
        # is a typo and both messages below name it. With the flag the spec is
        # deliberately wider than any single window -- the manifest's steps carry
        # 2-6 views against a 4-camera held-out window -- so an unseatable val
        # slot is expected rather than a typo, and _val_anchor_slots drops it
        # exactly as resolve_query_anchors drops it for a 2-view training step.
        # What is left to refuse is a spec that seats NOTHING: an eval that
        # supervises nothing produces no curve, which mirrors the training-side
        # rule that at least one slot must seat on every step.
        #
        # What used to make this strict in both modes was that
        # eval/*/metrics.json recorded the run's full spec as `query_anchors`, so
        # a dropped slot would label the curve with supervision the eval never
        # applied. That is discharged rather than lifted: the eval now records
        # _val_anchor_slots, which is what actually seated.
        val_times = _val_time_count(args)
        if args.adaptive_query_anchors:
            if not _val_anchor_slots(args):
                raise ValueError(
                    "no --query_anchors slot fits the held-out window's "
                    f"{len(args.val_cameras)} cameras (--val_cameras) x "
                    f"{val_times} times (the least of --observation_budget // "
                    "len(--val_cameras), --max_time_indices, and the "
                    "--val_seq_len clip at --stride), so "
                    "--adaptive_query_anchors would drop every one of them and "
                    "the eval would supervise nothing"
                )
        else:
            for view_slot, time_slot in anchor_slots:
                if view_slot >= len(args.val_cameras):
                    raise ValueError(
                        f"--query_anchors view slot {view_slot} does not fit the "
                        f"held-out window's {len(args.val_cameras)} cameras "
                        "(--val_cameras)"
                    )
                if time_slot >= val_times:
                    raise ValueError(
                        f"--query_anchors time slot {time_slot} does not fit the "
                        f"held-out window's {val_times} times (the least of "
                        "--observation_budget // len(--val_cameras), "
                        "--max_time_indices, and the --val_seq_len clip at "
                        "--stride)"
                    )
    # The eval's extra anchors are checked against the same window, after the
    # spec's own seating: they sit behind its seated slots and may not repeat
    # one. Eval-only like the reading above, so without a held-out set the flag
    # is refused as inert; the resolver raises everything else and is called
    # here for its refusals, the value derived again where it is used.
    if args.eval_query_anchors is not None:
        if not _has_held_out(args):
            raise ValueError(
                "--eval_query_anchors needs a held-out set (--val_scenes_file "
                "or --eval_benchmark_clips): the anchors "
                "only ever reach the held-out eval, so without one they change "
                "nothing"
            )
        _eval_anchor_slots(args)
    # Canonical form, recorded everywhere the spec is recorded: format-only
    # normalization ("01:00" becomes "1:0"), order preserved -- the order is
    # stream-defining (see parse_query_anchor_slots).
    args.query_anchors = [
        f"{view_slot}:{time_slot}" for view_slot, time_slot in anchor_slots
    ]


def _scene_source(tally, args) -> dict:
    """What the plan was built from: the manifest's path, or the pool and its draw.

    The pool block is the checkpoint's refused ``scene_sampler`` identity plus
    the tally's coverage -- how many scenes the index lists, how many of them
    seat a listed view count, and how many epochs the draw ran to reach
    --num_steps.  The one key a sampled run adds to plan.json.
    """

    if args.scene_sampler is None:
        return {"kind": "manifest", "manifest": str(args.manifest)}
    source = {
        "kind": "pool",
        **args.scene_sampler,
        "scene_count": tally.scene_count,
        "admissible_scenes": tally.admissible_scenes,
        "epochs_drawn": tally.epochs_drawn,
    }
    # Only with a second pool, so a single-pool plan.json is the one it was: each
    # pool's path, how many scenes its index lists and seats, the epochs of its
    # own shuffle, the draws it actually got and the steps they planned (the
    # realised share against --extra_pool_weight), and its view-count histogram.
    if args.extra_pool is not None:
        source["pools"] = {
            label: pool_tally.summary() for label, pool_tally in tally.pools.items()
        }
    return source


def _pool_labels(args) -> dict[str, str] | None:
    """``{data_root: label}`` in a run with an extra pool, else None.

    The labels are the pools' flags, ``scene_pool`` and ``extra_pool``, the keys
    of scene_source's per-pool block.  They name the pool on every ``step=`` log
    line, on each history row and unsupervisable-step record, and key the
    per-pool skip guards -- all only when there are two pools, so a
    single-source run's lines and records are the ones it always wrote.
    """

    if args.extra_pool is None:
        return None
    return {str(args.scene_pool): SCENE_POOL, str(args.extra_pool): EXTRA_POOL}


def _plan_summary(tally, args) -> dict:
    strides = Counter(plan.stride for plan in tally.planned)
    bounds = Counter(plan.time_bound for plan in tally.planned)
    observations = Counter(plan.observation_count for plan in tally.planned)
    views = Counter(len(plan.cameras) for plan in tally.planned)
    # `len(plan.times)` IS the distinct count: the scene builder assigns
    # `semantic_time_index = slot % len(times)`, so a window's indices are
    # 0..T-1 with every camera carrying every one of them.
    distinct_times = Counter(len(plan.times) for plan in tally.planned)
    duplicates = [plan.duplicate_track_count for plan in tally.planned]
    tracks = [len(plan.track_indices) for plan in tally.planned]
    transformed = sum(1 for plan in tally.planned if plan.scene_transform)
    # The reading the held-out eval scores on, or None when there is no
    # held-out set to score -- the convention realized_val_query_anchors keeps.
    eval_source = _eval_query_anchor_source(args) if _has_held_out(args) else None
    summary = {
        "manifest_version_expected": MANIFEST_VERSION,
        "scene_source": _scene_source(tally, args),
        "records_read": len(tally.planned) + len(tally.skipped),
        "planned_steps": len(tally.planned),
        "skipped": tally.skip_counts,
        "unreplayable_fraction": tally.threshold_skip_fraction,
        "considered_for_threshold": tally.considered,
        # By (pool, name) with a second pool, whose clip names could repeat a
        # Kubric scene's; by name otherwise, as it always was -- a manifest mixes
        # rows from several datasets, and its plan.json must not move.
        "distinct_scenes": (
            len({(plan.data_root, plan.seq_name) for plan in tally.planned})
            if args.extra_pool is not None
            else len({plan.seq_name for plan in tally.planned})
        ),
        "views_per_step": dict(sorted(views.items())),
        "observations_per_step": dict(sorted(observations.items())),
        # What --velocity_weight can exercise, answerable without a GPU: the term
        # differences adjacent times, so a step whose slots all carry one index
        # contributes nothing to it. Named `planned_steps_...` because it
        # describes the MANIFEST, not the run -- the loop replays
        # plans[step % len(plans)], so a shorter run executes a prefix and a
        # resume a shifted slice. run_summary's velocity_term_totals is the
        # run-scoped answer.
        "distinct_time_indices_per_step": dict(sorted(distinct_times.items())),
        "planned_steps_without_a_velocity_pair": sum(
            count for times, count in distinct_times.items() if times < 2
        ),
        "time_bound": dict(bounds),
        "stride": dict(strides),
        # The RECORDED draw's size, not what a step supervises: every step
        # supervises the scene's whole eligible pool, measured at 5486-5789
        # entries against a recorded ~2048. Named accordingly so the two are
        # not confused.
        "recorded_tracks_per_step": (
            None
            if not tracks
            else {
                "min": min(tracks),
                "max": max(tracks),
                "mean": sum(tracks) / len(tracks),
            }
        ),
        # Non-zero is normal: the loader draws from overlapping pools. A fact
        # about the manifest's recorded draw, which no step reads.
        "duplicate_track_ids": (
            None
            if not duplicates
            else {"total": sum(duplicates), "max_in_a_step": max(duplicates)}
        ),
        "records_with_scene_transform": transformed,
        "settings": {
            "observation_budget": args.observation_budget,
            "stride": args.stride,
            "max_time_indices": args.max_time_indices,
            "min_views": args.min_views,
            "excluded_data_roots": list(args.exclude_data_root),
            "query_anchors": list(args.query_anchors),
            "adaptive_query_anchors": bool(args.adaptive_query_anchors),
            # What the held-out window seats out of the spec above, which under
            # --adaptive_query_anchors is a subset: the spec is sized for the
            # training stream's 2-6 views while the eval window is one fixed
            # shape. Named so it cannot be read back as a flag. None rather than
            # [] when there is no held-out set at all, because "no window to seat
            # anything" and "a window that seats nothing" are different facts --
            # and the second one cannot reach here, _validate_args refuses it.
            "realized_val_query_anchors": (
                _val_anchor_spec(args) if _has_held_out(args) else None
            ),
            # Recorded because an unseeded table makes --time_indices inert and
            # the shuffled-index arm identical to the plain one: without this an
            # archived summary cannot say whether its readout was structural.
            "time_embedding_init": args.time_embedding_init,
            "time_embedding_init_scale": float(args.time_embedding_init_scale),
            # Which objective the run descends. A summary that records only the
            # position curve cannot say whether two runs optimized the same
            # thing, and at zero weights these read as the zeros control.
            "confidence_weight": float(args.confidence_weight),
            "sync_weight": float(args.sync_weight),
            "velocity_weight": float(args.velocity_weight),
            # The reconstruction's own term; nonzero exactly when the run
            # trained DualDPT and CameraDec under the geometry preset.
            "point_weight": float(args.point_weight),
            # Which head geometry the run trains -- per-slot fields penalised
            # into agreement, or one merged field per time. Not enforced by any
            # test the way the weights are; recorded because the two curves are
            # not comparable and the summary must say which one this is.
            "merge_synchronized_slots": bool(args.merge_synchronized_slots),
            # Which inputs the encoder received. Zero-init makes a flag-off
            # checkpoint loadable either way, so only the summary can say which
            # geometry a curve was trained on -- and the camera arm's curve is
            # additionally anchor-contaminated (see --camera_input's help), so
            # it must be read beside a run scored with
            # --eval_query_anchor_source gt_depth.
            "depth_input": bool(args.depth_input),
            "camera_input": bool(args.camera_input),
            # How many unrolled refinement passes each anchor ran, and the
            # discount over their losses; K=1 is today's single pass with the
            # refiner frozen. The reported `loss` is the final pass's Huber at
            # any K, so a curve alone does not say how many passes or which
            # discount produced it; recorded here beside the checkpoint's
            # refused pair so an archived summary does.
            "refine_iters": int(args.refine_iters),
            "refine_gamma": float(args.refine_gamma),
            # Which query anchor every step's loss composes on. A curve trained
            # against a ground-truth anchor measures a different model from one
            # trained against its own, so it is recorded here beside the
            # checkpoint's refused copy, for an archived summary to say which.
            "query_anchor_source": args.query_anchor_source,
            # The reading the held-out eval scores on, by name: the training
            # source unless --eval_query_anchor_source overrides it.
            "eval_query_anchor_source": eval_source,
            "confidence_alpha": args.confidence_alpha,
            # What alpha the run actually trained under, as opposed to what was
            # asked for: None under 'auto' until a step resolves it, which is why
            # this is reported next to the request rather than instead of it.
            "resolved_confidence_alpha": args.resolved_confidence_alpha,
            # Memory, not objective: it changes what the encoder retains for
            # backward, not what the run optimizes. Recorded anyway because it
            # is the difference between a peak that fits the device and one that
            # does not, so an archived summary should say which regime produced
            # its step times.
            "encoder_local_checkpointing": bool(args.encoder_local_checkpointing),
            # Both units, side by side: the CLI and the manifest count
            # micro-steps (num_steps and warmup_steps in the flat summary), the
            # optimizer counts windows. Recorded so a curve cannot be misread
            # against the wrong horizon. Ceil, so a partial final window counts
            # as the one step it takes.
            "grad_accum": int(args.grad_accum),
            "num_optimizer_steps": -(-args.num_steps // args.grad_accum),
            "warmup_optimizer_steps": -(-args.warmup_steps // args.grad_accum),
        },
    }
    # Only above one rank, so a single-process plan.json is the one it was. The
    # histograms above are already the whole WORLD_SIZE-fold draw every rank
    # shares; these say how it is spent: one optimizer step averages
    # grad_accum micro-steps on each of world_size ranks.
    if args.world_size > 1:
        summary["settings"]["world_size"] = int(args.world_size)
        summary["settings"]["scenes_per_optimizer_step"] = int(
            args.world_size * args.grad_accum
        )
    return summary


def _print_plan(tally, summary, *, labels=None, limit: int = 20) -> None:
    for plan in tally.planned[:limit]:
        times = list(plan.times)
        shown = times if len(times) <= 6 else times[:5] + ["..."] + times[-1:]
        pool = "" if labels is None else f" pool={labels[plan.data_root]}"
        print(
            f"step={plan.step} scene={plan.seq_name}{pool} "
            f"views={list(plan.cameras)} "
            f"window=[{plan.frame_start},{plan.frame_start + plan.seq_len}) "
            f"times={shown} stride={plan.stride} bound={plan.time_bound} "
            f"obs={plan.observation_count} "
            f"tracks={len(plan.track_indices)}"
            f"(+{plan.duplicate_track_count} dup) "
            f"transform={'yes' if plan.scene_transform else 'no'}"
        )
    if len(tally.planned) > limit:
        print(f"... {len(tally.planned) - limit} more planned steps")

    for entry in tally.skipped[:limit]:
        print(
            f"SKIP step={entry.step} scene={entry.seq_name} {entry.cause}: {entry.detail}"
        )
    if len(tally.skipped) > limit:
        print(f"... {len(tally.skipped) - limit} more skipped records")

    print()
    for key in (
        "scene_source",
        "records_read",
        "planned_steps",
        "distinct_scenes",
        "views_per_step",
        "observations_per_step",
        "distinct_time_indices_per_step",
        "planned_steps_without_a_velocity_pair",
        "time_bound",
        "recorded_tracks_per_step",
        "duplicate_track_ids",
        "records_with_scene_transform",
        "skipped",
        "unreplayable_fraction",
    ):
        print(f"{key}={summary[key]}")


def open_step_history(output_dir, *, start_step: int) -> Path:
    """Prepare the per-step record, dropping anything this resume replaces.

    The curve lives in its own file rather than in a ``run_summary.json`` key for
    two reasons. The summary is written only after :func:`run_training` returns,
    so a segment killed by the wall clock writes none at all -- and a 4-5 segment
    run is the norm here, not the exception. And 20k per-step records is exactly
    the bloat the compact :attr:`StepOutcome.eligibility` field already exists to
    keep out of the summary.

    A killed segment leaves records for steps whose gradients were rolled back to
    the last checkpoint, so a resume truncates at its own start step rather than
    appending a second, contradictory record for the same step. It reads only
    ``step`` and rewrites survivors verbatim, so nothing here migrates an earlier
    segment's rows: a run resumed on a commit that writes other columns keeps
    both shapes, split at the resume step. A fresh run keeps whatever is there
    and appends. What is kept, and what is refused, is
    :func:`kept_history_lines`'s.
    """

    path = Path(output_dir) / "history.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        return path
    kept, torn = kept_history_lines(path, start_step=start_step)
    if torn is not None:
        print(
            f"WARNING {path}:{torn} is not a step record, a line torn by a crash "
            "mid-append; dropped",
            file=sys.stderr,
        )
    # A crash between a record and its newline leaves a whole last line with
    # no terminator, which the next append would join.
    with path.open("rb") as handle:
        size = handle.seek(0, os.SEEK_END)
        if size:
            handle.seek(-1, os.SEEK_END)
        unterminated = size > 0 and handle.read(1) != b"\n"
    if start_step > 0 or torn is not None or unterminated:
        # Rewritten through a rename, like every other artifact this writes: a
        # crash mid-rewrite must not leave half a curve behind.
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8")
        temporary.replace(path)
    return path


def kept_history_lines(path: Path, *, start_step: int) -> tuple[list[str], int | None]:
    """The lines of ``path`` a run starting at ``start_step`` keeps, and the
    line number of a torn last line it drops (or None).

    Read-only, so main() runs it before the model load and open_step_history
    again before the first step. A resume keeps the rows of the steps before
    its start; a run from step 0 keeps every row. Appends are not fsynced, so a
    node crash mid-append can tear the LAST line -- a step at or past the last
    checkpoint, which a resume drops anyway -- and it is dropped at any start
    step, so the next append starts a clean line. An unreadable line anywhere
    else, or text that is not UTF-8, means the file was edited or corrupted: a
    ValueError naming it.
    """

    if not path.is_file():
        return [], None
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError(
            f"{path} is not UTF-8 text ({error}); a crash cannot write that, so "
            "this file was edited or corrupted. Move it aside and run again"
        ) from error
    rows = [
        (number, line)
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]
    kept, torn = [], None
    for index, (number, line) in enumerate(rows):
        try:
            step = json.loads(line)["step"]
            # Checked at every start step, so a line counts as a record or
            # not whatever step the run starts at.
            if type(step) is not int:
                raise TypeError(f"step {step!r} is not an integer")
            keep = start_step == 0 or step < start_step
        except (ValueError, KeyError, TypeError) as error:
            if index < len(rows) - 1:
                raise ValueError(
                    f"{path}:{number}: not a step record ({error}); only the last "
                    "line can be torn by a crash, so this file was edited or "
                    "corrupted. Move it aside and run again"
                ) from error
            torn = number
            continue
        if keep:
            kept.append(line)
    return kept, torn


def append_step_history(path: Path, outcome: StepOutcome, *, pool: str | None = None) -> None:
    """Flush one step's record, as its own line, before the next step begins.

    Opened and closed per step deliberately: the point of the file is that it
    survives a `kill -9` at the wall clock, which a buffered handle held across
    the loop would not. One open per step is nothing against a step measured in
    seconds of GPU work.

    `pool` is the step's pool label in a run with an extra pool, written as a
    `pool` key; without one no key is written, so a single-source run's rows
    keep their shape.  A run cannot switch between the two -- the sampler
    identity is a refused resume key -- so one file never mixes them.
    """

    record = asdict(outcome)
    if pool is not None:
        record["pool"] = pool
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def _check_visual_scenes_held_out(requested, held_out) -> None:
    """Refuse an ``--eval_visual_scenes`` name that is not a held-out scene.

    main() calls it before the model load, once the held-out set's names are
    read -- the scene list's or the benchmark's -- so a misspelt name costs
    seconds rather than a load and a held-out preflight; its dump would never
    be written, while the run would read as having produced it. ``all`` names
    nothing to check. The parse-time half (``all`` alone, no duplicates) is
    ``_validate_args``'s; whether a named scene can be supervised is known only
    after the preflight, so ``_resolve_visual_scenes`` refuses that.
    """

    if not requested or list(requested) == ["all"]:
        return
    unknown = sorted(set(requested) - set(held_out))
    if unknown:
        raise ValueError(
            f"--eval_visual_scenes names {unknown}, which are not held-out scenes; "
            f"the held-out set is {sorted(held_out)}"
        )


def _resolve_visual_scenes(
    requested, held_out, *, unsupervisable
) -> frozenset[str]:
    """The held-out scenes ``--eval_visual_scenes`` dumps, refused where it cannot.

    ``all`` is every held-out scene the preflight found supervisable: the eval
    skips the others at every boundary, so there is nothing to dump for them.
    An explicitly named scene is refused instead when it is unsupervisable --
    the dump asked for would never be written, while the run would read as
    having produced it. A name outside the held-out set never reaches here:
    main() refused it before the model load (``_check_visual_scenes_held_out``).
    """

    if not requested:
        return frozenset()
    if list(requested) == ["all"]:
        return frozenset(held_out) - frozenset(unsupervisable)
    unscorable = sorted(set(requested) & set(unsupervisable))
    if unscorable:
        raise ValueError(
            f"--eval_visual_scenes names {unscorable}, which no anchor can "
            "supervise: the eval skips them at every boundary, so their dump "
            "would never be written"
        )
    return frozenset(requested)


def _fork_commit(repo: Path) -> str | None:
    """HEAD of the git checkout at ``repo``, or None outside one.

    The commit the visual dump records, so the model on screen names the code
    that produced it. On the cluster HEAD is the pinned commit: 4I4's
    ``require_pin`` refuses a checkout at any other HEAD. It only warns on
    uncommitted changes, though, so those -- on the cluster or locally -- are
    not reflected here. None rather than an error without git or a checkout:
    the dump is a viewer aid and must not end a run.
    """

    try:
        completed = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = completed.stdout.strip()
    return commit if completed.returncode == 0 and commit else None


@dataclass(frozen=True)
class HeldOut:
    """The held-out set a run scores: its plans and where they load from.

    ``scene_provider`` serves ``plans`` -- the training provider for
    --val_scenes_file's scenes, which the replay protocol loads like any step,
    or a :class:`arc.training.scene_provider.BenchmarkClipSceneProvider`,
    which reads a benchmark's clip set. ``benchmark`` is what the eval records
    about a benchmark (see :func:`_benchmark_record`), None for a scene list.
    """

    plans: list
    scene_provider: object
    benchmark: dict | None


def run_training(
    *,
    model,
    optimizer,
    scaler,
    plans,
    args,
    scene_provider,
    step_fn=train_step,
    finish_window_fn=finish_window,
    output_dir: Path,
    held_out: HeldOut | None = None,
) -> dict:
    """The loop: schedule, step, guard, checkpoint, and stop when asked.

    ``scene_provider`` and ``step_fn`` are injected so the loop can be driven end
    to end without a GPU or a scene source -- which is what lets resume, the
    schedule and the cache be tested at all, and is also the seam the real scene
    source plugs into: main() builds MVTrackerSceneProvider and wraps it.
    ``finish_window_fn`` is the same seam for the one boundary the loop closes
    itself -- a window whose last micro-step lost its scene -- so those tests
    need no model with a real backbone either. ``held_out`` is the set scored at
    every --eval_every, with its own provider, or None for no held-out eval.

    Under ``WORLD_SIZE > 1`` (``args.world_size``; main() joined the process
    group, a test joins a gloo one) ``plans`` is this rank's shard, and the loop
    changes in four places, each entered by every rank alike: the stop flag is
    agreed at every window top, every window closes through
    :func:`close_window_across_ranks` -- ``finish_window_fn`` then runs on the
    average -- the replicas are compared before the first step, at every
    checkpoint boundary and at the end, and the run totals are gathered once
    after the loop. Rank 0 alone writes history.jsonl and train_state.pt, runs
    the held-out eval and prints the run's lines; every rank still runs the
    held-out preflight, so a bad set is refused on every rank alike. The skip
    guards and the headroom check stay per rank, on its own counts.
    """

    # Captured BEFORE any optimizer.load_state_dict: that call overwrites each
    # group's lr with the decayed value from the checkpoint, so capturing after
    # would restart the cosine from the decayed rate and compound it once per
    # resume, with nothing raising anywhere.
    base_learning_rates = capture_base_learning_rates(optimizer)
    start_step = 0
    resumed_from = None
    resume_warnings = []
    # One process per GPU or one process: which rank this is, and whether it owns
    # the run's files and lines. At one rank nothing below touches
    # torch.distributed, so the single-process run is the one it always was.
    distributed = args.world_size > 1
    if distributed and get_world_size() != args.world_size:
        raise RuntimeError(
            f"WORLD_SIZE is {args.world_size} but the process group holds "
            f"{get_world_size()} rank(s); the group must be joined before training"
        )
    rank = get_rank()
    owner = rank == 0
    # Every rank prints its own skip lines, and loop step numbers repeat across
    # ranks, so those lines name the rank -- only above one, so a
    # single-process run's lines are the ones it always printed.
    rank_log = f" rank={rank}" if distributed else ""
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    replica_checks = 0

    if args.resume:
        from arc.training.checkpoint import load_temporal_tracking_checkpoint

        payload = read_trainer_state(args.resume)
        # Before any state is restored: a refused resume must leave the model,
        # optimizer and RNG streams exactly as built. main() ran the same checks
        # before the model load; they run again here for every direct caller.
        # Their warnings are printed just before the first step, once nothing
        # before it can refuse.
        resume_warnings = check_resume_payload(payload, args, plans=plans)
        resume_step = int(payload["step"])
        # The run's frozen alpha, restored before the first resumed step so it
        # is not re-resolved against a model that has since moved. Not a flag and
        # so not in either resume tier: it is derived state the checkpoint
        # carries, and a segment that re-derived it would descend toward a
        # different optimum while the step counter continued.
        restored_alpha = (payload.get("settings") or {}).get(
            "resolved_confidence_alpha"
        )
        if restored_alpha is not None:
            args.resolved_confidence_alpha = float(restored_alpha)
        # The weights, through the existing strict loader rather than a second
        # copy of the same overlay: it checks the key set against the model's own
        # trainable parameters, so a patch whose tensors differ from them is
        # refused here instead of silently restoring a subset. (Another freeze
        # mode never gets this far: check_resume_payload refused it above.)
        load_temporal_tracking_checkpoint(model, args.resume)
        optimizer.load_state_dict(payload["optimizer"])
        stored = [float(value) for value in payload["base_learning_rates"]]
        if stored != base_learning_rates:
            # With the other resume warnings, just before the first step.
            resume_warnings.append(
                f"WARNING --resume carries base rates {stored} but this "
                f"invocation's flags give {base_learning_rates}; the checkpoint's "
                "are authoritative, so the flag change has NOT taken effect"
            )
        base_learning_rates = stored
        start_step = resume_step
        restore_rng_state(payload["rng"])
        if payload.get("scaler") is not None:
            scaler.load_state_dict(payload["scaler"])
        resumed_from = str(args.resume)
        if owner:
            print(f"resumed from {resumed_from} at step {start_step}")

    # Every rank must enter the loop on the same weights at the same step. A
    # fresh run builds them alike from --seed; a resume reads train_state.pt on
    # every rank, and a requeue overlap can republish that file between two
    # ranks' reads (see arc.training.trainer_state), which would leave the ranks
    # training different weights while every number looked healthy.
    if distributed:
        check_replicas(
            trainable, where="before the first step", extra={"start_step": start_step}
        )
        replica_checks += 1

    # Wrapped here rather than in main() so the wiring is on the path the CPU
    # tests already drive; main() cannot run without a GPU, so a fix installed
    # there would be untested by construction. The held-out set's provider is
    # wrapped the same way, and the preflight and every eval read it.
    scene_provider = cuda_scene_provider(scene_provider)
    cache = SceneCache(scene_provider, size=args.scene_cache)
    val_plans = held_out.plans if held_out is not None else []
    val_scene_provider = (
        cuda_scene_provider(held_out.scene_provider) if held_out is not None else None
    )

    # Prove every held-out scene loads, moves to the GPU and can be supervised
    # BEFORE spending training time on it. main() already refused a missing
    # --val_data_root and any listed name its pool lacks, before the model load;
    # without this, a listed scene that fails to load surfaces at the first
    # eval, which at --eval_every 500 is hours into a two-day allocation, and
    # the eval's own load is not covered by the step loop's skip policy, so it
    # would end the run. This also exercises the CUDA move against the real
    # provider at step 0.
    # Deliberately NOT retained: this is a reachability check, not a cache, and
    # holding every held-out scene resident would cost GiB at a peak already
    # close to the guard.
    #
    # Correspondences are built too, not just the load. The eval skips a scene no
    # anchor can supervise instead of dying on it, which is right per scene and
    # wrong for a whole set: an unsupervisable held-out set would otherwise spend
    # two days writing `scenes: 0` and a null loss at every boundary, producing no
    # curve at all -- the same "run that reads as complete and measured nothing"
    # this preflight already exists to prevent. Measured at ~11 us/query, so
    # <=~260ms per scene against a load already costing seconds.
    from arc.training import build_anchor_correspondences

    # What the held-out window actually seats, computed once: flags alone decide
    # it and flags do not move mid-run. Under --adaptive_query_anchors this is a
    # subset of args.query_anchors, and it is what the eval applies -- so it is
    # what the refusal below names and what every metrics.json records.
    val_anchors = _val_anchor_spec(args) if val_plans else []
    # The reading the held-out eval scores on, resolved once for the same
    # reason: the training source unless an eval flag overrides it.
    eval_anchor_source = _eval_query_anchor_source(args)
    # The eval's extra anchors and the benchmark it scores, if any: eval-only,
    # resolved once like the two above.
    eval_query_anchors = _eval_anchor_spec(args)
    benchmark = held_out.benchmark if held_out is not None else None
    unsupervisable: list[dict] = []
    for plan in val_plans:
        val_scene = val_scene_provider(plan)
        val_correspondences, val_eligibility = build_anchor_correspondences(val_scene)
        if val_correspondences.count == 0:
            unsupervisable.append(
                {
                    "scene": plan.seq_name,
                    "eligibility": compact_eligibility(val_eligibility),
                }
            )
        del val_scene
    if val_plans:
        if len(unsupervisable) == len(val_plans):
            raise RuntimeError(
                f"None of the {len(val_plans)} held-out scenes can be supervised "
                f"under the anchors its window seats, {val_anchors}, so the run "
                "would produce no held-out curve. The eligibility split for "
                f"{unsupervisable[0]['scene']} says why: of "
                f"{unsupervisable[0]['eligibility']['total_query_count']} queries, "
                f"rejected={unsupervisable[0]['eligibility']['rejected']}"
            )
        if owner:
            for entry in unsupervisable:
                print(
                    f"held_out_preflight scene={entry['scene']} unsupervisable: "
                    f"rejected={entry['eligibility']['rejected']}; it will be skipped "
                    "at every eval"
                )
            print(
                f"held_out_preflight_ok={len(val_plans) - len(unsupervisable)}/{len(val_plans)}"
            )
    # The visual dump's scenes, resolved and checked here, before any step:
    # this is the first point the preflight has said which held-out scenes can
    # be supervised (main() refused a name outside the set before the load).
    # The run identity the dump records is read once, and only when something
    # will be dumped.
    visual_scenes = _resolve_visual_scenes(
        args.eval_visual_scenes,
        [plan.seq_name for plan in val_plans],
        unsupervisable=[entry["scene"] for entry in unsupervisable],
    )
    # Rank 0's own rows only: the file is the run's, and a resume rewrites it
    # through a fixed .tmp name that two writers would interleave. Before the
    # warnings below, since it refuses a file with an unreadable line before
    # its last.
    history_path = open_step_history(output_dir, start_step=start_step) if owner else None
    # The resume's warnings, on rank 0 only like the run's other run-level
    # lines (each rank prints only its own skip lines), and here, after every
    # check that could still refuse the run before its first step -- the
    # resume block's own, the replica check, the held-out preflight, the visual
    # scenes, the history file's read -- so a line saying a value is stored
    # from this segment on never precedes a refusal.
    if owner:
        for line in resume_warnings:
            print(line, file=sys.stderr)
    run_identity = (
        {
            "checkpoint_dir": args.checkpoint_dir,
            "commit": _fork_commit(Path(__file__).resolve().parent),
        }
        if visual_scenes
        else None
    )
    history: list[StepOutcome] = []
    evaluations: list[dict] = []
    # Per-stage eligibility, summed over this invocation's executed steps, so
    # whether an anchor set saturates eligibility on the real stream is read
    # off run_summary.json instead of extrapolated from a single scene.
    # steps_counted is the denominator; injected step functions that report no
    # eligibility contribute nothing, and neither does a skipped step -- a lost
    # scene, or one no anchor could supervise, whose split is recorded in
    # unsupervisable_steps instead of folded in here.
    eligibility_totals = {
        "steps_counted": 0,
        "total_query_count": 0,
        "eligible_query_count": 0,
        "rejected": dict.fromkeys(ELIGIBILITY_REJECTION_STAGES, 0),
    }
    # How many anchors the executed steps actually realized. Under
    # --adaptive_query_anchors the spec is a ceiling, so what a run supervised
    # is no longer readable off the spec -- these say it instead of leaving it
    # to be inferred. Same scope as eligibility_totals, and the same denominator
    # rule: a step whose outcome carries no counts contributes nothing. Seated
    # only -- whether an anchor supervised nothing is per step, and history.jsonl
    # already records it exactly, naming the anchor.
    seated_anchor_counts: Counter = Counter()
    anchor_count_steps = 0
    # Summed over the run, and warned about ONCE: a 20k-step trainer that warned
    # per step would bury the first occurrence -- which is the one worth reading
    # -- under thousands of repeats. Every step's own counts stay in
    # history.jsonl regardless.
    confidence_dropped_totals: Counter = Counter()
    # Steps the velocity term ran on, split by whether the window offered it a
    # pair. Both stay 0 on a run that never enabled it, which
    # settings.velocity_weight above is what disambiguates -- the same
    # convention confidence_dropped_totals keeps.
    velocity_steps_supervised = 0
    velocity_steps_without_a_pair = 0
    warned_about_dropped_confidence = False
    scene = None
    interrupted = None
    last_saved_step = None
    scene_load_skips: Counter = Counter()
    consecutive_skips = 0
    # With an extra pool, both skip guards also run per pool, on that pool's own
    # attempts: a pool drawn on a small share of the steps would otherwise fail
    # under the global fraction and never put enough failures back to back to
    # trip the consecutive rule, and the run would train on the other pool alone.
    pool_labels = _pool_labels(args)
    pool_attempted: Counter = Counter()
    pool_scene_skips: dict[str, Counter] = {
        label: Counter() for label in (pool_labels or {}).values()
    }
    pool_consecutive_skips: Counter = Counter()
    # Each pool's unsupervisable steps by reason, as the run's are below.
    pool_unsupervisable: dict[str, Counter] = {
        label: Counter() for label in (pool_labels or {}).values()
    }
    # Steps whose scene loaded but which no anchor could supervise -- no seated
    # anchor reached a query, or the reconstruction could not be aligned -- one
    # record each with the reason and the split that says why, and their count
    # by reason, which the bound reads. Kept apart from scene_load_skips: the
    # remedy for those is the data root.
    unsupervisable_steps: list[dict] = []
    unsupervisable_reasons: Counter = Counter()
    # Steps tried in THIS invocation, the denominator both skip guards and the
    # end-of-run print share. Bound before the loop so a run that starts at
    # its horizon still reports 0.
    attempted = 0
    # The window arithmetic, bound once. Every CLI count stays in micro-steps;
    # the optimizer's horizon is derived by ceil so a partial final window
    # counts as the one step it takes. At accum=1 both ceils are the identity.
    accum = args.grad_accum
    optimizer_horizon = -(-args.num_steps // accum)
    warmup_horizon = -(-args.warmup_steps // accum)
    # Micro-steps EXECUTED in the open window -- not `step % accum`, so a window
    # whose first plans lost their scenes still zero_grads on the first
    # micro-step that actually runs, and an all-skipped window takes no step.
    window_executed = 0
    # The open window's summed `loss` over this rank's executed micro-steps:
    # what the cross-rank mean on rank 0's step= line is built from.
    window_loss_sum = 0.0
    checkpoint_due = False

    for step in range(start_step, args.num_steps):
        if step % accum == 0:
            # Only at a window top: between micro-steps the model carries
            # half-accumulated gradients no checkpoint records, so stopping
            # there would silently drop part of a window on resume.
            signal_name = stop_requested()
            if distributed:
                # Every rank reaches every window top, so this is where a stop
                # one rank received becomes every rank's stop, at this step.
                signal_name = agree_on_stop(signal_name)
            if signal_name is not None:
                interrupted = signal_name
                if owner:
                    print(
                        f"{signal_name} received; checkpointing at step {step} "
                        "and exiting 0"
                    )
                break

        # A pure function of the WINDOW index against the derived horizons, so
        # the rate moves only at boundaries; re-applying the same value on each
        # mid-window micro-step changes nothing. warmup_cosine_scale's own
        # warmup>=total refusal thereby compares the derived counts too.
        scale = warmup_cosine_scale(
            step // accum,
            warmup_steps=warmup_horizon,
            total_steps=optimizer_horizon,
            min_lr_scale=args.min_lr_scale,
        )
        learning_rates = apply_learning_rate(optimizer, base_learning_rates, scale)

        plan = plans[step % len(plans)]
        attempted = step - start_step + 1
        pool = None if pool_labels is None else pool_labels[plan.data_root]
        pool_log = "" if pool is None else f" pool={pool}"
        if pool is not None:
            pool_attempted[pool] += 1
        # Drop this loop's own reference before the cache loads the next scene, or
        # the old one stays alive across the load and two are resident at the peak.
        scene = None
        try:
            scene = cache.get(plan)
        except SceneProviderError as error:
            # Skip the step, but ADVANCE THE COUNTER. The premise is a curve that
            # overlays MVTracker's step for step: retrying with the next plan would
            # put a different scene at this step and desynchronise the two runs for
            # the rest of the run. Losing one sample in thousands does not.
            cause = scene_skip_cause(error)
            scene_load_skips[cause] += 1
            consecutive_skips += 1
            print(f"step={step} scene={plan.seq_name}{pool_log}{rank_log} skipped: {error}")
            check_scene_skip_rate(
                scene_load_skips,
                attempted=attempted,
                consecutive=consecutive_skips,
                max_fraction=args.max_scene_skip_fraction,
                max_consecutive=args.max_consecutive_scene_skips,
            )
            if pool is not None:
                pool_scene_skips[pool][cause] += 1
                pool_consecutive_skips[pool] += 1
                check_scene_skip_rate(
                    pool_scene_skips[pool],
                    attempted=pool_attempted[pool],
                    consecutive=pool_consecutive_skips[pool],
                    max_fraction=args.max_scene_skip_fraction,
                    max_consecutive=args.max_consecutive_scene_skips,
                    pool=pool,
                )

        # A window closes on its Nth micro-step or on the run's last one -- the
        # partial final window of a num_steps not divisible by accum still
        # steps, with the same 1/accum divisor, since the ceil horizon already
        # counted it.
        window_end = ((step + 1) % accum == 0) or (step + 1 == args.num_steps)

        # Deliberately NOT `continue`: the eval and checkpoint boundaries below
        # are properties of the step *number*, not of whether this step produced
        # a gradient. Skipping past them would drop the held-out point whenever a
        # scene failed to load exactly on an --eval_every boundary -- a hole in
        # the one curve this trainer exists to produce, with nothing in the
        # output saying why. The eval scores the model against held-out scenes
        # and does not depend on this step's scene at all.
        outcome = None
        if scene is not None:
            # The scene LOADED, whatever happens next: the consecutive-load
            # streak ends here even if the step below turns out unsupervisable.
            consecutive_skips = 0
            if pool is not None:
                pool_consecutive_skips[pool] = 0
            try:
                outcome = step_fn(
                    model=model,
                    scene=scene,
                    plan=plan,
                    optimizer=optimizer,
                    scaler=scaler,
                    precision=args.precision,
                    huber_delta_m=args.huber_delta_m,
                    grad_clip=args.grad_clip,
                    confidence_weight=args.confidence_weight,
                    confidence_alpha=args.resolved_confidence_alpha,
                    sync_weight=args.sync_weight,
                    velocity_weight=args.velocity_weight,
                    point_weight=args.point_weight,
                    learning_rates=learning_rates,
                    step=step,
                    accum_steps=accum,
                    window_start=(window_executed == 0),
                    # Above one rank the loop closes every window itself, on
                    # the cross-rank average; a step on this rank's own
                    # gradient would be a different update on every rank.
                    window_end=window_end and not distributed,
                    merge_synchronized_slots=args.merge_synchronized_slots,
                    refine_iters=args.refine_iters,
                    refine_gamma=args.refine_gamma,
                    query_anchor_source=args.query_anchor_source,
                )
            except UnsupervisableSceneError as error:
                # Skipped like a scene that failed to load, and for the same
                # reason the counter still ADVANCES (see above). Its own tally
                # and its own guard: this scene loaded, so it is neither a
                # broken root nor a run of load failures. Raised before any
                # backward, so the window's accumulated gradient is untouched and
                # window_executed stays put.
                unsupervisable = {
                    "step": step,
                    "scene": error.scene,
                    "reason": error.reason,
                    "eligibility": error.eligibility,
                }
                if pool is not None:
                    unsupervisable["pool"] = pool
                # The step number repeats on every rank, so the record names
                # the rank -- only above one, like the line below.
                if distributed:
                    unsupervisable["rank"] = rank
                unsupervisable_steps.append(unsupervisable)
                print(f"step={step} scene={plan.seq_name}{pool_log}{rank_log} skipped: {error}")
                unsupervisable_reasons[error.reason] += 1
                check_unsupervisable_rate(
                    unsupervisable_reasons,
                    attempted=attempted,
                    max_fraction=args.max_unsupervisable_fraction,
                )
                if pool is not None:
                    pool_unsupervisable[pool][error.reason] += 1
                    check_unsupervisable_rate(
                        pool_unsupervisable[pool],
                        attempted=pool_attempted[pool],
                        max_fraction=args.max_unsupervisable_fraction,
                        pool=pool,
                    )
        if outcome is not None:
            window_executed += 1
            window_loss_sum += outcome.loss
        # Above one rank every window closes here, on EVERY rank -- one that
        # executed nothing in it included, or the others would wait in the
        # all-reduce for it -- and before the step's record below, which carries
        # the close's norms and a peak that covers it.
        closing = None
        if distributed and window_end:
            closing = close_window_across_ranks(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                grad_clip=args.grad_clip,
                executed_steps=window_executed,
                loss_sum=window_loss_sum,
                finish_window_fn=finish_window_fn,
            )
            if outcome is not None:
                # What a single-process closing row carries: the averaged
                # gradient's norms, and a peak that includes the all-reduce and
                # the optimizer step -- train_step read its own before this
                # close ran, and the counter has not been reset since.
                outcome.gradient_norms = closing.norms
                if torch.cuda.is_available():
                    outcome.peak_bytes = int(torch.cuda.max_memory_allocated())
        if outcome is not None:
            # Pin what the first executed step resolved, so every later step
            # descends toward the same optimum. Written back onto args because
            # that is what _checkpoint_settings reads, which is how the value
            # survives a requeue. Once a float it never moves again.
            if outcome.confidence_alpha is not None:
                args.resolved_confidence_alpha = outcome.confidence_alpha
            check_device_headroom(
                outcome.peak_bytes, step=step, max_fraction=args.max_device_fraction
            )
            history.append(outcome)
            # Before the eval and checkpoint boundaries below, so the step's
            # record is on disk even if one of them is what kills the run.
            if history_path is not None:
                append_step_history(history_path, outcome, pool=pool)
            if outcome.eligibility is not None:
                eligibility_totals["steps_counted"] += 1
                eligibility_totals["total_query_count"] += int(
                    outcome.eligibility["total_query_count"]
                )
                eligibility_totals["eligible_query_count"] += int(
                    outcome.eligibility["eligible_query_count"]
                )
                for stage, count in outcome.eligibility["rejected"].items():
                    eligibility_totals["rejected"][stage] = eligibility_totals[
                        "rejected"
                    ].get(stage, 0) + int(count)
            if outcome.anchor_sample_counts is not None:
                anchor_count_steps += 1
                seated_anchor_counts[len(outcome.anchor_sample_counts)] += 1
            if outcome.confidence_dropped:
                confidence_dropped_totals.update(outcome.confidence_dropped)
                if outcome.confidence_dropped.get("total", 0) and not (
                    warned_about_dropped_confidence
                ):
                    warned_about_dropped_confidence = True
                    dropped = outcome.confidence_dropped
                    print(
                        f"WARNING step={step}{rank_log}: {dropped['total']} sparse sample(s) "
                        "were dropped from the confidence term as non-finite "
                        f"(target={dropped['target_nonfinite']}, "
                        f"prediction={dropped['prediction_nonfinite']}, "
                        f"confidence={dropped['confidence_nonfinite']}). `expp1` is "
                        "1+exp(x) and overflows to inf above a float32 logit of "
                        "about 88.7, so the confidence figures "
                        "from here on describe a subset -- and the per-anchor "
                        "confidence shares, which cannot see finiteness, no longer "
                        "match the mask the loss reduced over. Warned once; every "
                        "step's counts are in history.jsonl and the run total is in "
                        "run_summary.json.",
                        file=sys.stderr,
                    )
            # None means the term was off for the run; a summed 0 means it was on
            # and this step's window carried no adjacent-time pair, which is a
            # narrow window rather than a fault.
            if outcome.anchor_velocity_counts is not None:
                if sum(outcome.anchor_velocity_counts) > 0:
                    velocity_steps_supervised += 1
                else:
                    velocity_steps_without_a_pair += 1
            # Absent on a position-only step, so the line a zeros-control run
            # prints is the one it printed before the terms existed.
            breakdown_log = (
                ""
                if outcome.loss_breakdown is None
                else " breakdown="
                + ",".join(
                    f"{name}={value:.6g}"
                    for name, value in outcome.loss_breakdown.items()
                )
            )
            # Absent at --refine_iters 1 on the same rule; at K > 1 the K
            # per-pass Hubers in pass order, the last of which is `loss`.
            # Rounded so the list stays one readable line.
            iterations_log = (
                ""
                if outcome.iteration_losses is None
                else f" iters={[round(value, 8) for value in outcome.iteration_losses]}"
            )
            # Rank 0's line only; on a window-closing step above one rank it
            # also carries the window's cross-rank mean (_window_log).
            if owner:
                print(
                    f"step={step}/{args.num_steps} scene={outcome.seq_name}{pool_log} "
                    f"loss={outcome.loss:.8f} metric_error_m={outcome.metric_error_m:.8f} "
                    f"lr={learning_rates[0]:.3g} align_scale={outcome.alignment_scale:.6f} "
                    f"align_residual_m={outcome.alignment_residual_m:.6f} "
                    f"samples={outcome.sample_count} "
                    f"peak_gib={outcome.peak_bytes / 2**30:.1f}"
                    f"{breakdown_log}"
                    f"{iterations_log}"
                    f"{_window_log(closing, args.world_size)}"
                )
        elif not distributed and window_end and window_executed > 0:
            # The window's closing micro-step was skipped -- its scene lost, or
            # loaded but unsupervisable -- but earlier micro-steps already
            # accumulated gradient: close the window now or it leaks into the
            # next one. The norms have no history row to live on -- a skipped
            # step writes none -- so they are dropped. Unreachable at accum=1,
            # where a skipped step leaves window_executed at 0. Above one rank
            # the close above already ran.
            finish_window_fn(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                grad_clip=args.grad_clip,
            )
        if closing is not None and outcome is None and owner:
            # Rank 0 skipped the closing micro-step, so its own line above was
            # not printed; the window's cross-rank figures still get one.
            print(f"step={step}/{args.num_steps}{_window_log(closing, args.world_size)}")
        if window_end:
            window_executed = 0
            window_loss_sum = 0.0

        completed = step + 1
        # The eval cadence stays in micro-steps -- RCMV_EVAL_EVERY is pinned to
        # the paired run's CURVE_EVAL_FREQ, so the two curves overlay row for
        # row. An eval landing mid-window is safe (no_grad, RNG and module
        # modes restored, .grad untouched), but its allocations fold into the
        # window's peak_bytes reading, since the counter resets only at the
        # next window start; keep --eval_every divisible by --grad_accum to
        # keep the figure clean. Rank 0's alone above one rank: the replicas are
        # identical, so one score is the run's, and the others wait for it at
        # their next collective (--collective_timeout_minutes bounds the wait).
        if owner and val_plans and args.eval_every and completed % args.eval_every == 0:
            metrics = evaluate_held_out(
                model=model,
                plans=val_plans,
                scene_provider=val_scene_provider,
                precision=args.precision,
                huber_delta_m=args.huber_delta_m,
                step=completed,
                output_dir=output_dir,
                query_anchors=val_anchors,
                # The run's frozen alpha, which sets the bundles' reference
                # occlusion threshold. Still None here on a position-only run, and
                # on an 'auto' run's eval before the first executed step -- both
                # write `conf` with no `occ`.
                confidence_alpha=args.resolved_confidence_alpha,
                merge_synchronized_slots=args.merge_synchronized_slots,
                # The anchor the run trains against, recorded, and the one the
                # eval scores on -- the same unless an eval flag overrides it.
                query_anchor_source=args.query_anchor_source,
                eval_query_anchor_source=eval_anchor_source,
                # The run's own count, so the held-out curve measures the
                # model as trained and every pass is scored.
                refine_iters=args.refine_iters,
                # Eval-only, like the eval's anchor source: resolved at the
                # preflight above and never stored in the checkpoint.
                visual_scenes=visual_scenes,
                visual_stride=args.eval_visual_stride,
                run_identity=run_identity,
                # Eval-only too, and resolved before the loop like the source.
                eval_query_anchors=eval_query_anchors,
                benchmark=benchmark,
            )
            evaluations.append(metrics)
            print(
                f"eval step={completed} scenes={metrics['scenes']} "
                f"skipped={len(metrics['skipped_scenes'])} "
                f"held_out_loss={metrics['position_loss']} "
                f"held_out_metric_error_m={metrics['metric_error_m']} "
                f"shuffled={metrics['position_loss_shuffled']} "
                # None here says the bundles carry no `occ`, which is the one
                # thing about them a reader cannot infer from the loss curve.
                f"conf_tau={metrics['confidence_tau']}"
            )
        # Deferred to the next window boundary: a mid-window save would record a
        # step whose window's gradients are half-accumulated and unrecoverable.
        # Several due-marks inside one window coalesce into the one boundary
        # write; a mark still pending when the loop ends is covered by the tail
        # write below. At accum=1 every step is a boundary, so the writes land
        # on exactly the steps they always did.
        if args.save_every and completed % args.save_every == 0:
            checkpoint_due = True
        if checkpoint_due and completed % accum == 0:
            # A property of the step number, so every rank reaches it alike:
            # the replicas are compared here, before rank 0 writes its own out
            # as the run's -- a diverged state is never written.
            if distributed:
                check_replicas(trainable, where=f"at the step {completed} checkpoint")
                replica_checks += 1
            if owner:
                _write_checkpoint(
                    model,
                    optimizer,
                    scaler,
                    base_learning_rates,
                    step=completed,
                    output_dir=output_dir,
                    args=args,
                )
            last_saved_step = completed
            checkpoint_due = False

    # This rank's totals, then the run's: one gather that every rank reaches,
    # here after the loop, summed or concatenated or maxed by
    # _combine_run_totals -- which hands a single rank's own back unchanged.
    # The peak is this rank's run-wide one: the max over its per-step readings
    # (train_step resets the counter at every window start, so each covers its
    # window) with the tail since the last reset folded in -- the final eval's
    # allocations; the tail checkpoint write below moves nothing to the device.
    local_peak = max((outcome.peak_bytes for outcome in history), default=0)
    if torch.cuda.is_available():
        local_peak = max(local_peak, int(torch.cuda.max_memory_allocated()))
    local_totals = {
        "attempted": attempted,
        "last_executed": history[-1].step + 1 if history else None,
        "scene_load_skips": scene_load_skips,
        "pool_scene_skips": pool_scene_skips,
        "unsupervisable_steps": unsupervisable_steps,
        "eligibility_totals": eligibility_totals,
        "anchor_count_steps": anchor_count_steps,
        "seated_anchor_counts": seated_anchor_counts,
        "confidence_dropped_totals": confidence_dropped_totals,
        "velocity_steps_supervised": velocity_steps_supervised,
        "velocity_steps_without_a_pair": velocity_steps_without_a_pair,
        "scene_cache": {"hits": cache.hits, "misses": cache.misses},
        "peak_bytes": local_peak,
    }
    totals = _combine_run_totals(
        gather_objects(local_totals) if distributed else [local_totals]
    )
    # The last comparison, before the tail write below -- so a run whose
    # replicas drifted after its last boundary leaves that verified checkpoint
    # as the resume point rather than writing over it.
    if distributed:
        check_replicas(trainable, where="at the end of the run")
        replica_checks += 1
    # The global record, not rank 0's history: above one rank a window can step
    # on the other ranks' draws alone, and a count or checkpoint step read off
    # rank 0's rows would record a stepped window as never trained -- and a
    # resume would replay it on top of the weights it already moved. At one rank
    # the record IS this rank's history.
    last_executed = totals["last_executed"]
    completed_steps = (
        (step + 1)
        if last_executed is not None and interrupted is None
        else (last_executed if last_executed is not None else start_step)
    )
    # completed_steps stays the truthful micro-step count for run_summary and
    # the gate. The checkpoint's step is ceiled to its window boundary on an
    # interrupt: a stop only breaks at a window top, so the only way
    # completed_steps lands mid-window is trailing SKIPPED micro-steps -- and
    # their window's optimizer step already fired (via the fallback above),
    # counting them as zero draws. Recording the boundary means the resume does
    # not replay a window that already stepped; a fully-skipped trailing window
    # never stepped, ceils to the boundary it started on, and is re-attempted,
    # exactly as an unaccumulated run re-attempts a skipped step. At accum=1
    # this is completed_steps verbatim.
    checkpoint_step = (
        -(-completed_steps // accum) * accum
        if interrupted is not None and accum > 1
        else completed_steps
    )
    # A clean run whose last step lands on a --save_every boundary has already
    # written exactly this state. The rename is atomic and the content identical,
    # so repeating it is harmless -- but it is a multi-GB write to shared storage
    # at the end of every aligned run, for nothing.
    if owner and last_saved_step != checkpoint_step:
        _write_checkpoint(
            model,
            optimizer,
            scaler,
            base_learning_rates,
            step=checkpoint_step,
            output_dir=output_dir,
            args=args,
        )

    # Once, at the end, the way the held-out preflight reports its count. A zero
    # is a positive statement: every attempted step had something to train on.
    # The run's counts, over every rank's attempts.
    if owner:
        print(
            f"unsupervisable_steps={len(totals['unsupervisable_steps'])}"
            f"/{totals['attempted']}"
        )

    result = {
        "start_step": start_step,
        "completed_steps": completed_steps,
        "resumed_from": resumed_from,
        "interrupted_by": interrupted,
        "scene_cache": totals["scene_cache"],
        "scene_load_skips": dict(sorted(totals["scene_load_skips"].items())),
        # Steps whose scene loaded but could not be supervised -- no seated
        # anchor reached a query, or the reconstruction could not be aligned --
        # each with its reason and the split that says why: the eval's
        # skipped_scenes shape plus the step, and the pool and the rank where
        # those apply. A list rather than a count beside one: the count is its
        # length, and two facts cannot disagree.
        "unsupervisable_steps": totals["unsupervisable_steps"],
        "eligibility_totals": totals["eligibility_totals"],
        "realized_anchor_counts": {
            "steps_counted": totals["anchor_count_steps"],
            "seated": dict(sorted(totals["seated_anchor_counts"].items())),
        },
        # Empty dict rather than None when the term ran and dropped nothing: that
        # is a measurement ("the shares matched the mask all run"), and it reads
        # differently from a position-only run that never looked.
        "confidence_dropped_totals": dict(
            sorted(totals["confidence_dropped_totals"].items())
        ),
        "velocity_term_totals": {
            "steps_supervised": totals["velocity_steps_supervised"],
            "steps_without_a_pair": totals["velocity_steps_without_a_pair"],
        },
        # This rank's own rows, which on rank 0 are history.jsonl's.
        "history": history,
        "evaluations": evaluations,
        # The run-wide peak: above one rank the largest any rank's GPU reached.
        "peak_gpu_memory_bytes": totals["peak_bytes"],
        # The base rate of each optimizer group the run trained under: on a
        # --resume the checkpoint's, which win over the flags. main names them
        # for run_summary.json.
        "base_learning_rates": list(base_learning_rates),
    }
    # How many times the replicas were compared and matched -- every mismatch
    # raises -- above one rank only.
    if distributed:
        result["replica_checks"] = replica_checks
    # This invocation's load failures split by pool, by cause, with an extra pool
    # only -- the same scope as scene_load_skips, which totals them.
    if pool_labels is not None:
        result["scene_load_skips_by_pool"] = {
            label: dict(sorted(totals["pool_scene_skips"][label].items()))
            for label in sorted(totals["pool_scene_skips"])
        }
    return result


def _window_log(closing: WindowClose | None, world_size: int) -> str:
    """The cross-rank fields a window close adds to rank 0's step= line.

    Empty when no cross-rank close ran -- one rank, or a mid-window step -- so
    those lines are the ones they always were. ``world_loss`` is absent when no
    rank executed, where there is no mean to give; ``ranks`` is how many of the
    world executed, and so how many draws the step averaged over.
    """

    if closing is None:
        return ""
    ranks = f" ranks={closing.executed_ranks}/{world_size}"
    if closing.loss_mean is None:
        return ranks
    return f" world_loss={closing.loss_mean:.8f}{ranks}"


def _sum_counts(counts_by_rank) -> dict:
    """Key-wise sums in first-seen key order, zeros kept -- so one rank's
    counts come back exactly as they went in, unlike ``Counter`` addition,
    which drops every zero entry."""

    total: dict = {}
    for counts in counts_by_rank:
        for key, value in counts.items():
            total[key] = total.get(key, 0) + value
    return total


def _combine_run_totals(entries: list[dict]) -> dict:
    """The run's totals from every rank's own, given in rank order.

    Counts sum, lists concatenate in rank order, the last executed micro-step
    and the peak take the maximum. A single rank's entry comes back unchanged
    in every reported value, which is what keeps the single-process
    run_summary.json the one it always was.
    """

    eligibility = [entry["eligibility_totals"] for entry in entries]
    executed = [
        entry["last_executed"] for entry in entries if entry["last_executed"] is not None
    ]
    labels = list(entries[0]["pool_scene_skips"])
    return {
        "attempted": sum(entry["attempted"] for entry in entries),
        "last_executed": max(executed, default=None),
        "scene_load_skips": _sum_counts(entry["scene_load_skips"] for entry in entries),
        "pool_scene_skips": {
            label: _sum_counts(entry["pool_scene_skips"][label] for entry in entries)
            for label in labels
        },
        "unsupervisable_steps": [
            record for entry in entries for record in entry["unsupervisable_steps"]
        ],
        "eligibility_totals": {
            "steps_counted": sum(item["steps_counted"] for item in eligibility),
            "total_query_count": sum(item["total_query_count"] for item in eligibility),
            "eligible_query_count": sum(
                item["eligible_query_count"] for item in eligibility
            ),
            "rejected": _sum_counts(item["rejected"] for item in eligibility),
        },
        "anchor_count_steps": sum(entry["anchor_count_steps"] for entry in entries),
        "seated_anchor_counts": _sum_counts(
            entry["seated_anchor_counts"] for entry in entries
        ),
        "confidence_dropped_totals": _sum_counts(
            entry["confidence_dropped_totals"] for entry in entries
        ),
        "velocity_steps_supervised": sum(
            entry["velocity_steps_supervised"] for entry in entries
        ),
        "velocity_steps_without_a_pair": sum(
            entry["velocity_steps_without_a_pair"] for entry in entries
        ),
        "scene_cache": {
            "hits": sum(entry["scene_cache"]["hits"] for entry in entries),
            "misses": sum(entry["scene_cache"]["misses"] for entry in entries),
        },
        "peak_bytes": max(entry["peak_bytes"] for entry in entries),
    }


def _checkpoint_settings(args) -> dict:
    """The flags a resume must agree on, in the checkpoint's plain types.

    Built in one place so the writer and ``check_resume_settings`` cannot
    drift: the checker compares stored values against exactly this dict.
    """

    return {
        "observation_budget": args.observation_budget,
        "stride": args.stride,
        "min_views": args.min_views,
        "max_time_indices": args.max_time_indices,
        # The plan summary's name for --exclude_data_root, so the checkpoint
        # and run_summary.json read alike.
        "excluded_data_roots": list(args.exclude_data_root),
        # A manifest's truncation, for the record: which rows main() plans.
        # Compared through manifest_records below, by the steps it plans, not
        # by itself. None without it, which pool mode, refusing the flag,
        # always is.
        "max_records": None if args.max_records is None else int(args.max_records),
        # What a replayed manifest planned: how many rows it read, and the
        # count and hash of the steps they planned (plan_identity). Compared
        # by check_resume_manifest rather than either tier, since an append
        # changes no step a run trained before its old end: a changed planned
        # step -- an edited row, another file at the same path, a changed
        # planner -- is refused, a moved copy and an unwrapped append resume.
        # None in pool mode, which scene_sampler below identifies instead.
        "manifest_records": args.manifest_records,
        # Which scene source the stream was drawn from. None for a replayed
        # manifest, whose rows fix every draw; for a sampled pool the sampler's
        # identity -- pool path, index content hash, seed, canonical weights
        # and transform probability, plus the extra pool's path, index hash and
        # weight when there is one -- which with the plan keys above decides
        # every drawn step. A plain dict of str/int/float, so it round-trips
        # through weights_only=True and compares with == like any other value.
        "scene_sampler": args.scene_sampler,
        # The canonical order-preserving strings, as a list: torch.load with
        # weights_only=True hands back a list, and ['0:0'] != ('0:0',) would
        # spuriously refuse every legitimate resume if a tuple were stored.
        "query_anchors": list(args.query_anchors),
        # Half of what the spec means: the same strings supervise a different
        # set of observations depending on whether a step may drop from them.
        "adaptive_query_anchors": bool(args.adaptive_query_anchors),
        # The held-out window's shape, and under --adaptive_query_anchors also
        # the eval's anchor count, since the window drops every slot it cannot
        # seat. A list rather than a set: the order decides which camera is slot
        # 0 and therefore owns the eval's Sim(3). Stored as a list for the same
        # reason query_anchors is.
        "val_cameras": list(args.val_cameras),
        # The window's other dimension: the clip length its times are clamped
        # to, alongside the budget and the table. Coerced like grad_accum for
        # the weights_only round trip.
        "val_seq_len": int(args.val_seq_len),
        "kubric_max_depth": float(args.kubric_max_depth),
        # The rest of what the loader is built from, refused like the depth cap:
        # size sets every observation's crop and patch grid, so the label grid
        # and the held-out window's resolution; dataset_name is what MVTracker
        # parses its loading options from (depth noise, the depth source);
        # min_shared_queries decides which loaded scenes train and which are
        # skipped. Coerced for the weights_only round trip.
        "size": int(args.size),
        "dataset_name": args.dataset_name,
        "min_shared_queries": int(args.min_shared_queries),
        # Where the time-index table started. Coerced like kubric_max_depth so a
        # value round-tripped through torch.load(weights_only=True) compares
        # equal to a freshly parsed one.
        "time_embedding_init": args.time_embedding_init,
        "time_embedding_init_scale": float(args.time_embedding_init_scale),
        # Which objective the run descends. Coerced for the same round-trip
        # reason as the pair above; confidence_alpha stays None under 'auto',
        # which is a plain type torch.load returns unchanged.
        "confidence_weight": float(args.confidence_weight),
        "sync_weight": float(args.sync_weight),
        "velocity_weight": float(args.velocity_weight),
        # The point term's weight, refused like the three above. Parse time
        # ties a positive weight to the geometry preset; the freeze mode itself
        # is refused by name before this comparison, by check_resume_payload
        # against the payload's top-level field.
        "point_weight": float(args.point_weight),
        # The knee of the position term and of every term built on it, refused
        # like a loss weight: a changed knee is a changed objective. Coerced like
        # the weights above for the weights_only round trip.
        "huber_delta_m": float(args.huber_delta_m),
        # Which head geometry the run trains: per-slot fields penalised into
        # agreement, or one merged field per time index. Refused like
        # grad_accum -- changing it mid-run continues the step counter over a
        # different function class entirely.
        "merge_synchronized_slots": bool(args.merge_synchronized_slots),
        # Which inputs every step trains on, and which parameters exist to
        # train at all. Refused like merge_synchronized_slots: flipping either
        # mid-run continues the step counter over a different function class.
        "depth_input": bool(args.depth_input),
        "camera_input": bool(args.camera_input),
        # The frozen weights the patch trains against and every resume overlays
        # it on, as base_weights_identity hashes them -- not the path, so a moved
        # copy resumes and a different base is refused. A resume never restores
        # them, so this is the only thing tying them to the run, as the init
        # pair is for the time table.
        "base_weights": args.base_weights,
        # How many refinement passes every step trains, and the discount over
        # their losses. Both refused. refine_iters decides whether the refiner
        # trains at all and how many head passes a step backwards -- a
        # different function class, like merge_synchronized_slots.
        # refine_gamma reweights the per-pass losses, so it is a loss weight by
        # the tier's own rule: a changed weight reports one curve over two
        # objectives, and the reported `loss` -- the final pass's Huber
        # whatever the discount -- would not show the switch. Coerced like
        # grad_accum for the weights_only round trip.
        "refine_iters": int(args.refine_iters),
        "refine_gamma": float(args.refine_gamma),
        # Which query anchor every step's loss composes on: the model's own, or
        # one of the two ground-truth readings. Refused like a loss weight --
        # it decides what the position term is computed against. A plain
        # string, which torch.load(weights_only=True) returns unchanged. The
        # eval's own source is stored nowhere: it changes no gradient.
        "query_anchor_source": args.query_anchor_source,
        "confidence_alpha": args.confidence_alpha,
        # Derived state rather than a flag, and so deliberately in NEITHER resume
        # tier: check_resume_settings iterates the two tuples only, so this rides
        # along uncompared. Comparing it would refuse every legitimate resume of
        # an 'auto' run, whose request is None while the stored value is a float.
        "resolved_confidence_alpha": args.resolved_confidence_alpha,
        "num_steps": args.num_steps,
        "warmup_steps": args.warmup_steps,
        "min_lr_scale": args.min_lr_scale,
        # Refused, unlike the three schedule flags above: N is how many draws
        # average into each update, so changing it mid-run continues the step
        # counter over a different optimisation. Coerced like kubric_max_depth
        # for the weights_only round trip.
        "grad_accum": int(args.grad_accum),
        # The update's clip, refused like grad_accum: another threshold rescales
        # every update whose norm exceeds the lower of the two, so a segment
        # that changed it would continue the step counter over a different
        # optimisation, with nothing in the history showing it.
        "grad_clip": float(args.grad_clip),
        # How many ranks each step's draws are shared across. Refused like
        # grad_accum, and for two reasons: each rank trains every world_size-th
        # plan of a world_size-fold draw, so a different count re-shards the
        # stream under a continued step counter, and it changes how many draws
        # average into each update. Stored at every size, 1 included, because
        # the comparison needs both sides.
        "world_size": int(args.world_size),
        "precision": args.precision,
        "encoder_local_checkpointing": bool(args.encoder_local_checkpointing),
    }


def _write_checkpoint(
    model, optimizer, scaler, base_learning_rates, *, step, output_dir, args
) -> Path:
    """The temporal patch plus everything a resume needs, in one atomic file."""

    state = build_trainer_state(
        step=step,
        optimizer=optimizer,
        base_learning_rates=base_learning_rates,
        scaler=scaler,
        settings=_checkpoint_settings(args),
    )
    payload = {
        "freeze_mode": getattr(model, "freeze", None),
        # Beside freeze_mode because the patch readers read the pair together:
        # a trained refiner (its keys in state_dict, since the saver keys off
        # requires_grad) with no pass count, or a count with no refiner, cannot
        # be run as trained, and read_temporal_patch_metadata refuses it. The
        # settings dict carries the same number for the resume tier;
        # _parse_payload reads this copy, and reads the settings only for the
        # two values with no record outside them: merge_synchronized_slots,
        # which adds no parameters, and base_weights, the base the patch
        # loaders refuse any other one against.
        "refine_iters": int(args.refine_iters),
        "state_dict": {
            name: parameter.detach().cpu()
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        },
        **state,
    }
    return save_atomically(payload, Path(output_dir) / "train_state.pt")


# The two tiers mirror _checkpoint_settings, split by consequence. The refused
# keys decide which plans main() builds (budget, stride, min_views,
# max_time_indices, the excluded roots, and scene_sampler -- the sampled
# stream's identity when there is no manifest), what the loader hands those plans
# (kubric_max_depth moves geometry and labels), which observations each step
# supervises and how the loss reduces over them (query_anchors, plus
# adaptive_query_anchors, which decides whether those slots bind on every step
# or only where they fit -- the same strings supervise a different set of
# observations either way), what the held-out curve measures (val_cameras: since
# the window drops every slot it cannot seat, this count IS the eval's anchor
# count under a ceiling, so changing it between segments moves the measurement
# while the step counter continues; and val_seq_len, the clip length that
# window's times are clamped to, so the same budget seats a different number of
# them under a different value), where the time-index table started
# (time_embedding_init and its scale -- a different init is a different set of
# per-index offsets, so the encoder is conditioned differently from step 0 and
# every weight downstream of it descends from that), which objective the run
# descends at all (confidence_weight, sync_weight, velocity_weight, point_weight
# and confidence_alpha -- a segment that changes a loss weight and keeps counting
# steps reports one curve over two objectives, and the reported `loss` stays
# the position-only Huber throughout, so nothing in the history would show
# the switch), which head geometry it trains (merge_synchronized_slots: per-slot
# fields penalised into agreement, or one merged field per time -- a different
# function class, not a different weight on the same one), or the numerics
# under the restored scaler state (precision): a changed value means the
# "resumed" run trains a different stream while its step counter continues.
# refine_iters and refine_gamma are refused on the same two grounds -- the
# count decides whether the refiner trains at all and how many head passes
# every step backwards (a function class, like merge_synchronized_slots), and
# gamma reweights the per-pass losses, so it is a loss weight by the rule
# above: the reported `loss` is the final pass's Huber whatever the discount,
# so nothing in the history would show a changed gamma either.
# query_anchor_source is refused on the loss-weight ground too: it decides
# what every step's position term is computed against -- the model's own query
# anchor or a ground-truth one -- so a segment that switched it would report
# one curve over two objectives while `loss` kept its name.
# huber_delta_m is refused on that ground as well: it is the knee of the
# position term and of the sync, velocity, point and confidence terms built on
# it, and the reported `loss` is itself a Huber value at that knee, so a
# segment that changed it would show a step in the curve that reads as
# training rather than as a flag change.
# world_size is refused on the stream ground: each rank trains every
# world_size-th plan of a world_size-fold draw, so a segment on a different
# count would re-shard the stream -- and average a different number of draws
# into every update -- while the step counter continued.
# num_steps, warmup_steps and min_lr_scale only reshape the remaining schedule,
# and extending a finished run by raising num_steps is legitimate, so those
# warn.
#
# encoder_local_checkpointing warns rather than refuses, and the precision
# analogy is why the line falls there rather than one entry over. Precision
# changes the arithmetic; local checkpointing re-runs identical math in the
# identical dtype and differs only in the reduction order recomputation imposes.
# That perturbation is the size of one this backward already carries -- atomicAdd
# in the scatter and grid-sample backward puts the same commit 6.7e-6 apart,
# about 0.04% relative on final_position_loss -- so refusing over it would hold
# the flag to a standard the run does not meet against itself.
# The cost of the stricter tier is concrete and has been paid: job 19819006 died
# on a genuine torch.OutOfMemoryError, and under a refusal an OOM at step 8000 of
# a four-day run could not be rescued by resuming with checkpointing on. Warning
# buys exactly that rescue, which is the flag's most valuable use.
#
# The init pair is refused rather than warned even though seed_time_index_embedding
# does not re-seed on a resume: precisely because it does not, this comparison is
# the only thing left tying the restored table to the run that trained it.
# base_weights is refused on that ground: a resume never restores the frozen
# weights the patch trained against, so the hash of the config.json and
# model.safetensors --checkpoint_dir holds (or of the files a Hub id resolves
# to, pytorch_model.bin for a repo without safetensors) is the only thing tying
# them to the run.
#
# The loader's other inputs are refused on the stream ground with the depth cap:
# size sets every observation's crop and patch grid, so the label grid and the
# held-out window's resolution; dataset_name carries MVTracker's loading
# options (depth noise, the depth source); min_shared_queries decides which
# loaded scenes train and which are skipped. max_records is stored but in
# neither tier: it decides which manifest rows are planned, and the planned
# steps themselves are what check_resume_manifest compares, so a raised cap on
# a run that has not wrapped is an append like any other, and a cap at or past
# the manifest's end replays the stream the run trained.
# grad_clip is refused on grad_accum's ground: another threshold rescales every
# update whose norm exceeds the lower of the two, a different optimisation under
# a continued step counter that nothing in the history would show.
#
# An absent refused key is NOT automatically fatal any more: see
# _RESUME_SETTINGS_ABSENT_DEFAULTS and _RESUME_SETTINGS_UNVERIFIABLE_WHEN_ABSENT
# below. The tier was written when the only checkpoints lacking the newest key
# were disposable smokes; live runs now resume across eight-plus segments, so a
# key added mid-project must say what its own absence meant, or be listed as
# meaning nothing, or it strands them.
#
# resolved_confidence_alpha is stored but in NEITHER tier. It is derived state,
# not a flag: an 'auto' run's request is None while its checkpoint carries a
# float, so comparing them would refuse every legitimate resume. run_training
# restores it directly instead.
#
# manifest_records is stored but in neither tier either: equality is the wrong
# test for it. MVTracker appends to its manifest while its run goes on, and an
# append changes no step a run trained before reaching the old end -- every
# replayed step is plans[step % len(plans)] -- so check_resume_manifest, given
# the step the run stopped at and this invocation's plans, refuses a change to
# any step the run's manifest planned, and new steps only where a run that
# already wrapped would train them in place of its repeats.
_RESUME_SETTINGS_REFUSED = (
    "observation_budget",
    "stride",
    "min_views",
    "max_time_indices",
    "excluded_data_roots",
    "scene_sampler",
    "query_anchors",
    "adaptive_query_anchors",
    "val_cameras",
    "val_seq_len",
    "kubric_max_depth",
    "size",
    "dataset_name",
    "min_shared_queries",
    "time_embedding_init",
    "time_embedding_init_scale",
    "confidence_weight",
    "sync_weight",
    "velocity_weight",
    "point_weight",
    "huber_delta_m",
    "merge_synchronized_slots",
    "depth_input",
    "camera_input",
    "base_weights",
    "refine_iters",
    "refine_gamma",
    "query_anchor_source",
    "confidence_alpha",
    "precision",
    "grad_accum",
    "grad_clip",
    "world_size",
)
_RESUME_SETTINGS_WARNED = (
    "num_steps",
    "warmup_steps",
    "min_lr_scale",
    # Deliberately NOT in _RESUME_SETTINGS_ABSENT_DEFAULTS below: that map is
    # read only for refused keys, and check_resume_settings compares a warned key
    # only when the checkpoint carries it, so a pre-flag checkpoint resumes
    # silently without needing an entry there.
    "encoder_local_checkpointing",
)

# What the ABSENCE of a refused key means, for the keys whose absence has exactly
# one possible reading. A checkpoint written before --confidence_weight,
# --sync_weight and --velocity_weight existed could not have set them: no other
# value was reachable, so the run it continues was necessarily position-only at
# weight 0, and
# confidence_alpha is unused at that weight. Resolving the gap to that one value
# is not tolerating it -- the comparison below still runs, so a segment that
# turns a term ON against a position-only checkpoint is refused exactly as a
# changed weight is.
#
# Deliberately NOT a blanket tolerance, which would gut the tier. A key stays
# strictly refused when absent unless it is listed here or in
# _RESUME_SETTINGS_UNVERIFIABLE_WHEN_ABSENT below, and the ones that are
# not listed are the ones whose absence is genuinely ambiguous: val_cameras and
# the time-embedding pair each had a reachable non-default value before they were
# recorded, so nothing can say which one an old checkpoint used. A key stored
# only after live runs began, whose absence is just as ambiguous, cannot be
# refused that way without stranding those runs; it goes in
# _RESUME_SETTINGS_UNVERIFIABLE_WHEN_ABSENT below instead. val_seq_len IS
# listed even though the window was unclamped before the flag: an unclamped
# window wider than the clip died in the held-out preflight before step 0, so
# the only checkpoints that exist are from windows the clamp reproduces exactly.
#
# This exists because the tier's original premise -- "only disposable smokes lack
# the newest key" -- stopped being true once multi-day runs began resuming across
# eight-plus segments. It will keep stopping being true every time a
# stream-defining flag is added mid-project, so a new refused key should arrive
# with an entry here whenever its absence resolves to one value.
_RESUME_SETTINGS_ABSENT_DEFAULTS = {
    "confidence_weight": 0.0,
    "sync_weight": 0.0,
    "velocity_weight": 0.0,
    # A checkpoint from before --point_weight could only have been written
    # without the term: no loss reached the reconstruction, and no preset
    # trained it. So absence resolves to 0, pre-flag runs resume silently, and
    # resuming one with the term on is refused like any changed weight -- the
    # parse-time coupling would also have to switch it onto the geometry
    # preset, which the patch loader refuses by mode.
    "point_weight": 0.0,
    "confidence_alpha": None,
    # A checkpoint from before --grad_accum could only have been written at 1:
    # every step was its own window. So absence resolves, pre-flag runs resume
    # silently at 1, and resuming one at N>1 is refused like any changed value.
    "grad_accum": 1,
    # A checkpoint from before --merge_synchronized_slots could only have been
    # written on the per-slot path: no other head geometry was reachable. So
    # absence resolves, pre-flag runs resume silently on the per-slot path, and
    # resuming one with the merge on is refused like any changed value.
    "merge_synchronized_slots": False,
    # A checkpoint from before WORLD_SIZE was read could only have been written
    # by one process: no other launch existed. So absence resolves to 1, every
    # earlier checkpoint resumes silently on one GPU, and resuming one across
    # several ranks is refused like any changed value -- its stream was never
    # sharded.
    "world_size": 1,
    # A checkpoint from before --depth_input / --camera_input could only have
    # been written with the geometry inputs off: the injection parameters did
    # not exist. So absence resolves, pre-flag runs resume silently with the
    # inputs off, and resuming one with a flag on is refused like any changed
    # value.
    "depth_input": False,
    "camera_input": False,
    # A checkpoint from before --refine_iters / --refine_gamma could only have
    # been written by a one-pass run: the refiner did not exist. So
    # refine_iters resolves to 1, pre-flag runs resume silently at one pass,
    # and resuming one at K > 1 is refused like any changed value.
    # refine_gamma resolves to the parser default for a sharper reason than
    # symmetry with the parser: at K=1 gamma is inert -- the single weight is
    # gamma ** 0 / 1 -- so the default IS the value the stored run actually
    # trained under, and it is what a same-flags resume presents.
    "refine_iters": 1,
    "refine_gamma": DEFAULT_REFINE_GAMMA,
    # A checkpoint from before --query_anchor_source could only have been
    # written by a run whose loss composed on the model's own anchor: both
    # ground-truth readings reached the eval alone, and train_step gathered
    # nothing else. So absence resolves to "predicted", pre-flag runs resume
    # silently, and resuming one against a ground-truth anchor is refused like
    # any changed value.
    "query_anchor_source": "predicted",
    # A checkpoint from before --val_seq_len could only have been written by a
    # run whose held-out window already fit the 24-frame clip: run_training
    # loads every held-out scene in its preflight, before step 0 and before the
    # first train_state.pt, and an unclamped window that overran the clip died
    # there. The clamp at 24 reproduces the surviving windows bit for bit, so
    # absence resolves to the default and any other value is refused.
    "val_seq_len": DEFAULT_VAL_SEQ_LEN,
    # A checkpoint from before --scene_pool could only have been written by a
    # manifest replay: no sampler existed. So absence resolves to None, every
    # earlier checkpoint resumes silently in manifest mode, and resuming one
    # under a sampled pool is refused like any changed value.
    "scene_sampler": None,
}

# Refused keys whose ABSENCE is ambiguous yet must not refuse the resume: keys
# first stored after live runs had begun resuming across segments, whose flag
# could already take any value before the checkpoint recorded it. Nothing says
# which value such a checkpoint trained under, and refusing it would strand
# every run written before the key was stored, so it resumes unverified, with a
# warning that names the value this invocation brings. A checkpoint that does
# store the key is compared like any other refused key. These are the six keys
# added after live runs began: before them a checkpoint recorded none of these
# values, and run_summary.json only some of the flags (never min_shared_queries
# or a hash of the base weights).
_RESUME_SETTINGS_UNVERIFIABLE_WHEN_ABSENT = (
    "huber_delta_m",
    "size",
    "dataset_name",
    "min_shared_queries",
    "base_weights",
    "grad_clip",
)


# What a refused key's change does, the same for every one of them.
_RESUME_CONSEQUENCE = (
    "That would replay a different stream -- or the same stream under a "
    "different objective, geometry or numerics -- while the step counter "
    "continues, and report it as one run"
)

# The way out of every refused resume: a new run, in a directory of its own,
# since _check_training_paths refuses a run without --resume in the old one.
_FRESH_RUN = "start a fresh run without --resume, in another --output_dir"


def _flag_tokens(key: str, value) -> list[str]:
    """The argv that sets flag ``--key`` back to a stored ``value``.

    Empty when the value is the flag's absence: a false switch, or None for a
    flag whose default is None. --confidence_alpha stores 'auto' as None, so
    it is spelled out. Every refused key but the four in _resume_remedy's
    special cases is its flag's own dest, and a test parses these tokens back
    to the stored value.
    """

    flag = f"--{key}"
    if key == "confidence_alpha" and value is None:
        return [flag, "auto"]
    if isinstance(value, bool):
        return [flag] if value else []
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [flag, *(str(item) for item in value)]
    return [flag, str(value)]


def _resume_remedy(key: str, trained, current) -> str:
    """What brings a refused resume back to the run's ``trained`` value.

    A flag by its argv; the four keys no flag names by their source: the base
    weights' files, the WORLD_SIZE launch variable, the pool flags and index
    behind the sampled stream's identity, and --exclude_data_root's repeats.
    """

    if key == "base_weights":
        return (
            "pass a --checkpoint_dir holding the config.json and weights the "
            "run trained from"
        )
    if key == "world_size":
        return (
            f"launch it as {trained} process(es), one per GPU, as the run "
            f"trained (WORLD_SIZE={trained}, or unset when 1)"
        )
    if key == "excluded_data_roots":
        if not trained:
            return "drop every --exclude_data_root"
        roots = " ".join(f"--exclude_data_root {root}" for root in trained)
        return f"pass {roots} and no other"
    if key == "scene_sampler":
        if trained is None:
            return (
                "the run replayed a manifest: pass its --manifest in place of "
                "--scene_pool"
            )
        if current is None:
            return (
                f"the run sampled the pool at {trained['pool']}: pass --scene_pool "
                f"{trained['pool']} in place of --manifest"
            )
        restore = []
        for field in sorted(set(trained) | set(current)):
            if trained.get(field) == current.get(field):
                continue
            source = SAMPLER_IDENTITY_SOURCES[field]
            value = trained.get(field)
            if value is None:
                restore.append(f"drop {source}")
            elif field.endswith("index_hash"):
                restore.append(
                    f"{source} (content hash {str(value)[:12]}...; an index "
                    "rebuilt since, after a re-pack or --build_pool_index, is a "
                    "new stream no resume continues)"
                )
            else:
                restore.append(f"{source} {value}")
        return "restore " + "; ".join(restore)
    tokens = _flag_tokens(key, trained)
    return f"pass {' '.join(tokens)}" if tokens else f"drop --{key}"


def check_resume_payload(payload: dict, args, *, plans) -> list[str]:
    """Every check a --resume must pass that needs no model, in order.

    The freeze mode (the patch holds that preset's trainable tensors), the
    stored settings (check_resume_settings), the accumulation-window boundary,
    then the manifest's planned steps (check_resume_manifest, after the
    settings, whose planning flags decide what the rows plan). Raises on
    a refusal and otherwise returns the warning lines. main() calls it before
    the model load, on read_trainer_settings' tensor-free read, so a refused
    resume ends at the command line; run_training calls it again before it
    restores anything, for every caller that is not main().
    """

    # The preset first: the patch holds that preset's trainable tensors, so
    # under another the strict load would refuse it -- after the model load.
    trained_mode = payload.get("freeze_mode")
    if trained_mode != args.freeze_mode:
        raise RuntimeError(
            f"--resume checkpoint was trained under --freeze_mode {trained_mode} "
            f"but this invocation has --freeze_mode {args.freeze_mode}: its patch "
            "holds that preset's trainable tensors, so it cannot continue under "
            f"another; pass --freeze_mode {trained_mode}, or {_FRESH_RUN}"
        )
    settings = payload.get("settings") or {}
    lines = check_resume_settings(settings, args)
    # After the settings check, so a changed --grad_accum gets that check's
    # own refusal first. Inert at 1, where every step is a boundary -- which
    # is what lets pre-flag and in-flight checkpoints resume untouched.
    step = int(payload["step"])
    if args.grad_accum > 1 and step % args.grad_accum != 0:
        # The one writer that produces a non-boundary step is the natural end
        # of a run whose num_steps is not divisible by grad_accum: the tail
        # write records num_steps itself, and the ceil below applies only on
        # an interrupt. That partial window DID step, so nothing is lost --
        # but a segment resumed here would seat a second short window at the
        # seam and silently average fewer draws than the flags claim, which
        # is exactly the distortion the window arithmetic exists to prevent.
        raise RuntimeError(
            f"--resume checkpoint stops at micro-step {step}, which is not a "
            f"window boundary at --grad_accum {args.grad_accum} (windows close "
            "at multiples of it). This is the natural end of a run whose "
            "num_steps is not divisible by grad_accum: its final short window "
            "already stepped, but a resumed segment would seat another short "
            "window at the seam and silently average fewer draws than the flags "
            "claim. Extend runs whose num_steps is divisible by --grad_accum "
            "instead"
        )
    return lines + check_resume_manifest(settings, args, step=step, plans=plans)


def check_resume_settings(stored: dict, args) -> list[str]:
    """Compare a checkpoint's stored settings against this invocation's flags.

    Raises on a refused key and otherwise returns the warning lines, for
    run_training to print on rank 0 just before the first step, once nothing
    before it can refuse.

    A refused-tier key **absent** from ``stored`` is refused unless
    ``_RESUME_SETTINGS_ABSENT_DEFAULTS`` says what its absence meant: an
    unverifiable stream is not a continuable one, and tolerating an ambiguous
    gap would let a checkpoint from before the key existed resume under a
    different anchor spec -- or budget, or stride -- with nothing raising
    anywhere.  Where absence *does* resolve to exactly one value, that value is
    compared like any stored one, so nothing is tolerated; see the mapping's own
    comment for why the two cases are not the same.  The one exception is a key
    in ``_RESUME_SETTINGS_UNVERIFIABLE_WHEN_ABSENT``: absent, it is not compared,
    and one returned line names every such key with this invocation's value,
    because refusing them would strand every run from before they were stored.
    Warned-tier keys stay tolerant when absent: they only reshape the remaining
    schedule.
    """

    current = _checkpoint_settings(args)
    unverified = []
    for key in _RESUME_SETTINGS_REFUSED:
        if key not in stored:
            if key in _RESUME_SETTINGS_UNVERIFIABLE_WHEN_ABSENT:
                unverified.append(key)
                continue
            if key not in _RESUME_SETTINGS_ABSENT_DEFAULTS:
                raise RuntimeError(
                    f"--resume checkpoint carries no stored {key!r}, and its "
                    "absence does not resolve to a single value, so this "
                    "invocation cannot verify the resumed run would continue "
                    f"the same stream; {_FRESH_RUN}"
                )
            implied = _RESUME_SETTINGS_ABSENT_DEFAULTS[key]
            if current[key] != implied:
                raise RuntimeError(
                    f"--resume checkpoint predates {key!r}, so the run it "
                    f"continues was necessarily {key}={implied!r} -- no other "
                    "value existed when it was written -- but this invocation "
                    f"has {key}={current[key]!r}. {_RESUME_CONSEQUENCE}; "
                    f"{_resume_remedy(key, implied, current[key])}, or {_FRESH_RUN}"
                )
            continue
        if stored[key] != current[key]:
            raise RuntimeError(
                f"--resume checkpoint carries {key}={stored[key]!r} but this "
                f"invocation has {key}={current[key]!r}. {_RESUME_CONSEQUENCE}; "
                f"{_resume_remedy(key, stored[key], current[key])}, or {_FRESH_RUN}"
            )
    lines = []
    if unverified:
        values = ", ".join(f"{key}={current[key]!r}" for key in unverified)
        lines.append(
            "WARNING --resume checkpoint predates storing these settings, so "
            "they cannot be checked against what the run trained under; this "
            f"invocation's values are stored from this segment on: {values}"
        )
    for key in _RESUME_SETTINGS_WARNED:
        if key in stored and stored[key] != current[key]:
            lines.append(
                f"WARNING --resume checkpoint carries {key}={stored[key]!r} "
                f"but this invocation has {key}={current[key]!r}; "
                "unlike the base rates, this flag DOES take effect for the "
                "remaining steps"
            )
    return lines


def check_resume_manifest(stored: dict, args, *, step: int, plans) -> list[str]:
    """Compare the steps a checkpoint's manifest planned against this invocation's.

    Raises when the resumed run would train a step differently from the run it
    continues, and otherwise returns the warning lines, for run_training to
    print with check_resume_settings' own. ``step`` is where the checkpoint
    stopped and ``plans`` are the steps this invocation replays, as
    ``plans[step % len(plans)]``. The planner plans each row on its own, in
    file order, so a manifest that only grew -- MVTracker appends while its own
    run goes on -- plans every earlier step exactly as before:

    - the same planned steps resume: silently when the stored identity is
      unchanged, whatever the path, the lines' formatting, or an edit to a
      row the planner skips or to a row field no plan carries; with a warning
      when rows the planner skips were added or removed (an edit to any field
      of a planned step changes a step, read by the step or not);
    - when this invocation's first steps are the run's, the steps after them
      resume with a warning while the run has not wrapped (``step`` at most
      the old planned count), and always when there are none; then every step
      trained so far and every later one is what one uninterrupted replay of
      the current manifest trains, so the run can extend into appended rows;
    - anything else -- a changed planned step from an edited, reordered,
      inserted or removed row, another file or a changed planner, or new steps
      under a run that already wrapped, which would replace its repeats -- is
      refused.

    A checkpoint written before the steps were stored resumes with a warning
    in manifest mode, as the unverifiable keys do; in pool mode there is
    nothing to compare, and switching between the two modes is refused here
    as well as by scene_sampler.
    """

    current = args.manifest_records
    if "manifest_records" not in stored:
        if current is None:
            return []
        return [
            "WARNING --resume checkpoint predates storing the steps its manifest "
            "planned, so they cannot be checked against the ones the run trained "
            "on; this invocation's are stored from this segment on: "
            f"manifest_records={current!r}"
        ]
    previous = stored["manifest_records"]
    if previous == current:
        return []
    if previous is None or current is None:
        raise RuntimeError(
            f"--resume checkpoint carries manifest_records={previous!r} but this "
            f"invocation has manifest_records={current!r}: one replays a manifest "
            "and the other samples a pool, so the stream would change while the "
            f"step counter continues; {_FRESH_RUN}"
        )
    trained = previous["planned"]
    # The rows the run planned from, kept by --max_records or by a copy of the
    # manifest's first rows (a job may pass no --max_records): either plans the
    # run's own steps, unless a row the planner skips was added or removed
    # among them since, which moves the count. The remedy wherever the rows
    # read decide a refusal.
    rows = previous["records"]
    run_rows = (
        f"replay only the {rows} rows the run planned from, with --max_records "
        f"{rows} or a copy of the manifest's first {rows} rows (counted again if "
        "a row the planner skips was added or removed among them since)"
    )
    cap = None if args.max_records is None else int(args.max_records)
    if plan_identity(plans[:trained]) != {
        "planned": trained,
        "sha256": previous["sha256"],
    }:
        # A cap cuts a plan short only at its end, so it explains the mismatch
        # only when it keeps fewer rows than the run planned from and leaves
        # fewer steps than the run's manifest planned; any other mismatch is
        # the rows' own.
        if (
            cap is not None
            and current["records"] == cap < rows
            and len(plans) < trained
        ):
            remedy = (
                f"--max_records {cap} leaves {len(plans)} planned steps, fewer "
                f"than the {trained} the run's manifest planned: {run_rows}"
            )
        else:
            remedy = (
                "An edited, inserted, reordered or removed row, or another file: "
                "point --manifest at the manifest the run was replaying. The same "
                "file planned differently (a planner change in this code): resume "
                "on the commit the run was planned with"
            )
        raise RuntimeError(
            f"--resume checkpoint replayed manifest_records={previous!r} but this "
            f"invocation's --manifest has manifest_records={current!r}, whose "
            f"{len(plans)} planned steps do not start with the {trained} the "
            "run's manifest planned, so the stream the run was replaying would "
            f"change while the step counter continues. {remedy}. Or {_FRESH_RUN}"
        )
    if step > trained and len(plans) > trained:
        raise RuntimeError(
            f"--resume checkpoint stops at step {step}, past the {trained} steps "
            "its manifest planned, so the run wrapped and trained its first "
            f"steps again; the {len(plans) - trained} steps planned since would "
            "replace those repeats (plans[step % len(plans)]) and change steps it "
            f"already trained. To continue it, {run_rows}; or {_FRESH_RUN}"
        )
    stored_cap = stored.get("max_records", cap)
    cap_note = "" if stored_cap == cap else f"; --max_records {stored_cap} -> {cap}"
    return [
        "WARNING the manifest rows this run reads have changed since the "
        f"checkpoint was written ({previous['records']} -> {current['records']} "
        f"rows, {trained} -> {len(plans)} planned steps{cap_note}), but its first "
        f"{trained} planned steps are the run's, so every step it trained plans "
        "the same and it continues as one uninterrupted replay of the current "
        "manifest"
    ]


def seed_time_index_embedding(model, args) -> bool:
    """Give the time indices distinct offsets before the optimizer sees them.

    The constructor zero-fills the table (vision_transformer.py, where the
    released checkpoint carries no key to overwrite it), and the lookup enters
    the forward pass as ``time_tokens + time_index_embedding(time_indices)``.  An
    unseeded run therefore adds zero for every index: --time_indices is inert and
    the index-reversal readout measures only backward nondeterminism.  Nothing
    downstream notices, because the gradient guard in train_step fires on a
    disconnected graph rather than an uninformative table -- a zero row still
    receives the time-token path's gradient.

    Module level rather than inline in main(), which cannot run without a GPU:
    this is the seam the CPU suite drives, and its absence is why an unseeded
    trainer shipped.  It touches only ``consumed_legacy_missing_keys`` and
    ``backbone.pretrained``, so a test needs no checkpoint and no CUDA.

    Skipped under --resume, which restores a trained table from train_state.pt
    inside run_training.  Re-seeding would discard that training, and the
    invariant there -- a refused resume must leave the model, optimizer and RNG
    streams exactly as built -- forbids mutating the model before
    check_resume_settings has run at all.  The resumed invocation is still
    checked, not trusted: time_embedding_init is in _RESUME_SETTINGS_REFUSED, so
    it must declare the same init the stream was seeded under.

    Returns whether the table was re-seeded, so the caller can report it without
    restating the conditions above.
    """

    if args.time_embedding_init == "zeros" or args.resume:
        return False
    if Arc.TIME_EMBEDDING_KEY not in model.consumed_legacy_missing_keys:
        raise RuntimeError(
            "Refusing to reinitialize a time-index embedding that was loaded "
            "from the checkpoint rather than zero-filled; pass "
            "--time_embedding_init zeros to keep the loaded table"
        )
    # A fresh generator, never the global RNG: reinitialize_time_index_embedding
    # is documented to consume nothing from the global stream, and the trainer's
    # per-step determinism -- plus capture_rng_state/restore_rng_state across a
    # resume -- depends on that holding.
    model.backbone.pretrained.reinitialize_time_index_embedding(
        args.time_embedding_init,
        scale=args.time_embedding_init_scale,
        generator=torch.Generator().manual_seed(args.seed),
    )
    return True


def _gate_verdicts(summary: dict) -> dict:
    """Reported, never an exit code — and tri-state, never a silent pass.

    An interrupted run has no verdict on anything, and ``all([])`` is ``True``:
    without the tri-state a run stopped at step 3 of 100,000 reports
    ``gates_passed: true`` and any automation downstream believes it.
    """

    gates = {
        "completed_all_steps": (
            None
            if summary["interrupted_by"]
            else summary["completed_steps"] >= summary["target_steps"]
        ),
    }
    evaluated = [value for value in gates.values() if value is not None]
    return {
        "gates": gates,
        "gates_evaluated": len(evaluated),
        "gates_passed": None if len(evaluated) != len(gates) else all(evaluated),
    }


def _build_pool_index_action(args, parser) -> None:
    """``--build_pool_index``: scan each pool given, then write their indexes, report.

    Every document is built -- and under --check_clips every extra-pool clip
    checked -- before any is written, so a refusal leaves both indexes as they
    were.  The extra pool's build reads --view_count_weights (the default when
    not given) for its one refusal, a clip that seats none of the counts; it
    is parsed for format only and never stored on ``args``, so no --min_views
    gates the build.
    """

    # (pool, document, scenes the loader leaves out for having no views)
    built: list[tuple[str, dict, list[str]]] = []
    if args.scene_pool is not None:
        try:
            document, zero_view = build_pool_index(args.scene_pool)
        except ScenePoolError as exc:
            parser.error(str(exc))
        built.append((args.scene_pool, document, zero_view))
    if args.extra_pool is not None:
        try:
            weights = parse_view_count_weights(
                DEFAULT_VIEW_COUNT_WEIGHTS
                if args.view_count_weights is None
                else args.view_count_weights
            )
            document = build_clip_pool_index(args.extra_pool, weights=weights)
        except ValueError as exc:
            parser.error(str(exc))
        if args.check_clips:
            clips = list_pool(args.extra_pool, kind=CLIP_POOL_KIND)
            problems = [
                problem
                for name, clip in clips.items()
                for problem in check_clip(clip, name=name, min_frames=LOADER_CLIP_FRAMES)
            ]
            if problems:
                shown = "\n  ".join(problems[:20])
                more = f"\n  ... {len(problems) - 20} more" if len(problems) > 20 else ""
                parser.error(
                    f"--check_clips: {len(problems)} problem(s) among the "
                    f"{len(clips)} clips under {args.extra_pool}; no index was "
                    f"written:\n  {shown}{more}"
                )
            print(f"check_clips={len(clips)} clips pass")
        built.append((args.extra_pool, document, []))
    for pool, document, zero_view in built:
        try:
            path = write_pool_index(pool, document)
        except OSError as exc:
            parser.error(f"cannot write the pool index into {pool}: {exc}")
        for name in zero_view:
            print(
                f"WARNING scene {name!r} has no views and is left out of the index, "
                "as MVTracker's loader leaves it out of the pool",
                file=sys.stderr,
            )
        print(
            f"pool_index={path} scenes={document['scene_count']} "
            f"content_hash={document['content_hash']}"
        )


def _check_paired_run_config(manifest_path: Path, kubric_max_depth: float) -> list[str]:
    """Check this replay against the paired MVTracker run's own resolved config.

    Hydra writes the run's config, overrides included, to .hydra/config.yaml
    in its experiment_path, the manifest's own directory -- the record of what
    that manifest was drawn under. A depth cap other than --kubric_max_depth
    trains every replayed step on other labels and geometry (depth beyond the
    cap is marked invalid), so it raises ValueError. The training-only
    augmentations the replay never applies -- camera noise, a depth source
    drawn per sample -- give a warning line each when the run had them on, as
    does a config that is absent or unreadable. Returns the warning lines.
    """

    path = manifest_path.resolve().parent / ".hydra" / "config.yaml"
    if not path.is_file():
        return [
            f"WARNING {path} is not beside the manifest, so --kubric_max_depth "
            f"{kubric_max_depth} cannot be checked against the paired run's own "
            "config"
        ]
    try:
        import yaml

        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        cap = float(config["datasets"]["train"]["kubric_max_depth"])
    except Exception as error:
        return [
            f"WARNING {path} gives no datasets.train.kubric_max_depth ({error!r}), "
            f"so --kubric_max_depth {kubric_max_depth} cannot be checked against it"
        ]
    if cap != float(kubric_max_depth):
        raise ValueError(
            f"--kubric_max_depth {kubric_max_depth}, but the paired run's "
            f"resolved config {path} trained at datasets.train.kubric_max_depth "
            f"{cap:g}: every replayed step would see other labels and geometry. "
            f"Pass --kubric_max_depth {cap:g}"
        )
    augmentations = config.get("augmentations") or {}
    replay = {
        "camera_params_noise": "applies no camera noise",
        "variable_depth_type": "trains every row on ground-truth depth",
    }
    return [
        f"WARNING the paired run trained with augmentations.{key} on ({path}), "
        f"which the replay cannot reproduce: it {what}"
        for key, what in replay.items()
        if augmentations.get(key)
    ]


def _read_manifest_records(path: Path, *, max_records, flag: str) -> list[dict]:
    """A manifest's records as the planner reads them, or a ValueError naming why not.

    The one reader both routes into the planner use. read_manifest is vendored
    and cannot change, so what it lets through as a traceback is caught here:
    a missing or unreadable file, a malformed line (its error names the
    line), text that is not UTF-8, and a line that is valid JSON but not a
    record object. Then the --max_records truncation, and a manifest that
    holds no records. A record's fields are plan_record's to check, as it
    reads them.
    """

    if not path.is_file():
        raise ValueError(f"{flag} {path}: manifest not found")
    try:
        records = read_manifest(path)
    except UnicodeDecodeError as error:
        raise ValueError(f"{flag} {path} is not UTF-8 text: {error}") from error
    except ValueError as error:
        raise ValueError(f"{flag} {error}") from error
    except OSError as error:
        raise ValueError(f"{flag} {path} cannot be read: {error}") from error
    # Every line before the truncation, as read_manifest parses every line: a
    # line past --max_records that is not a record object is the same damage
    # as one that is not JSON.
    objects = [
        position
        for position, record in enumerate(records, start=1)
        if not isinstance(record, dict)
    ]
    if objects:
        raise ValueError(
            f"{flag} {path}: record(s) {objects[:8]} (counting non-blank lines "
            "from 1) are not JSON objects"
        )
    if max_records is not None:
        records = records[:max_records]
    if not records:
        raise ValueError(f"{flag} {path} holds no records")
    return records


def _sampler_from_manifest_action(args, parser, plan_kwargs) -> bool:
    """``--sampler_from_manifest``: the like-for-like check; True on PASS."""

    manifest_path = Path(args.sampler_from_manifest)
    try:
        records = _read_manifest_records(
            manifest_path, max_records=args.max_records, flag="--sampler_from_manifest"
        )
    except ValueError as exc:
        parser.error(str(exc))
    try:
        result = compare_sampler_against_manifest(records, **plan_kwargs)
    except ManifestPlanError as exc:
        parser.error(str(exc))
    limit = 20
    for step, seq_name, differences in result["mismatched"][:limit]:
        shown = " ".join(
            f"{name}: manifest={reference!r} sampler={sampled!r}"
            for name, (reference, sampled) in differences.items()
        )
        print(f"MISMATCH step={step} scene={seq_name} {shown}")
    if len(result["mismatched"]) > limit:
        print(f"... {len(result['mismatched']) - limit} more mismatches")
    print(
        f"compared={result['compared']} mismatched={len(result['mismatched'])} "
        f"inexpressible={result['inexpressible']}"
    )
    sys.stdout.flush()
    if result["mismatched"]:
        print(
            f"FAIL the sampler's record builder does not reproduce "
            f"{len(result['mismatched'])} of {result['compared']} planned rows of "
            f"{manifest_path}",
            file=sys.stderr,
        )
        return False
    if result["compared"] == 0:
        print(f"FAIL no row of {manifest_path} planned, so nothing was compared", file=sys.stderr)
        return False
    print(
        f"PASS the sampler's record builder reproduces all {result['compared']} "
        f"planned rows of {manifest_path} field for field"
    )
    return True


def _check_training_paths(args) -> None:
    """The paths a training run reads and a plan does not, checked before
    anything opens them, and an --output_dir that already holds another run.

    Not in _validate_args: a --plan_only pass loads no model, so it gains
    nothing from them and must not depend on them.

    A run without --resume starts at step 0. In a directory that holds
    another run it would replace that run's train_state.pt -- its only resume
    point -- at its first save, and append a second curve from step 0 to its
    history.jsonl. A continuation that forgot its --resume does exactly that,
    silently, so it is refused here instead. Only the launch is refused:
    open_step_history still keeps and appends to what a direct caller hands it.
    """

    if args.resume is not None and not Path(args.resume).is_file():
        raise ValueError(f"--resume {args.resume} is not a file")
    if _reads_held_out_list(args) and not Path(args.val_data_root).is_dir():
        raise ValueError(f"--val_data_root {args.val_data_root} is not a directory")
    if args.resume is None:
        output_dir = Path(args.output_dir)
        state = output_dir / "train_state.pt"
        history = output_dir / "history.jsonl"
        if state.is_file():
            raise ValueError(
                f"--output_dir {output_dir} already holds train_state.pt, another "
                "run's resume point, which this run would overwrite at its first "
                f"save: pass --resume {state} to continue that run, or another "
                "--output_dir"
            )
        if history.is_file() and history.stat().st_size > 0:
            raise ValueError(
                f"--output_dir {output_dir} already holds a history.jsonl from a "
                "run that left no checkpoint, which this run would append a "
                "second curve to, beside that run's eval/ folders: pass another "
                "--output_dir, or move this one aside"
            )


def _checked_resume_step(args, plans) -> int:
    """check_resume_payload on the mapped read of --resume, returning only its step.

    The payload -- the optimizer state mapped, not loaded -- is released when
    this returns. A run that resumes in place replaces that very file at its
    first save, and a mapping held for the segment would keep the old file's
    blocks allocated on disk (several GB) until the process exits.
    """

    payload = read_trainer_settings(args.resume)
    check_resume_payload(payload, args, plans=plans)
    return int(payload["step"])


def _loader_refusal(flag: str, root, error: Exception) -> SceneProviderError:
    """What MVTracker's loader raised building the pool at ``root``, named by
    the flag that pointed there.

    The loader reads every directory and .zip archive of the root as a scene
    (names starting with . or _ aside) and dies on the first it cannot use,
    naming neither the root nor the scene: a bare int() error for an entry that
    is not a scene number -- a split root's kubric-multiview/, a stray
    directory -- and a zip or int() error from inside a scene. The root's own
    listing by the loader's rule (list_pool) names every entry it refuses, so
    where it refuses the root its reason is the message; otherwise the first
    scene whose views cannot be counted, as the loader counts them
    (scene_view_count), is named. Only the refusal path pays for that scan.
    """

    try:
        scenes = list_pool(root, kind=KUBRIC_POOL)
    except ScenePoolError as listing:
        return SceneProviderError(f"{flag} {root}: {listing}")
    for name, path in scenes.items():
        try:
            scene_view_count(path)
        except Exception as scene_error:
            return SceneProviderError(
                f"{flag} {root}: MVTracker's loader refused it: scene {name!r} at "
                f"{path} cannot be read ({type(scene_error).__name__}: {scene_error})"
            )
    return SceneProviderError(
        f"{flag} {root}: MVTracker's loader refused it: {type(error).__name__}: {error}"
    )


def _reads_held_out_list(args) -> bool:
    """Whether this run reads --val_scenes_file and the pool at --val_data_root.

    Not when a benchmark clip set replaces the list, and not at --eval_every 0,
    where no eval runs: a held-out set nothing scores must cost no list read,
    pool scan or preflight, and refuse no run over a name the pool lacks. The
    held-out window's flag checks in _validate_args still apply there: they
    read no file. 4I4 passes the val flags on every launch, so this, not the
    operator, decides.
    """

    return bool(args.val_scenes_file) and args.eval_benchmark_clips is None and (
        args.eval_every > 0
    )


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        _validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    if args.build_pool_index:
        _build_pool_index_action(args, parser)
        return

    # One kwargs dict for every route into the planner -- the manifest replay,
    # the sampled pool and the sampler diagnostic -- so the three cannot drift.
    plan_kwargs = dict(
        available_cameras=None,
        budget=args.observation_budget,
        stride=args.stride,
        max_time_indices=args.max_time_indices,
        min_views=args.min_views,
        excluded_data_roots=args.exclude_data_root,
    )

    if args.sampler_from_manifest is not None:
        if not _sampler_from_manifest_action(args, parser, plan_kwargs):
            raise SystemExit(1)
        return

    # One process per GPU: bind this task to its GPU and join the group first --
    # before any device work, so the model lands on this rank's GPU, and before
    # the plan, so every later decision about who prints and who writes reads the
    # group's rank. --plan_only stays one process and needs WORLD_SIZE alone, so
    # it plans the WORLD_SIZE-fold draw the run will train.
    if args.world_size > 1 and not args.plan_only:
        try:
            join_process_group(
                read_launch_environment(os.environ, world_size=args.world_size),
                timeout_minutes=args.collective_timeout_minutes,
            )
        except ValueError as exc:
            parser.error(str(exc))
    owner = is_main_process()

    if args.manifest is not None:
        manifest_path = Path(args.manifest)
        try:
            records = _read_manifest_records(
                manifest_path, max_records=args.max_records, flag="--manifest"
            )
            # Before the plan, so the plan pass -- the submit-time gate --
            # refuses a replay at another depth cap than its paired run's.
            paired = _check_paired_run_config(manifest_path, args.kubric_max_depth)
        except ValueError as exc:
            parser.error(str(exc))
        if owner:
            for line in paired:
                print(line, file=sys.stderr)

        # As JSON text: a list or object version is not hashable, and a
        # warning must not end the run.
        versions = {
            json.dumps(record.get("manifest_version"), sort_keys=True)
            for record in records
        }
        if versions != {json.dumps(MANIFEST_VERSION)}:
            print(
                f"WARNING manifest_version {sorted(versions)} against the "
                f"vendored schema's {MANIFEST_VERSION}; a key may have changed "
                "meaning. Re-vendor arc/training/sample_manifest.py from mvtracker "
                "rather than reading the difference by hand.",
                file=sys.stderr,
            )

        try:
            tally = plan_manifest(records, **plan_kwargs)
        except ManifestPlanError as exc:
            parser.error(str(exc))
        source_label = str(manifest_path)
    else:
        # The index, never the archives: --plan_only keeps its "no scene data"
        # promise, and a stale or missing index is refused by name here.
        try:
            index = read_pool_index(args.scene_pool)
            extra = (
                None
                if args.extra_pool is None
                else ExtraPool(
                    index=read_clip_pool_index(args.extra_pool),
                    data_root=str(args.extra_pool),
                    weight=args.extra_pool_weight,
                )
            )
        except ScenePoolError as exc:
            parser.error(str(exc))
        args.scene_sampler = sampler_identity(
            pool=args.scene_pool,
            index=index,
            sampler_seed=args.sampler_seed,
            view_count_weights=args.view_count_weights,
            transform_probability=args.transform_probability,
            extra=extra,
        )
        try:
            tally = plan_pool(
                index,
                data_root=str(args.scene_pool),
                # One draw for the whole world, identical on every rank, which
                # trains every world_size-th plan of it (shard_plans below). At
                # one rank this is num_steps itself.
                num_steps=args.num_steps * args.world_size,
                seed=args.sampler_seed,
                weights=parse_view_count_weights(args.view_count_weights),
                transform_probability=args.transform_probability,
                extra=extra,
                **plan_kwargs,
            )
        except ScenePoolError as exc:
            parser.error(str(exc))
        source_label = (
            f"pool {args.scene_pool} (seed {args.sampler_seed}, "
            f"{tally.epochs_drawn} epoch(s) over {tally.admissible_scenes} of "
            f"{tally.scene_count} scenes)"
        )
        if extra is not None:
            drawn = tally.pools[EXTRA_POOL]
            source_label += (
                f" + extra pool {args.extra_pool} at weight {args.extra_pool_weight} "
                f"({drawn.planned_steps} of {len(tally.planned)} steps, "
                f"{drawn.epochs_drawn} epoch(s) over {drawn.admissible_scenes} of "
                f"{drawn.scene_count} clips)"
            )

    summary = _plan_summary(tally, args)
    # Every rank planned the same draw; rank 0 reports it and writes plan.json,
    # whose plain write_text several writers would interleave.
    if owner:
        _print_plan(tally, summary, labels=_pool_labels(args))

    if args.json_out and owner:
        try:
            Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
        except OSError as exc:
            parser.error(f"--json_out {args.json_out} cannot be written: {exc}")
        print(f"summary={args.json_out}")

    # stderr is unbuffered and stdout is not, so without this the verdict lands
    # above the report it is a verdict on whenever the two are merged.
    sys.stdout.flush()

    if tally.threshold_skip_fraction > args.max_unreplayable_fraction:
        print(
            f"FAIL {tally.threshold_skip_count}/{tally.considered} considered "
            f"records are unreplayable "
            f"({tally.threshold_skip_fraction:.4%} > "
            f"{args.max_unreplayable_fraction:.4%}). Deliberate exclusions "
            f"({tally.skip_counts.get(SKIP_EXCLUDED_DATA_ROOT, 0)}) are not "
            "counted here.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    if not tally.planned:
        print("FAIL no record produced a replayable step", file=sys.stderr)
        raise SystemExit(1)

    # Here rather than in _validate_args, and before the --plan_only return: T is
    # decided per record, not by a flag, so this is the earliest point the answer
    # exists -- and it is still GPU-free, like every other plan defect. The term
    # tolerates a single-time step by sitting it out, which is right per step and
    # wrong for a whole stream: a weight nothing can ever exercise is a config
    # error, not a quiet no-op that costs a node-day to notice.
    unpaired = summary["planned_steps_without_a_velocity_pair"]
    if args.velocity_weight > 0 and unpaired == len(tally.planned):
        parser.error(
            f"--velocity_weight {args.velocity_weight} was given, but none of "
            f"the {len(tally.planned)} planned steps carries two distinct time "
            "indices, so the velocity term can never be built. The term "
            "differences adjacent times within one camera; T per step is "
            "min(--observation_budget // views, --max_time_indices, the clip's "
            "own length at --stride). Raise the budget or the window, or drop "
            "the flag."
        )

    # Before the --plan_only return, deliberately: an anchor spec the planned
    # stream cannot seat should fail at submit time, GPU-free, like every other
    # plan defect.
    try:
        check_anchor_slots_seat(
            tally.planned,
            parse_query_anchor_slots(args.query_anchors, flag="--query_anchors"),
            adaptive=args.adaptive_query_anchors,
        )
    except ValueError as exc:
        parser.error(str(exc))

    if args.plan_only:
        print(f"PASS planned {len(tally.planned)} steps from {source_label}")
        return

    # What a manifest run replays, as its checkpoints store it: the steps the
    # rows plan, by content rather than the path -- as scene_sampler stores a
    # pool's index hash -- and how many rows they came from.
    # check_resume_manifest compares them. After the plan-only return: a plan
    # pass stores nothing, and the hash reads every planned step.
    if args.manifest is not None:
        args.manifest_records = {
            "records": len(records),
            **plan_identity(tally.planned),
        }

    if not args.checkpoint_dir or not args.output_dir:
        parser.error("--checkpoint_dir and --output_dir are required to train")
    try:
        _check_training_paths(args)
    except ValueError as exc:
        parser.error(str(exc))

    # A benchmark is opened before the seeding and the model load: a clip
    # set's missing directory or malformed or misshapen clip is refused at
    # no model load's cost, and opening it draws no randomness.
    try:
        benchmark_provider = _open_benchmark(args)
    except ValueError as exc:
        parser.error(str(exc))

    # What a resume compares --checkpoint_dir by: the hash of the bytes the load
    # below reads (base_weights_identity), set on args like scene_sampler so
    # _checkpoint_settings stores it. A few seconds for the released 6 GB file,
    # which the load then reads back from the page cache.
    try:
        args.base_weights = base_weights_identity(args.checkpoint_dir)
    except OSError as exc:
        # Missing weights, an unresolvable Hub id, or a file this user
        # cannot read.
        parser.error(str(exc))
    if owner:
        print(f"base_weights={args.base_weights} ({args.checkpoint_dir})")

    # A refused --resume ends here, at the command line, rather than after the
    # model load: the checks run_training repeats before it restores anything,
    # on a read that maps the optimizer state instead of loading it. After the
    # hash, which the stored settings are compared against; their warnings are
    # run_training's to print, just before the first step.
    start_step = 0
    if args.resume is not None:
        try:
            start_step = _checked_resume_step(args, tally.planned)
        except (RuntimeError, ValueError) as exc:
            # ValueError: a file that cannot be read as a checkpoint
            # (read_trainer_settings names it); RuntimeError: a refused
            # setting, or a payload that is no trainer checkpoint.
            parser.error(str(exc))
    # The run's history.jsonl as open_step_history will read it before the
    # first step: a line edited or corrupted before its last is refused here,
    # before the load, on every rank alike (only rank 0 opens it later).
    try:
        kept_history_lines(
            Path(args.output_dir) / "history.jsonl", start_step=start_step
        )
    except ValueError as exc:
        parser.error(str(exc))

    from arc.training.scene_provider import MVTrackerSceneProvider, SceneProviderError

    # The providers and the held-out set, before the seeding and the model load:
    # building them draws no randomness and reads no weights, so what they can
    # refuse -- a --dataset_name MVTracker cannot parse, a malformed
    # --val_scenes_file or a scene it names that the pool at --val_data_root
    # lacks, an --eval_visual_scenes name outside the held-out set -- ends at
    # the command line in seconds instead of after the load.
    provider = MVTrackerSceneProvider(
        dataset_name=args.dataset_name,
        size=args.size,
        min_shared_queries=args.min_shared_queries,
        max_depth=args.kubric_max_depth,
        query_anchor_slots=parse_query_anchor_slots(
            args.query_anchors, flag="--query_anchors"
        ),
        adaptive_query_anchors=args.adaptive_query_anchors,
        input_depth=args.depth_input,
        input_camera_vectors=args.camera_input,
    )
    # Each plan goes to the provider of the pool it was drawn from. The clips
    # are built with the Kubric provider's settings, flag for flag -- the
    # working size, the track-pool guard, the depth cap (Kubric's applied by its
    # loader, the clips' by the provider), the anchor spec and the geometry
    # inputs. The --val_scenes_file held-out set below keeps the Kubric
    # provider; a benchmark clip set has its own, opened by _open_benchmark
    # above.
    training_provider = provider
    clip_provider = None
    if args.extra_pool is not None:
        from arc.training.scene_provider import (
            DumpClipSceneProvider,
            SceneProviderByRoot,
        )

        clip_provider = DumpClipSceneProvider(
            size=args.size,
            min_shared_queries=args.min_shared_queries,
            max_depth=args.kubric_max_depth,
            query_anchor_slots=parse_query_anchor_slots(
                args.query_anchors, flag="--query_anchors"
            ),
            adaptive_query_anchors=args.adaptive_query_anchors,
            input_depth=args.depth_input,
            input_camera_vectors=args.camera_input,
        )
        training_provider = SceneProviderByRoot(
            {str(args.scene_pool): provider, str(args.extra_pool): clip_provider}
        )
    try:
        # MVTracker's own parse of the name, which every dataset the provider
        # builds starts from; it needs MVTracker importable, as every step does.
        provider.loader_kwargs()
        # The pool as the loader lists it now against the index the stream was
        # drawn from: a re-pack since would make a step draw a camera its scene
        # lost. The scan is the one the steps load from (cached per root), at
        # the data_root strings the plans carry. The extra pool's clips by name.
        if args.scene_pool is not None:
            try:
                provider.check_pool_index(str(args.scene_pool), index)
            except SceneProviderError:
                raise
            except Exception as error:
                # The loader's own failure building the pool (a ValueError,
                # a zipfile.BadZipFile from a damaged archive, ...).
                raise _loader_refusal("--scene_pool", args.scene_pool, error) from error
        if clip_provider is not None:
            clip_provider.check_pool_index(str(args.extra_pool), extra.index)
        # Built on every rank -- the preflight in run_training refuses a bad
        # held-out set on every rank alike -- though only rank 0 scores it.
        held_out = _held_out_set(args, provider, benchmark_provider)
        held_out_names = (
            [] if held_out is None else [plan.seq_name for plan in held_out.plans]
        )
        if held_out is not None and held_out.benchmark is None:
            # The list's names against the pool, scanned once here; the
            # preflight loads every scene from the same cached dataset.
            try:
                provider.require_scenes(args.val_data_root, held_out_names)
            except SceneProviderError as error:
                raise SceneProviderError(
                    f"--val_scenes_file {args.val_scenes_file}: {error}; fix the "
                    "list, or point --val_data_root at the pool that holds them"
                ) from error
            except Exception as error:
                # The loader's own failure building the pool, as above.
                raise _loader_refusal("--val_data_root", args.val_data_root, error) from error
        _check_visual_scenes_held_out(args.eval_visual_scenes, held_out_names)
    except (ValueError, SceneProviderError) as exc:
        parser.error(str(exc))
    if held_out is not None and held_out.plans and owner:
        # anchors=SEATED/ASKED, so a spec deliberately wider than the held-out
        # window is readable from the log at step 0 rather than from an eval
        # directory that does not exist until the first boundary.
        realized = _val_anchor_spec(args)
        print(
            f"held_out_scenes={len(held_out.plans)} "
            f"anchors={len(realized)}/{len(args.query_anchors)} "
            f"at --eval_every {args.eval_every}"
        )

    import random

    import numpy as np

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    install_signal_handlers()

    model = Arc.from_pretrained(
        args.checkpoint_dir, max_time_indices=args.max_time_indices
    ).to("cuda")
    model.set_freeze(
        args.freeze_mode,
        depth_input=args.depth_input,
        camera_input=args.camera_input,
        # The refiner trains only when a second pass exists to read it; at
        # one pass it stays frozen and the parameter set is today's.
        refine=args.refine_iters > 1,
    )
    model.set_encoder_local_checkpointing(args.encoder_local_checkpointing)
    report = assert_trainable_parameter_set(
        model,
        freeze_mode=args.freeze_mode,
        max_time_indices=args.max_time_indices,
        depth_input=args.depth_input,
        camera_input=args.camera_input,
        refine=args.refine_iters > 1,
    )
    # The run's configuration lines, once: every rank built the same model.
    if owner:
        print(
            f"trainable={report['tensor_count']} tensors / "
            f"{report['parameter_count']} parameters ({args.freeze_mode}) "
            f"encoder_local_checkpointing={args.encoder_local_checkpointing}"
        )

    # Before build_optimizer, which splits the embedding into its own
    # --embedding_lr group by module identity. Printed because "the table was
    # never seeded" is otherwise invisible until an eval shows the shuffled arm
    # matching the plain one, which is days in.
    seeded = seed_time_index_embedding(model, args)
    if owner:
        print(
            f"time_embedding_init={args.time_embedding_init} "
            f"scale={args.time_embedding_init_scale} applied={seeded}"
        )

    optimizer, learning_rates, _encoder = build_optimizer(
        model,
        lr=args.lr,
        embedding_lr=args.embedding_lr,
        encoder_lr=args.encoder_lr,
        geometry_lr=args.geometry_lr,
    )
    if owner:
        print(f"learning_rates={learning_rates}")
    scaler = torch.cuda.amp.GradScaler(enabled=args.precision == "16-mixed")

    # This rank's share of the draw. At one rank the plan is the tally itself --
    # a manifest's included, whose length is not num_steps.
    plans = tally.planned
    if args.world_size > 1:
        plans = shard_plans(
            tally.planned,
            rank=get_rank(),
            world_size=args.world_size,
            num_steps=args.num_steps,
        )

    output_dir = Path(args.output_dir)
    result = run_training(
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        plans=plans,
        args=args,
        scene_provider=training_provider,
        output_dir=output_dir,
        held_out=held_out,
    )
    # Rank 0 writes the run's summary; every other rank's part ends here, once
    # rank 0 has written it. run_training returns on those ranks while rank 0
    # may still be writing the tail train_state.pt -- an interrupted run's
    # resume point -- and an srun with --wait kills the remaining tasks that
    # long after the first one exits, so they wait in one last collective,
    # which rank 0 enters only after its writes.
    if not owner:
        wait_for_every_rank()
        dist.destroy_process_group()
        return

    summary = {
        **_plan_summary(tally, args),
        "start_step": result["start_step"],
        "completed_steps": result["completed_steps"],
        "resumed_from": result["resumed_from"],
        "interrupted_by": result["interrupted_by"],
        "scene_cache": result["scene_cache"],
        "scene_load_skips": result["scene_load_skips"],
        # Split by pool, with an extra pool only.
        **(
            {"scene_load_skips_by_pool": result["scene_load_skips_by_pool"]}
            if "scene_load_skips_by_pool" in result
            else {}
        ),
        "unsupervisable_steps": result["unsupervisable_steps"],
        # This invocation's executed steps, like history and evaluations: a
        # resumed run's totals restart with it.
        "eligibility_totals": result["eligibility_totals"],
        # Same scope, and the companion to settings.query_anchors above: that
        # says what was asked for, this says what the stream actually seated.
        # They differ only under --adaptive_query_anchors, which is exactly when
        # the spec stops being a readable answer.
        "realized_anchor_counts": result["realized_anchor_counts"],
        # Same scope again. Empty when the confidence term ran and dropped
        # nothing, which is a measurement; empty ALSO when the term never ran,
        # which settings.confidence_weight above is what disambiguates.
        "confidence_dropped_totals": result["confidence_dropped_totals"],
        # Same scope again, and the run-scoped companion to the plan-side
        # distinct_time_indices_per_step above: that says what the MANIFEST
        # offers, this says what the executed steps actually found.
        "velocity_term_totals": result["velocity_term_totals"],
        "evaluations": result["evaluations"],
        "trainable_tensor_count": report["tensor_count"],
        "trainable_parameter_count": report["parameter_count"],
        # The base rates the run trained under, named as build_optimizer names
        # them: on a --resume the checkpoint's, not the flags' that main printed
        # at startup before the resume replaced them.
        "learning_rates": learning_rates_in_effect(
            learning_rates, result["base_learning_rates"]
        ),
        # In the run's own artifacts because it mirrors a value from another
        # repo's config: when the two curves are compared, the depth clip each
        # was trained under should be readable from the run rather than inferred
        # from whichever version of train.yaml happens to be checked out. With
        # --extra_pool it is the clips' label-depth cap too.
        "kubric_max_depth": float(args.kubric_max_depth),
        # Run identity: what this run replayed, from where, against which
        # held-out set, under which loss and clip. Every one of these had to be
        # recovered from the sbatch script to read an archived summary, which is
        # in the other repo and moves independently of this one.
        # None for a sampled run; scene_source above says what it was instead.
        "manifest": None if args.manifest is None else str(args.manifest),
        # What that manifest planned, as the checkpoint stores and a resume
        # compares it: the path alone does not say which steps were replayed.
        "manifest_records": args.manifest_records,
        "checkpoint_dir": str(args.checkpoint_dir),
        # What that directory held, as base_weights_identity hashes it: the path
        # alone does not say which base weights a run trained against.
        "base_weights": args.base_weights,
        "dataset_name": args.dataset_name,
        "size": args.size,
        # The track-pool minimum, which decides which loaded scenes train.
        "min_shared_queries": args.min_shared_queries,
        "val_scenes_file": (
            None if args.val_scenes_file is None else str(args.val_scenes_file)
        ),
        "val_data_root": (
            None if args.val_data_root is None else str(args.val_data_root)
        ),
        "eval_every": args.eval_every,
        "huber_delta_m": args.huber_delta_m,
        "grad_clip": args.grad_clip,
        "num_steps": args.num_steps,
        "warmup_steps": args.warmup_steps,
        "seed": args.seed,
        "freeze_mode": args.freeze_mode,
        "precision": args.precision,
        "gpu_name": (
            torch.cuda.get_device_name(torch.cuda.current_device())
            if torch.cuda.is_available()
            else None
        ),
        # The run-wide peak run_training measured: the max over each window's
        # reading with the tail folded in, and above one rank the largest any
        # rank's GPU reached.
        "peak_gpu_memory_bytes": result["peak_gpu_memory_bytes"],
        # Above one rank only, so a single-process summary is the one it was: the
        # timeout the group's collectives ran under, and the replica check --
        # true whenever this file exists, since a mismatch stops the run before
        # it is written -- with how many comparisons it made.
        **(
            {
                "collective_timeout_minutes": args.collective_timeout_minutes,
                "replicas_identical": True,
                "replica_checks": result["replica_checks"],
            }
            if args.world_size > 1
            else {}
        ),
        **_gate_verdicts(
            {
                "interrupted_by": result["interrupted_by"],
                "completed_steps": result["completed_steps"],
                # The loop's target is range(start_step, num_steps): plans wrap
                # when num_steps exceeds the planned count and only a prefix
                # replays when it is below it (the normal case, 20k against a
                # ~50k-record manifest). The manifest's planned_steps is data,
                # not the bar -- it stays in the summary above.
                "target_steps": args.num_steps,
            }
        ),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"summary={output_dir / 'run_summary.json'}")
    # Reported verdicts, never an exit code: the verdict of a multi-scene run is
    # the held-out curve, not a threshold on a single number.
    print(f"gates_passed={summary['gates_passed']}")
    if args.world_size > 1:
        # Rank 0's half of the last collective: every write is done.
        wait_for_every_rank()
        dist.destroy_process_group()


def _val_window(args) -> tuple[tuple[int, ...], str]:
    """The held-out window's times and the bound that decided them, from flags.

    The training side's own primitive, so the held-out window is the same
    three-way min a training step gets -- the budget at this camera count, the
    embedding table, and the clip's own length at ``--stride`` -- rather than a
    restatement of two of its terms.  The third term is what
    ``--observation_budget 60`` died on: without it the window planned frames
    0..28 against the loader's 24-frame clip, and ``build_scene`` refused it
    after the model load.  ``--val_seq_len`` is a flag rather than a loaded
    fact so this stays answerable under ``--plan_only`` and before any scene
    loads.

    Times start at frame 0 at a fixed stride, which is what keeps held-out
    curves comparable with the archived smokes.
    """

    return select_times(
        frame_start=0,
        seq_len=args.val_seq_len,
        view_count=len(args.val_cameras),
        budget=args.observation_budget,
        stride=args.stride,
        max_time_indices=args.max_time_indices,
    )


def _val_time_count(args) -> int:
    """How many times the held-out window seats, purely from flags.

    Factored out of :func:`_val_plans` so the parse-time anchor-seating check
    and the plans it vouches for cannot drift apart: both read
    :func:`_val_window`, so a bound that narrows the plans narrows this count
    -- and every slot check resting on it -- in the same call.
    """

    return len(_val_window(args)[0])


def _val_anchor_slots(args) -> tuple[tuple[int, int], ...]:
    """The slots the held-out window actually seats, purely from flags.

    Factored out beside :func:`_val_time_count` for the reason its docstring
    gives: the parse-time check and the thing it vouches for must not drift.
    This is ``resolve_query_anchors``'s adaptive branch expressed on the one
    window ``_val_plans`` builds -- the same drop rule, decided by flags alone,
    so it is answerable under ``--plan_only`` and before any scene loads.

    Order is preserved, because it is stream-defining: the first surviving slot
    is primary and owns the Sim(3).
    """

    val_times = _val_time_count(args)
    return tuple(
        (view_slot, time_slot)
        for view_slot, time_slot in parse_query_anchor_slots(
            args.query_anchors, flag="--query_anchors"
        )
        if view_slot < len(args.val_cameras) and time_slot < val_times
    )


def _val_anchor_spec(args) -> list[str]:
    """:func:`_val_anchor_slots` in the canonical ``VIEWSLOT:TIMESLOT`` strings.

    The eval records these, the preflight's refusal names them and the plan
    summary carries them; formatting them at each site is exactly the drift this
    pair exists to prevent.
    """

    return [
        f"{view_slot}:{time_slot}" for view_slot, time_slot in _val_anchor_slots(args)
    ]


def _has_held_out(args) -> bool:
    """Whether the run has a held-out set to score: a scene list or a benchmark.

    Every eval-only flag and the held-out window's seating check gate on this
    rather than on --val_scenes_file, so a benchmark-only run is checked
    exactly like one with a scene list. A benchmark is a clip set
    (--eval_benchmark_clips), which counts whenever it is given, even empty
    (see _validate_args).
    """

    return bool(args.val_scenes_file or args.eval_benchmark_clips is not None)


def _eval_anchor_slots(args) -> tuple[tuple[int, int], ...]:
    """The held-out eval's extra anchor slots, purely from flags; empty when off.

    They sit behind the seated training slots (:func:`_val_anchor_slots`):
    ``all`` is every remaining (camera slot, time slot) pair of the held-out
    window, time-major -- every camera of one time before the next time --
    and VIEWSLOT:TIMESLOT strings are those slots, in the order given. Raises
    for ``all`` beside slots, a malformed or repeated slot, one the window
    cannot seat, and one the spec already seats, which would anchor one
    observation twice.

    Pure: _validate_args calls it for its refusals and run_training, through
    :func:`_eval_anchor_spec`, for the value.
    """

    values = args.eval_query_anchors
    if values is None:
        return ()
    seated = _val_anchor_slots(args)
    camera_count = len(args.val_cameras)
    time_count = _val_time_count(args)
    if "all" in values:
        if len(values) > 1:
            raise ValueError(
                "--eval_query_anchors takes VIEWSLOT:TIMESLOT strings or 'all' "
                f"alone, got {values}"
            )
        return tuple(
            (view_slot, time_slot)
            for time_slot in range(time_count)
            for view_slot in range(camera_count)
            if (view_slot, time_slot) not in seated
        )
    slots = parse_query_anchor_slots(values, flag="--eval_query_anchors")
    for view_slot, time_slot in slots:
        if view_slot >= camera_count:
            raise ValueError(
                f"--eval_query_anchors view slot {view_slot} does not fit the "
                f"held-out window's {camera_count} cameras (--val_cameras)"
            )
        if time_slot >= time_count:
            raise ValueError(
                f"--eval_query_anchors time slot {time_slot} does not fit the "
                f"held-out window's {time_count} times (the least of "
                "--observation_budget // len(--val_cameras), --max_time_indices, "
                "and the --val_seq_len clip at --stride)"
            )
        if (view_slot, time_slot) in seated:
            raise ValueError(
                f"--eval_query_anchors {view_slot}:{time_slot} is already a seated "
                f"training anchor ({' '.join(_val_anchor_spec(args))}); the flag "
                "adds anchors behind those"
            )
    return slots


def _eval_anchor_spec(args) -> list[str] | None:
    """:func:`_eval_anchor_slots` as canonical strings, or None without the flag.

    None and [] say different things: no --eval_query_anchors, against an
    ``all`` that found every pair of the window seated already.
    """

    if args.eval_query_anchors is None:
        return None
    return [
        f"{view_slot}:{time_slot}" for view_slot, time_slot in _eval_anchor_slots(args)
    ]


def _eval_query_anchor_source(args) -> str:
    """The query anchor the held-out eval composes the tracks on, from flags.

    ``--eval_query_anchor_source`` when given, else the training source,
    ``--query_anchor_source``: a model is scored on the anchor it trained
    against unless the flag says otherwise, which is what lets one switch
    score a ground-truth-trained run on its own predicted anchor.

    Pure; run_training and ``_plan_summary`` call it for the value, so the
    precedence is stated here and nowhere else.
    """

    if args.eval_query_anchor_source is not None:
        return args.eval_query_anchor_source
    return args.query_anchor_source


def _val_plans(args) -> list[StepPlan]:
    """Held-out scenes as plans, so eval and training share one scene path.

    These carry no ``track_indices``: there is no recorded draw on the held-out
    side, and every step supervises every eligible track anyway. The window is
    :func:`_val_window`'s -- training's own ``select_times`` over the held-out
    clip -- which is what makes the two curves the same measurement.
    """

    if not args.val_scenes_file:
        return []
    cameras = tuple(args.val_cameras)
    window = _val_window(args)
    return [
        _held_out_plan(
            args,
            name,
            data_root=args.val_data_root,
            cameras=cameras,
            window=window,
        )
        for name in _val_scene_names(args)
    ]


def _val_scene_names(args) -> list[str]:
    """--val_scenes_file's scene names, refused unless they are a usable list.

    A JSON list of distinct non-empty strings, the form a scene's directory or
    archive name takes: a dict or a string would iterate as its keys or its
    characters, a number names no Kubric scene ("0731" is not 731), a repeated
    name would score one scene twice in every mean, and an empty list would
    run no held-out eval at all, leaving a run that asked for a held-out curve
    without one. Read before the model load, so a malformed file costs
    seconds; not read at all when --eval_benchmark_clips replaces the list.
    Raises ``ValueError``.
    """

    path = Path(args.val_scenes_file)
    try:
        names = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"--val_scenes_file {path} cannot be read as JSON: {exc}"
        ) from exc
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
    ):
        raise ValueError(
            f"--val_scenes_file {path} must hold a non-empty JSON list of "
            f"non-empty scene-name strings, got {names!r:.200}"
        )
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise ValueError(
            f"--val_scenes_file {path} names {duplicates} more than once"
        )
    return names


def _open_benchmark(args):
    """The held-out benchmark's provider, or None without a benchmark flag.

    Its window is the held-out one, and its scenes are anchored at the
    training spec's seated held-out slots, exactly as --val_scenes_file's are.
    A clip set (--eval_benchmark_clips) takes each clip's views by position, so
    every clip must hold len(--val_cameras) views and --val_seq_len frames
    (:class:`arc.training.scene_provider.BenchmarkClipSceneProvider`). Raises
    ``ValueError`` for what opening the set reveals.
    """

    if args.eval_benchmark_clips is not None:
        from arc.training.scene_provider import BenchmarkClipSceneProvider

        return BenchmarkClipSceneProvider(
            clips=args.eval_benchmark_clips,
            view_count=len(args.val_cameras),
            seq_len=args.val_seq_len,
            max_depth=args.kubric_max_depth,
            query_anchor_slots=_val_anchor_slots(args),
            size=args.size,
            input_depth=args.depth_input,
            input_camera_vectors=args.camera_input,
        )
    return None


def _held_out_set(args, provider, benchmark_provider) -> HeldOut | None:
    """The held-out set run_training scores, or None without one.

    A benchmark's scenes when one was opened -- they replace --val_scenes_file's
    when both are given -- else the scene list's, on the training ``provider``,
    which loads them by the replay protocol like any step, when anything will
    score it (_reads_held_out_list: not at --eval_every 0).
    """

    if benchmark_provider is not None:
        return HeldOut(
            plans=_benchmark_plans(args, benchmark_provider),
            scene_provider=benchmark_provider,
            benchmark=_benchmark_record(args, benchmark_provider),
        )
    if _reads_held_out_list(args):
        return HeldOut(plans=_val_plans(args), scene_provider=provider, benchmark=None)
    return None


def _benchmark_plans(args, provider) -> list[StepPlan]:
    """A benchmark's test scenes as held-out plans, every one, in its own order.

    On the provider's cameras -- a clip set's view positions 0..V-1, which its
    provider maps through each clip's view_ids -- and on the same
    :func:`_val_window` the scene-list plans get, so every held-out source is
    scored on one window.
    """

    window = _val_window(args)
    return [
        _held_out_plan(
            args,
            name,
            data_root=provider.data_root,
            cameras=provider.cameras,
            window=window,
        )
        for name in provider.scene_names
    ]


def _held_out_plan(args, name: str, *, data_root, cameras, window) -> StepPlan:
    """One held-out scene's plan, on ``window`` (``_val_window``'s times and bound)."""

    times, bound = window
    return StepPlan(
        step=-1,
        seq_name=name,
        data_root=data_root,
        cameras=cameras,
        times=times,
        frame_start=0,
        # The clip's length, as on a training plan, not the window's span:
        # at budget 24 the span is 12 frames of a 24-frame clip.
        seq_len=args.val_seq_len,
        stride=args.stride,
        # Which of the three terms decided T -- 'window' from budget 52 up,
        # where the clip is shorter than the budget would allow.
        time_bound=bound,
        track_indices=(),
        scene_transform=None,
        depth_type="gt",
        # No recorded pool: a held-out scene comes from a JSON list or a
        # benchmark, never from a manifest row, so there is no drawn-from count
        # to check the loaded pool against. Asserting the held-out pool's size
        # here would be inventing a fact rather than replaying one.
        real_len=None,
    )


def _benchmark_record(args, provider) -> dict:
    """What the eval records about a benchmark: its identity and the window."""

    times, _bound = _val_window(args)
    return {
        **provider.identity(),
        "window": {"stride": args.stride, "covered_times": list(times)},
    }


if __name__ == "__main__":
    main()
