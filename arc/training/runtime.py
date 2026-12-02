"""Runtime helpers for the temporal-tracking trainer.

These grew inside the one-scene driver that preceded the trainer and moved here
when the trainer became their second caller.  Keeping one copy matters because
a copy is exactly how the guards here stop being guards: the freeze-mask
assertion, the frozen-gradient check and the finite-gradient check exist to make
a silent no-op loud, and two divergent copies make them quiet again.

Nothing here knows about ``argparse``.  ``build_optimizer`` takes scalars rather
than a ``Namespace`` precisely so a caller with a different parser can use it
without inheriting the trainer's flag names.

The per-anchor supervision mechanism (``cut_features`` through
``accumulate_weighted``) lives here for the same reason: it was built and
measured on the one-scene driver, the trainer runs the identical structure, and
the tests drive each piece directly.

Deliberately **not** re-exported from ``arc.training``'s ``__all__``:
``gradient_norm`` and ``move_views_to_cuda`` are device-specific, and the
package's public surface is device-neutral.  Import them from
``arc.training.runtime`` explicitly.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch

from arc.models.arc.heads.motiondecoder import (
    REFINER_CORRELATION_DIM,
    REFINER_FIELD_CHANNELS,
    REFINER_NEIGHBOURS,
)
from arc.training.losses import adjacent_pair_indices, compose_tracking_loss
from arc.training.sparse_tracking import (
    camera_major_layout,
    sparse_targets,
    sparse_targets_per_time,
)


# Per freeze mode: (trainable tensor count, trainable parameters excluding the
# time-index embedding, whose row count is a flag, and excluding the geometry
# injections and the track refiner, whose trainability is a flag -- all three
# enter as explicit separate terms in assert_trainable_parameter_set. The
# refiner sits INSIDE motion_decoder, whose blanket unfreeze the rows count;
# the rows exclude it because set_freeze re-freezes it by name unless refine).
# Measured on a meta-device Arc. A refactor that silently changes a freeze
# mask must fail here rather than quietly costing GPU weeks.
EXPECTED_TRAINABLE_SETS = {
    "temporal_tracking": (231, 314_551_588),
    "temporal_tracking_global_attention": (483, 711_268_132),
    # The global-attention set plus the reconstruction heads the point loss
    # trains: DualDPT's depth path (62 / 35_540_194) and CameraDec without its
    # fov head (8 / 18_902_023). The ray branch and fc_fov stay frozen.
    "temporal_tracking_global_attention_geometry": (553, 765_710_349),
}
TIME_EMBEDDING_DIM = 1536
# The encoder's own width, patch size and the injections' input widths,
# mirrored like TIME_EMBEDDING_DIM so this module stays import-light; a test
# pins them against the meta-device Arc's real modules. ENCODER_EMBED_DIM is
# numerically TIME_EMBEDDING_DIM today but names a different fact: the
# injections' sizes depend on the encoder width, not the time table's row
# width.
ENCODER_EMBED_DIM = 1536
ENCODER_PATCH_SIZE = 14
DEPTH_EMBED_CHANNELS = 2
CAMERA_VECTOR_DIM = 11
# (tensor count, parameter count) each zero-init injection adds when its flag
# unfreezes it: one weight plus one bias, derived from embed_dim and patch
# size rather than hand-counted.
DEPTH_EMBED_TRAINABLE = (
    2,
    ENCODER_EMBED_DIM * DEPTH_EMBED_CHANNELS * ENCODER_PATCH_SIZE**2
    + ENCODER_EMBED_DIM,
)
CAMERA_PROJ_TRAINABLE = (
    2,
    ENCODER_EMBED_DIM * CAMERA_VECTOR_DIM + ENCODER_EMBED_DIM,
)
# The track refiner's widths are IMPORTED from arc.models.arc.heads.motiondecoder
# (see the import block above), not restated like the encoder widths: this
# module already loads the model stack through sparse_tracking, so a mirror
# would duplicate a constant to dodge no import at all, which the working
# agreements forbid; the ruling is the maintainer's (2026-09-28). The
# refiner's token width is the motion decoder's embed_dim, which Arc constructs
# at the encoder width (arc.py passes embed_dim=1536), so the arithmetic
# below may use ENCODER_EMBED_DIM, and a test pins the result against the
# meta-device Arc's real refiner.
# (tensor count, parameter count) the refiner adds when --refine_iters > 1
# unfreezes it: field_embed, a patch-size conv over the 3-channel previous
# field; query_proj and key_proj, embed width to correlation width; and
# read_proj, k neighbours x (one correlation + three offsets) back to the
# embed width. A weight plus a bias each, derived from the widths rather than
# hand-counted; 1_398_016 at the production widths.
REFINER_TRAINABLE = (
    8,
    ENCODER_EMBED_DIM * REFINER_FIELD_CHANNELS * ENCODER_PATCH_SIZE**2
    + ENCODER_EMBED_DIM
    + 2 * (ENCODER_EMBED_DIM * REFINER_CORRELATION_DIM + REFINER_CORRELATION_DIM)
    + REFINER_NEIGHBOURS * 4 * ENCODER_EMBED_DIM
    + ENCODER_EMBED_DIM,
)


def assert_trainable_parameter_set(
    model,
    *,
    freeze_mode: str,
    max_time_indices: int,
    depth_input: bool = False,
    camera_input: bool = False,
    refine: bool = False,
) -> dict:
    """Fail if the freeze mask is not exactly the set the mode promises.

    This is the guard the whole module exists for: a refactor that silently
    changes which parameters train must stop the run here rather than quietly
    cost GPU weeks.  It is the one expectation and the one message -- a second
    copy beside a caller is how the two drift until only one of them is still
    checking anything.

    Returns the trainable-parameter report so a caller can log it without asking
    the model twice.
    """

    report = model.get_trainable_parameter_report()
    expected_tensors, expected_non_embedding = EXPECTED_TRAINABLE_SETS[freeze_mode]
    expected_parameter_count = (
        expected_non_embedding + max_time_indices * TIME_EMBEDDING_DIM
    )
    # Each injection is its own explicit term, like the embedding above, so
    # every flag arm derives from the one table.
    if depth_input:
        expected_tensors += DEPTH_EMBED_TRAINABLE[0]
        expected_parameter_count += DEPTH_EMBED_TRAINABLE[1]
    if camera_input:
        expected_tensors += CAMERA_PROJ_TRAINABLE[0]
        expected_parameter_count += CAMERA_PROJ_TRAINABLE[1]
    # The refiner is priced the same way. It rides inside motion_decoder,
    # whose blanket unfreeze the rows count, but the rows were measured with
    # it frozen -- set_freeze re-freezes it by name unless refine -- so they
    # stay exact at refine=False and a mask that forgot the re-freeze fails
    # there by 8 tensors; this term is what admits exactly those eight at
    # refine=True, priced like the injections instead of a second table.
    if refine:
        expected_tensors += REFINER_TRAINABLE[0]
        expected_parameter_count += REFINER_TRAINABLE[1]
    if (
        report["tensor_count"] != expected_tensors
        or report["parameter_count"] != expected_parameter_count
    ):
        raise RuntimeError(
            f"Unexpected {freeze_mode} parameter set: "
            f"{report['tensor_count']} tensors / "
            f"{report['parameter_count']} parameters; expected "
            f"{expected_tensors} / {expected_parameter_count}"
        )
    return report


def autocast_context(precision: str):
    if precision == "32":
        return nullcontext()
    dtype = torch.float16 if precision == "16-mixed" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def gradient_norm(parameters) -> float:
    """L2 norm over every parameter that carries a gradient.

    The accumulator follows the first gradient's device rather than naming one.
    On CUDA that is bit-identical to seeding it with a zero scalar -- ``0 + x``
    is exact in float32, and the summation order is unchanged -- and it is what
    lets a CPU-only test drive a training step at all, which the guards below
    are worth nothing without.
    """

    squared_norm = None
    for parameter in parameters:
        if parameter.grad is None:
            continue
        contribution = parameter.grad.detach().float().square().sum()
        squared_norm = (
            contribution if squared_norm is None else squared_norm + contribution
        )
    return 0.0 if squared_norm is None else float(torch.sqrt(squared_norm).item())


def assert_frozen_gradients_absent(model) -> None:
    offenders = [
        name
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad and parameter.grad is not None
    ]
    if offenders:
        raise RuntimeError(
            "Frozen parameters received gradients: " + ", ".join(offenders[:10])
        )


def assert_trainable_gradients_finite(model) -> None:
    missing = []
    non_finite = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            missing.append(name)
        elif not torch.isfinite(parameter.grad).all():
            non_finite.append(name)
    if missing or non_finite:
        details = []
        if missing:
            details.append(f"missing gradients: {missing[:10]}")
        if non_finite:
            details.append(f"non-finite gradients: {non_finite[:10]}")
        raise RuntimeError("Invalid trainable gradients; " + "; ".join(details))


def move_views_to_cuda(views: list[dict]) -> None:
    for view in views:
        for key in ("img", "time_index", "track_query_idx"):
            view[key] = view[key].to("cuda", non_blocking=True)
        # Optional geometry inputs: present only when the run's flags attach
        # them, so unlike the trio above their absence is not an error.
        for key in ("depth_map", "camera_vector"):
            if key in view:
                view[key] = view[key].to("cuda", non_blocking=True)


def shuffled_index_views(scene) -> list[dict] | None:
    """Views with every non-primary camera's time indices reversed.

    Reversal keeps every index a valid, trained embedding row (in-distribution)
    while breaking cross-camera synchronization, which is exactly the structure
    the temporal indices exist to encode.  Each view dict is shallow-copied so
    the scene's own views keep their true indices.  Returns ``None`` when there
    is nothing to break: a single camera, or a single time (whose reversal is
    the identity).
    """

    time_count = len(scene.times)
    if len(scene.cameras) < 2 or time_count < 2:
        return None
    primary_camera = scene.cameras[0]
    views = []
    for observation, view in zip(scene.observations, scene.views):
        copy = dict(view)
        if observation.camera != primary_camera:
            copy["time_index"] = torch.tensor(
                [time_count - 1 - observation.semantic_time_index],
                dtype=torch.long,
                device=view["time_index"].device,
            )
        views.append(copy)
    return views


def build_optimizer(
    model,
    *,
    lr: float,
    embedding_lr: float | None = None,
    encoder_lr: float | None = None,
    geometry_lr: float | None = None,
) -> tuple[torch.optim.AdamW, dict[str, float | None], list]:
    """AdamW over named parameter groups with per-group learning rates.

    The embedding gets its own group so its rate is a free knob, and unfrozen
    encoder blocks get a lower default because the geometry heads read the
    features those blocks produce -- pretrained against them, and frozen under
    every preset but the geometry one.  Under that preset the trainable parts
    of the geometry heads (DualDPT, CameraDec) get their own ``geometry``
    group, at the encoder blocks' rate unless ``geometry_lr`` says otherwise:
    they are pretrained weights too, not fresh capacity.  Weight decay stays 0
    everywhere: no regularizer is part of this proof, and decoupled decay must
    not drag the unsupervised confidence output around.

    Mode-agnostic by construction: the groups are selected by ``requires_grad``
    and the embedding's name, never by the freeze mode, so a preset that unfreezes
    a different block set needs no change here.  An encoder-block or geometry
    group with no parameter is left out, so every preset that trains no geometry
    head builds exactly the groups it built before that group existed.  A test
    drives all three presets against this rather than leaving it as a claim.

    The returned rates name all four groups, ``None`` for one left out, and
    list the built ones in the optimizer's group order, which is what
    :func:`learning_rates_in_effect` reads them by.
    """

    embedding_parameters = [
        parameter
        for parameter in model.backbone.pretrained.time_index_embedding.parameters()
        if parameter.requires_grad
    ]
    # The zero-init geometry injections go in the decoder group at the full
    # rate, deliberately: (a) they are fresh capacity that must grow out of
    # zero, not pretrained features the 0.1x encoder rate exists to protect;
    # (b) under the narrow temporal_tracking preset the encoder group must
    # stay empty (its rate is reported as None), which an injection placed
    # there would silently change. getattr because tiny test doubles carry no
    # injections; a real trainable injection that escaped collection still
    # trips the grouped != trainable refusal below.
    injection_parameters = [
        parameter
        for module in (
            getattr(model.backbone.pretrained, "depth_patch_embed", None),
            getattr(model.backbone.pretrained, "camera_proj", None),
        )
        if module is not None
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    head_parameters = [
        parameter
        for module in (model.motion_decoder, model.track_head)
        for parameter in module.parameters()
        if parameter.requires_grad
    ] + injection_parameters
    encoder_parameters = [
        parameter
        for name, parameter in model.backbone.named_parameters()
        if parameter.requires_grad
        and "time_index_embedding" not in name
        and "depth_patch_embed" not in name
        and "camera_proj" not in name
    ]
    geometry_parameters = [
        parameter
        for module in (model.head, model.cam_dec)
        for parameter in module.parameters()
        if parameter.requires_grad
    ]
    encoder_rate = lr * 0.1 if encoder_lr is None else encoder_lr
    learning_rates = {
        "decoder": lr,
        "embedding": lr if embedding_lr is None else embedding_lr,
        "encoder_blocks": encoder_rate,
        "geometry": encoder_rate if geometry_lr is None else geometry_lr,
    }
    groups = [
        {"params": head_parameters, "lr": learning_rates["decoder"]},
        {"params": embedding_parameters, "lr": learning_rates["embedding"]},
    ]
    if encoder_parameters:
        groups.append(
            {"params": encoder_parameters, "lr": learning_rates["encoder_blocks"]}
        )
    else:
        learning_rates["encoder_blocks"] = None
    if geometry_parameters:
        groups.append(
            {"params": geometry_parameters, "lr": learning_rates["geometry"]}
        )
    else:
        learning_rates["geometry"] = None

    grouped = sum(parameter.numel() for group in groups for parameter in group["params"])
    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    if grouped != trainable:
        raise RuntimeError(
            f"Parameter groups cover {grouped} parameters but {trainable} are "
            "trainable; a trainable parameter escaped every group"
        )
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    return optimizer, learning_rates, encoder_parameters


def learning_rates_in_effect(
    learning_rates: dict[str, float | None], base_learning_rates
) -> dict[str, float | None]:
    """``build_optimizer``'s named rates, each built group's set to the rate in effect.

    ``base_learning_rates`` lists one base rate per optimizer group, in group
    order -- on a ``--resume`` the checkpoint's, which win over the flags -- and
    the built groups are the names ``learning_rates`` does not map to ``None``,
    in the same order.  So the result is what the run trained under, in the
    shape the flags' rates were reported in.
    """

    built = [name for name, rate in learning_rates.items() if rate is not None]
    if len(built) != len(base_learning_rates):
        raise ValueError(
            f"{len(base_learning_rates)} base rates for the {len(built)} built "
            f"groups {built}; the optimizer was built with a different group layout"
        )
    return {
        **learning_rates,
        **{name: float(rate) for name, rate in zip(built, base_learning_rates)},
    }


def tracking_only(raw_predictions: dict, keep_confidence: bool = False) -> dict:
    """The loss's view of one head pass: ``track_multi`` and ``track_query_idx``.

    ``conf_track_multi`` is kept only when the confidence term reads it.
    ``train_step`` rebinds its own dict to the result before the pass's
    backward, so at weight 0 the channel's never-backwarded graph is released
    there instead of holding the track head's checkpoints through the backward.
    The held-out eval calls this under ``no_grad``, where no graph is held.
    """

    kept = {
        "track_multi": raw_predictions["track_multi"],
        "track_query_idx": raw_predictions["track_query_idx"],
    }
    if keep_confidence:
        kept["conf_track_multi"] = raw_predictions["conf_track_multi"]
    return kept


# --- The per-anchor memory mechanism. Several anchors are supervised as one
# encoder pass plus one track-head pass per anchor, each backwarded onto a
# detached cut of the backbone taps; the summed cut gradients then flow through
# the encoder exactly once. The one-scene driver measured the marginal cost of
# an extra anchor at a flat ~2.3 GiB against a 135 GiB primary arm at the
# 48-observation window -- which is what a widened Q axis cannot deliver.


def cut_features(feats):
    """Detach the backbone taps into leaves, returning the cut and its pairs.

    This is the encoder/head boundary that lets several anchors be supervised
    without holding several track-head graphs at once.  Each anchor's head pass
    runs on the leaves and backwards immediately, freeing its own graph and
    leaving its gradient on the cut; one
    ``torch.autograd.backward(originals, leaf_grads)`` afterwards pushes the
    summed gradient through the encoder exactly once.  Summing gradients at a
    cut is the chain rule, so this is identical to one combined backward -- not
    an approximation -- while the encoder is neither re-run nor re-differentiated
    per anchor.  The point term rides the same boundary: under it the
    reconstruction reads the leaves too, and its backward lands on them before
    the first head pass.
    """

    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    def cut(value):
        if torch.is_tensor(value):
            if not value.requires_grad:
                return value
            leaf = value.detach().requires_grad_(True)
            pairs.append((value, leaf))
            return leaf
        if isinstance(value, (list, tuple)):
            return type(value)(cut(item) for item in value)
        return value

    return cut(feats), pairs


def backward_through_cut(pairs) -> None:
    """Push the accumulated gradients -- every anchor's, and the point term's
    when it runs -- back through the encoder once."""

    if not pairs:
        return
    originals = [original for original, _ in pairs]
    gradients = [
        torch.zeros_like(leaf) if leaf.grad is None else leaf.grad
        for _, leaf in pairs
    ]
    torch.autograd.backward(originals, gradients)


def encode_views(model, views):
    """The images and the backbone taps: the per-step work no query depends on.

    The reconstruction is not run here: the caller decides first whether to
    cut the taps (:func:`cut_features`), and ``model.reconstruct`` reads
    whichever it hands over -- the cut leaves whenever a cut is taken, so the
    point term's backward lands on the same cut the anchors' do.
    """

    images, _, time_indices, depth_maps, camera_vectors = model._preprocess_input(views)
    feats = model.encode_features(
        images,
        time_indices=time_indices,
        depth_maps=depth_maps,
        camera_vectors=camera_vectors,
    )
    return images, feats


def anchor_tracks(
    model,
    feats,
    images,
    scene,
    anchor_index,
    *,
    views_per_time: int = 1,
    merge: bool = False,
    refinement=None,
):
    """One anchor's dense field, shaped as the Q=1 raw dict the loss expects.

    Under ``merge`` the dict's observation axis is one field per time index
    (the merged head, at any ``views_per_time`` including 1);
    ``track_query_idx`` stays the S-grid slot index either way -- it names the
    anchor, not a row of the output.

    ``refinement`` is ONE iteration's ``RefinementInput`` (the previous
    field, detached by the caller, with the anchor and key clouds) and is
    handed straight to ``track_for_query``, untouched; it validates itself at
    construction.  This helper shapes one head pass; the unrolled loop stays
    in the trainer, which backwards after each pass and so bounds retention
    to one head graph -- baking the loop in here would hold K of them.
    ``None`` is exactly today's single pass.
    """

    slot = scene.anchor_observation_slots[anchor_index]
    # Branched so the flag-off call keeps its exact spelling: injected fakes
    # bind today's three-positional surface. The refinement keyword is passed
    # only when set, for the same reason.
    if refinement is not None:
        track, track_conf = model.track_for_query(
            feats,
            images,
            slot,
            views_per_time=views_per_time,
            merge=merge,
            refinement=refinement,
        )
    elif not merge:
        track, track_conf = model.track_for_query(feats, images, slot)
    else:
        track, track_conf = model.track_for_query(
            feats, images, slot, views_per_time=views_per_time, merge=True
        )
    return {
        "track_multi": track[:, None],
        "conf_track_multi": track_conf[:, None],
        "track_query_idx": torch.tensor([slot], device=track.device),
    }


def anchor_sample_counts(
    scene,
    correspondences,
    anchor_count: int,
    *,
    merge_synchronized_slots: bool = False,
) -> list[int]:
    """Supervised sample count per anchor, from the scene alone.

    These are the weights that make per-anchor backward equal one combined
    ``reduction="mean"``.  They come from ``sparse_targets`` -- reduced to one
    column per time under ``merge_synchronized_slots``, exactly as the loss
    reduces them -- the same masking the loss itself applies, so the two cannot
    drift apart; and because nothing in that mask reads a prediction, they are
    fixed for the whole run.
    """

    targets = sparse_targets_per_time if merge_synchronized_slots else sparse_targets
    counts = []
    for anchor_index in range(anchor_count):
        anchor = correspondences.select_query_slot(anchor_index)
        if anchor.count == 0:
            counts.append(0)
            continue
        _, _, _, mask = targets(scene, anchor)
        counts.append(int(mask.sum().item()))
    return counts


def anchor_confidence_counts(
    scene,
    correspondences,
    anchor_count: int,
    *,
    merge_synchronized_slots: bool = False,
) -> list[int]:
    """Confidence-term sample count per anchor.

    The confidence term deliberately does *not* mask on visibility -- occluded
    samples are where the error is large, which is the signal it exists to learn
    -- so it reduces over a strictly larger set than the position term and needs
    its own weights.  Reusing the position weights here would make the combined
    objective differ from the stacked-Q one by the ratio between the two masks.

    The remaining predicates in that mask are prediction-dependent
    (``predicted_finite``, ``confidence_finite``), so this is exact whenever
    nothing goes non-finite.  When something does, the run says so loudly:
    the drop is counted by cause in ``confidence_dropped`` and warned about.
    """

    targets = sparse_targets_per_time if merge_synchronized_slots else sparse_targets
    counts = []
    for anchor_index in range(anchor_count):
        anchor = correspondences.select_query_slot(anchor_index)
        if anchor.count == 0:
            counts.append(0)
            continue
        _, _, finite, _ = targets(scene, anchor)
        counts.append(int(finite.sum().item()))
    return counts


def anchor_velocity_counts(
    scene,
    correspondences,
    anchor_count: int,
    *,
    merge_synchronized_slots: bool = False,
) -> list[int]:
    """Velocity-term sample count per anchor.

    The velocity term reduces over **pairs** of slots, not slots, so its
    denominator is neither the position term's nor the confidence term's: a
    correspondence contributes a pair only where both endpoints pass the
    visibility mask, and the ratio between that and ``mask.sum()`` varies by
    anchor.  Weighting with :func:`anchor_sample_counts` would therefore make the
    combined objective differ from the stacked-Q one, and sync's flat
    ``1/anchors`` would too -- sync gets away with it only because every anchor's
    dense field has the identical element count.

    Unlike :func:`anchor_confidence_counts` this is **exact**, not approximate.
    Every predicate in it comes from ``sparse_targets``, which reads no
    prediction, so there is no finiteness term it cannot see.

    Pairs come from the scene's own ``slot_time_indices`` and ``slot_cameras``
    rather than from arguments, like the counts above -- a caller-supplied copy
    is the drift these helpers exist to prevent.
    """

    if merge_synchronized_slots:
        # The merged pairing rule, re-derived from the scene like the per-slot
        # one: distinct times (camera 0's proven arange(T) row), no camera
        # grouping. Must stay in lockstep with sparse_tracking_loss's own
        # pairing bind, or the shares stop matching the loss they weight.
        layout = camera_major_layout(scene)
        first, second, _ = adjacent_pair_indices(
            scene.slot_time_indices.view(*layout)[0],
            None,
        )
        targets = sparse_targets_per_time
    else:
        first, second, _ = adjacent_pair_indices(
            scene.slot_time_indices.reshape(-1),
            scene.slot_cameras.reshape(-1),
        )
        targets = sparse_targets
    counts = []
    for anchor_index in range(anchor_count):
        anchor = correspondences.select_query_slot(anchor_index)
        if anchor.count == 0:
            counts.append(0)
            continue
        _, _, _, mask = targets(scene, anchor)
        counts.append(int((mask[:, first] & mask[:, second]).sum().item()))
    return counts


def weighted_anchor_total(
    result,
    *,
    position_weight: float,
    confidence_weight: float,
    sync_weight: float,
    velocity_weight: float,
) -> torch.Tensor:
    """One anchor's contribution to the combined objective.

    ``compose_tracking_loss`` is linear in its terms, so backwarding each
    anchor's weighted total in turn accumulates exactly the gradient of the sum
    -- which is the combined loss, given the position, confidence and velocity
    weights are that anchor's share of their own supervised samples (three
    different masks, hence three different counts) and the sync weight is its
    share of the anchors.

    One scope limit on that equivalence.  The sync share is one over the anchors
    that actually run, not over the count the window seated, so the objective
    reproduced is a stacked forward over the **supervising** anchors.  A declared
    anchor that supervises nothing is skipped entirely, and against the reference
    ``_evaluate`` computes over every seated anchor, its dense field would have
    contributed a sync term this does not include -- defensibly, since nothing
    here has evidence about that field, but the two objectives do differ then.

    Terms are inserted in the same order ``sparse_tracking_loss`` uses, because
    ``compose_tracking_loss`` sums in insertion order and float addition is not
    associative: with a single anchor at weight 1.0 this must reproduce that
    function's own ``total_loss`` bit for bit.
    """

    terms = {"position": result.loss}
    weights = {"position": position_weight}
    if result.sync_loss is not None:
        terms["sync"] = result.sync_loss
        weights["sync"] = sync_weight
    if result.velocity_loss is not None:
        terms["velocity"] = result.velocity_loss
        weights["velocity"] = velocity_weight
    if result.confidence_loss is not None:
        terms["confidence"] = result.confidence_loss
        weights["confidence"] = confidence_weight
    total, _ = compose_tracking_loss(terms, weights)
    return total


def accumulate_weighted(total: float | None, value, weight: float) -> float | None:
    """Running weighted sum of a reported scalar across anchors."""

    if value is None:
        return total
    contribution = float(value.detach().item()) * float(weight)
    return contribution if total is None else total + contribution


def _quantile_summary(values: torch.Tensor) -> dict[str, float]:
    """Mean and the 5/50/95 percentiles of one flat tensor."""

    quantiles = torch.tensor([0.05, 0.5, 0.95], device=values.device)
    p05, p50, p95 = torch.quantile(values, quantiles).tolist()
    return {
        "mean": float(values.mean().item()),
        "p05": float(p05),
        "p50": float(p50),
        "p95": float(p95),
    }


def confidence_stats(raw_predictions) -> dict | None:
    """Summarize the track head's confidence channel, per anchor.

    Nothing supervises it unless the confidence term is enabled: the position
    loss is a Huber on xyz, and xyz and confidence are split off the *same* final
    conv, so the channel gets a zero gradient while its trunk moves.
    ``score_joint.py`` thresholds this confidence **absolutely** to derive
    occlusion, which feeds OA and AJ, so an unsupervised mean shift is not
    harmless.  Log it so drift is attributable.

    **Why per anchor, and not pooled.**  That same scorer matches each query in
    whichever anchor fits it best, so whether anchor 1's confidence distribution
    sits where anchor 0's does is exactly the thing worth knowing.  Pooling the
    anchors averages that away.  It also removes a hard ceiling: ``torch.quantile``
    refuses inputs above ``2**24`` elements, and a pooled ``(1,Q,S,H,W)`` at the
    committed 48 observations crosses it at the *second* anchor (Q*S <= 88 at
    378x504).  A per-anchor slice is ``S*H*W`` **independent of Q**, so the cap
    binds only if ``S`` alone passed 88 observations -- well beyond what the card
    fits.  The diagnostic therefore stops capping the science at one anchor.

    At ``Q == 1`` the returned dict is exactly what the pooled version returned:
    the same four keys over the identical elements in the identical order.
    Per-anchor detail appears only when there is more than one anchor, which
    keeps ``run_summary.json`` unchanged for every single-anchor run.

    The pooled ``mean`` stays exact above ``Q == 1`` because the slices are equal
    sized.  Pooled *quantiles* are **not** recoverable from per-anchor quantiles
    and are reported as ``None`` rather than fabricated; ``torch.sort`` has no cap
    and reproduces this function's linear-interpolation convention exactly, if one
    is ever genuinely wanted.
    """

    confidence = raw_predictions.get("conf_track_multi")
    if confidence is None:
        return None
    values = confidence.detach().float()
    if values.numel() == 0:
        return None
    # The anchor axis is read off the tensor rather than assumed, so a head that
    # ever changes layout fails here instead of silently summarizing the wrong
    # axis. Every producer in this repo emits (1,Q,S,H,W).
    if values.ndim != 5 or values.shape[0] != 1:
        raise ValueError(
            "conf_track_multi must have shape (1,Q,S,H,W) for the anchor axis to "
            f"be unambiguous, got {tuple(values.shape)}"
        )

    per_anchor = [
        _quantile_summary(values[0, anchor].reshape(-1))
        for anchor in range(int(values.shape[1]))
    ]
    if len(per_anchor) == 1:
        return per_anchor[0]
    return {
        "mean": float(values.mean().item()),
        "p05": None,
        "p50": None,
        "p95": None,
        "per_anchor": per_anchor,
    }


