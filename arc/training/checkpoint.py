"""Strict patch checkpoints for the temporal-tracking freeze presets.

Every refusal of a patch, or of the base a patch would run on, is a
``ValueError`` -- a patch file that cannot be read included -- or an
``OSError`` when the base's files cannot be found or read, so a script can
report it at its command line.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
from huggingface_hub import constants as hub_constants
from huggingface_hub import snapshot_download

from arc.models.arc import Arc


def base_weights_identity(checkpoint_dir) -> str:
    """What a resume and the patch loader compare ``--checkpoint_dir`` by: the
    bytes the model load reads.

    ``sha256:<hex>`` over the config file, when present, and the weights file,
    each framed by its name and size. A fine-tuned base keeps the released
    file's header -- the same tensors, shapes and offsets -- so only the values
    tell two bases apart, and a path would refuse a moved copy while missing
    weights re-staged in place. A Hub id is hashed the same way, over the files
    it resolves to in the local Hub cache (downloaded first if missing, as the
    load would download them), so a Hub id and a directory staged from it
    compare equal. Raises ``FileNotFoundError`` when no weights file is found,
    and ``OSError`` when one cannot be read.
    """

    directory = Path(checkpoint_dir)
    # The Hub mixin's own names for what its load reads: the config file, when
    # present, and from a directory only the single safetensors file.
    weights_names = [hub_constants.SAFETENSORS_SINGLE_FILE]
    if not directory.is_dir():
        # A Hub id, resolved as the mixin's load resolves it: one revision's
        # snapshot, the config only when the repo has one, and the pickled
        # weights only when the repo has no safetensors file -- the fallback
        # the mixin applies to a Hub id and never to a directory.
        weights_names.append(hub_constants.PYTORCH_WEIGHTS_NAME)
        try:
            directory = Path(
                snapshot_download(
                    str(checkpoint_dir),
                    allow_patterns=[
                        hub_constants.CONFIG_NAME,
                        hub_constants.SAFETENSORS_SINGLE_FILE,
                    ],
                )
            )
            if not (directory / hub_constants.SAFETENSORS_SINGLE_FILE).is_file():
                directory = Path(
                    snapshot_download(
                        str(checkpoint_dir),
                        allow_patterns=[hub_constants.PYTORCH_WEIGHTS_NAME],
                    )
                )
        except Exception as error:
            # Whatever the Hub client raises -- a validation, HTTP, offline or
            # transport error, whose classes differ between huggingface_hub
            # versions -- the id resolves to no files to hash.
            raise FileNotFoundError(
                f"--checkpoint_dir {checkpoint_dir} is not a directory, and the "
                f"Hub cannot resolve it as a model id: {error}"
            ) from error
    weights = next(
        (directory / name for name in weights_names if (directory / name).is_file()),
        None,
    )
    if weights is None:
        raise FileNotFoundError(
            f"--checkpoint_dir {checkpoint_dir} holds no "
            f"{' or '.join(weights_names)}, the weights file the model load reads"
        )
    digest = hashlib.sha256()
    for path in (directory / hub_constants.CONFIG_NAME, weights):
        if not path.is_file():
            continue
        digest.update(f"{path.name}\0{path.stat().st_size}\0".encode())
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 24), b""):
                digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _trainable_parameters(model) -> dict[str, torch.nn.Parameter]:
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def _parse_payload(path: str | Path) -> tuple[str, int, bool, str | None, dict]:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        # A pure read, so whatever torch raises means the file cannot be read
        # as a patch: a missing or unreadable file (OSError), an empty one
        # (EOFError), a damaged zip (RuntimeError, EINVAL), a non-zip file or a
        # corrupted record under the weights-only unpickler (UnpicklingError,
        # KeyError, IndexError, TypeError, AssertionError, struct.error). None
        # of them names the file or what it was read as.
        raise ValueError(
            f"{path} cannot be read as a temporal-tracking patch: "
            f"{type(error).__name__}: {error}"
        ) from error
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("freeze_mode"), str)
        or not isinstance(payload.get("state_dict"), dict)
    ):
        raise ValueError(
            "Not a temporal-tracking patch checkpoint. Patches written before "
            "the freeze_mode field also predate the motion-decoder gradient "
            "fix and are not worth loading; train a new one with "
            "train_temporal_tracking.py."
        )
    # A patch without the iteration count trained exactly one iteration -- one
    # written before the field existed because the unrolled loop did not
    # exist either, and one from the retired one-scene driver's saver, which
    # recorded no count, because that driver never refined. So absence IS 1,
    # not unknown, and archived patches keep loading. A stored None reads as
    # absent.
    refine_iters = payload.get("refine_iters")
    if refine_iters is None:
        refine_iters = 1
    elif isinstance(refine_iters, bool) or not isinstance(refine_iters, int):
        raise ValueError(
            "Patch refine_iters must be an integer or absent, got "
            f"{refine_iters!r}"
        )
    elif refine_iters < 1:
        raise ValueError(
            f"Patch refine_iters must be at least 1, got {refine_iters}"
        )
    # Unlike the flags read_temporal_patch_metadata derives from the key set
    # alone, the count and the key set CAN disagree. The refiner trains
    # exactly when the run unrolled more than one iteration (the trainer
    # passes refine=args.refine_iters > 1), so a trained refiner with no
    # count would run at one iteration, where the refiner never executes,
    # and a count with no refiner would unroll K identical passes of a
    # zero-term refiner (field_embed and read_proj are zero-init): K times
    # the cost for the K=1 output, under a record claiming a refinement that
    # never trained. Checked here, where the key set is already in hand,
    # so the loader -- the trainer's --resume and every test load -- refuses
    # it as well as the metadata reader. No in-repo writer produces the
    # disagreement: the trainer, the only one, records the count beside the
    # tensors from the same args.refine_iters its freeze reads. This refuses
    # hand-edited and foreign payloads, which is how a test manufactures one.
    refine = Arc.REFINER_KEY in payload["state_dict"]
    if refine != (refine_iters > 1):
        raise ValueError(
            f"This patch reads refine_iters={refine_iters} (an absent field "
            f"reads as 1) but {'carries' if refine else 'lacks'} the track "
            f"refiner's tensors ({Arc.REFINER_KEY}); the two cannot both be true "
            "of one trained run, so it cannot be run as trained"
        )
    # The head geometry is the one trained choice neither the key set nor a
    # top-level field shows: the merged head adds no parameters, so a merged
    # run's tensors match a per-slot run's name for name, and the trainer
    # records the flag only in its resume settings (_checkpoint_settings).
    # Absence resolves as the resume path resolves it
    # (_RESUME_SETTINGS_ABSENT_DEFAULTS): a payload without the key, or without
    # settings at all like the retired one-scene saver's, predates the flag and
    # could only have trained the per-slot head. A stored settings of None
    # reads as absent, as resume reads it. A stored flag must be a bool, the
    # only type the trainer writes: anything else is a hand-edited or foreign
    # payload, and coercing it would guess (bool("false") is True). A stored
    # None is refused rather than read as absent: the key is present, so
    # resume compares it, and None matches neither setting.
    settings = payload.get("settings")
    if settings is None:
        settings = {}
    elif not isinstance(settings, dict):
        raise ValueError(
            "Patch settings must be a dict or absent, got "
            f"{type(settings).__name__}"
        )
    merge_synchronized_slots = settings.get("merge_synchronized_slots", False)
    if not isinstance(merge_synchronized_slots, bool):
        raise ValueError(
            "Patch settings merge_synchronized_slots must be a bool or absent, "
            f"got {merge_synchronized_slots!r}"
        )
    # The base the run trained against, as base_weights_identity hashed it.
    # Unlike the flag above its absence has no one reading -- any base was
    # loadable before the trainer stored it -- so absent stays None, and a
    # stored None, which no trainer run writes (main sets it before the load),
    # reads as absent like a stored settings of None. Anything else is a
    # hand-edited or foreign payload.
    base_weights = settings.get("base_weights")
    if base_weights is not None and not isinstance(base_weights, str):
        raise ValueError(
            "Patch settings base_weights must be a string or absent, got "
            f"{base_weights!r}"
        )
    return (
        payload["freeze_mode"],
        refine_iters,
        merge_synchronized_slots,
        base_weights,
        payload["state_dict"],
    )


def read_temporal_patch_metadata(path: str | Path) -> dict:
    """Freeze mode, embedding table size, geometry flags and the refinement
    arm, without a model.

    ``max_time_indices`` is derived from the stored embedding tensor's row
    count rather than a separate field, so it cannot disagree with the
    weights; it is ``None`` when the patch carries no embedding.
    ``depth_input`` and ``camera_input`` are derived from the stored key set
    the same way: a geometry-arm patch carries its injection tensors because
    the saver keys off ``requires_grad``, a pre-flag or control patch simply
    lacks the keys and reads ``False``, and neither can disagree with the
    weights. A loader must pass both into ``set_freeze`` before loading, or
    the injection tensors surface as unexpected keys.

    ``refine`` is derived from the key set the same way -- the refiner's
    tensors are in the patch exactly when ``set_freeze(refine=True)`` trained
    them -- and ``refine_iters`` is the recorded iteration count, 1 when the
    field is absent: a patch without it trained one iteration, whether
    written before the field existed or by the retired one-scene driver,
    which never refined. Unlike the pairs above these two CAN disagree, since one is a
    key set and the other a stored number; ``_parse_payload`` refuses the
    disagreement with a ``ValueError`` before either caller sees the values.
    A loader passes ``refine`` into ``set_freeze`` and ``refine_iters`` into
    the forward.

    ``merge_synchronized_slots`` is one of the two values read from the
    trainer's stored settings rather than the key set or a top-level field: the
    merged head adds no parameters, so the weights cannot show it, and the
    trainer records it nowhere else. It is ``False`` when absent, since a
    payload without it predates the flag and trained the per-slot head. A
    loader passes it into the forward beside ``refine_iters``.

    ``base_weights`` is the other: the identity of the base the run trained
    against, as ``base_weights_identity`` hashed it, or ``None`` for a patch
    written before the trainer stored it. A loader compares it against the
    base it is about to build.
    """

    (
        freeze_mode,
        refine_iters,
        merge_synchronized_slots,
        base_weights,
        state_dict,
    ) = _parse_payload(path)
    embedding = state_dict.get(Arc.TIME_EMBEDDING_KEY)
    return {
        "freeze_mode": freeze_mode,
        "max_time_indices": (
            None
            if not isinstance(embedding, torch.Tensor)
            else int(embedding.shape[0])
        ),
        "depth_input": Arc.DEPTH_EMBED_KEY in state_dict,
        "camera_input": Arc.CAMERA_PROJ_KEY in state_dict,
        "refine": Arc.REFINER_KEY in state_dict,
        "refine_iters": refine_iters,
        "merge_synchronized_slots": merge_synchronized_slots,
        "base_weights": base_weights,
    }


def load_temporal_tracking_checkpoint(model, path: str | Path) -> None:
    """Strictly overlay a saved temporal-tracking patch onto a base Arc model."""

    # The iteration count and the head geometry are the caller's to act on
    # (load_temporal_patch_model hands both to the forward; the trainer's
    # resume refuses a changed one before reaching here). _parse_payload has
    # already refused a count that disagrees with the stored key set; the
    # exact key match below refuses a refiner that disagrees with the MODEL's
    # freeze, as unexpected or missing tensors.
    freeze_mode, _, _, _, state_dict = _parse_payload(path)
    if getattr(model, "freeze", None) != freeze_mode:
        raise ValueError(
            f"This patch was trained under freeze mode '{freeze_mode}'; call "
            f"model.set_freeze('{freeze_mode}') before loading it "
            f"(model.freeze is {getattr(model, 'freeze', None)!r})"
        )

    parameters = _trainable_parameters(model)
    missing = set(parameters) - set(state_dict)
    unexpected = set(state_dict) - set(parameters)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing keys: {sorted(missing)}")
        if unexpected:
            details.append(f"unexpected keys: {sorted(unexpected)}")
        raise ValueError(
            "Incompatible temporal-tracking patch; " + "; ".join(details)
        )

    with torch.no_grad():
        for name, parameter in parameters.items():
            value = state_dict[name]
            if not isinstance(value, torch.Tensor):
                raise ValueError(
                    f"Temporal-tracking checkpoint value '{name}' is not a tensor"
                )
            if value.shape != parameter.shape:
                raise ValueError(
                    f"Temporal-tracking checkpoint shape mismatch for '{name}': "
                    f"{tuple(value.shape)} versus {tuple(parameter.shape)}"
                )
            parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))


def load_temporal_patch_model(checkpoint_dir, path: str | Path, *, device):
    """Build the base model a patch trained on, overlay the patch, and return
    the forward keywords that run it as trained.

    The one patch loader inference.py and eval/track/launch.py share. The
    patch header fixes everything the strict load and the forward need: the
    time table's row count the model is constructed with; the freeze mode and
    refiner flag set_freeze applies before the load; and the two forward
    keywords no weight can carry, the unroll count and the head geometry (the
    merged head adds no parameters). Both callers feed frames
    with neither depth maps nor camera vectors, and the encoder skips a
    missing injection silently, so a patch trained with --depth_input or
    --camera_input is refused here, before the base model is built.

    The patch holds only the trained tensors, so it runs as trained only on
    the base it trained against. A patch that records that base's identity is
    refused on any other ``checkpoint_dir``, compared by
    ``base_weights_identity`` -- the bytes, so a moved copy or the Hub id it
    was staged from loads -- before the base model is built. One written
    before the trainer stored it loads with a warning: nothing can say which
    base it trained against.

    Returns ``(model, forward_kwargs)``, where ``forward_kwargs`` is exactly
    ``{"refine_iters": ..., "merge_synchronized_slots": ...}``.
    """

    # The header first: it names the freeze mode the loader will demand back
    # and, via the stored embedding shape, the table size the model must be
    # constructed with.
    metadata = read_temporal_patch_metadata(path)
    geometry = [
        f"--{flag}" for flag in ("depth_input", "camera_input") if metadata[flag]
    ]
    if geometry:
        raise ValueError(
            f"{path} was trained with {' and '.join(geometry)}, but this script "
            "feeds no depth maps or camera vectors and the encoder skips a "
            "missing injection silently, so the patch cannot run as trained here"
        )
    # set_freeze would refuse an unknown mode too, but only after the base is
    # built: a mode retired since the patch was written, or a damaged header.
    if metadata["freeze_mode"] not in Arc.FREEZE_MODES:
        raise ValueError(
            f"{path} was trained under freeze mode {metadata['freeze_mode']!r}, "
            f"which this code does not know (it knows {sorted(Arc.FREEZE_MODES)}): "
            "one retired since the patch was written, or a damaged patch. Run it "
            "on the commit that wrote it"
        )
    # After the header-only refusal above: the hash reads the whole weights
    # file, a few seconds for the released 6 GB, which the load below then
    # reads back from the page cache.
    if metadata["base_weights"] is None:
        print(
            f"WARNING {path} predates storing the base weights it trained "
            f"against, so whether {checkpoint_dir} holds them cannot be checked",
            file=sys.stderr,
        )
    else:
        loading = base_weights_identity(checkpoint_dir)
        if loading != metadata["base_weights"]:
            raise ValueError(
                f"{path} was trained against base weights "
                f"{metadata['base_weights']}, but {checkpoint_dir} holds "
                f"{loading} (a hash of its config.json and weights file). The "
                "patch carries only the trained tensors, so on another base it "
                "does not run as trained; pass the base it trained against"
            )
    construction = (
        {}
        if metadata["max_time_indices"] is None
        else {"max_time_indices": metadata["max_time_indices"]}
    )
    model = Arc.from_pretrained(checkpoint_dir, **construction).to(device)
    # set_freeze before the load, to the mode recorded in the patch: the
    # loader requires the match and keys the expected parameter set off
    # requires_grad. The refiner flag comes with it: a patch trained at
    # --refine_iters > 1 carries the refiner's tensors, which would surface
    # as unexpected keys under a frozen refiner. The geometry flags stay at
    # their False default; the refusal above guarantees the patch carries
    # no injection tensor.
    model.set_freeze(
        metadata["freeze_mode"],
        refine=metadata["refine"],
    )
    load_temporal_tracking_checkpoint(model, path)
    refine_note = (
        ""
        if metadata["refine_iters"] == 1
        else f", refine_iters {metadata['refine_iters']}"
    )
    merge_note = (
        ", merged synchronized slots" if metadata["merge_synchronized_slots"] else ""
    )
    print(
        f"Loaded temporal-tracking patch: {path} "
        f"(freeze mode {metadata['freeze_mode']}"
        f"{refine_note}{merge_note})"
    )
    return model, {
        "refine_iters": metadata["refine_iters"],
        "merge_synchronized_slots": metadata["merge_synchronized_slots"],
    }
