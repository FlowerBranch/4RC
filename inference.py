import argparse
import glob
import os
import time
from numbers import Integral

import numpy as np
import torch

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".wmv"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
TIME_INDEX_KEY = "time_index"


def collect_images(input_path):
    if os.path.isfile(input_path):
        ext = os.path.splitext(input_path)[1].lower()
        if ext in VIDEO_EXTS:
            from arc.viz.video_utils import extract_frames_from_video
            tmp_dir = f"/tmp/4rc_frames_{int(time.time() * 1000)}"
            os.makedirs(tmp_dir, exist_ok=True)
            paths = extract_frames_from_video(input_path, tmp_dir)
            return paths, True
        return [input_path], False
    if os.path.isdir(input_path):
        paths = sorted(
            p for p in glob.glob(os.path.join(input_path, "*"))
            if os.path.splitext(p)[1].lower() in IMAGE_EXTS
        )
        return paths, False
    raise ValueError(f"Input not found: {input_path}")


def validate_time_indices(time_indices, max_time_indices=None):
    if time_indices is None:
        return None

    validated = []
    for position, value in enumerate(time_indices):
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise TypeError(
                f"time index at position {position} must be an integer, got {type(value).__name__}"
            )
        value = int(value)
        if value < 0:
            raise ValueError(
                f"time index at position {position} must be non-negative, got {value}"
            )
        if max_time_indices is not None and value >= max_time_indices:
            raise ValueError(
                f"time index at position {position} must be in [0, {max_time_indices - 1}], "
                f"got {value}"
            )
        validated.append(value)
    return validated


def select_input_frames(paths, time_indices=None, *, is_video=False, max_frames=30):
    paths = list(paths)
    time_indices = validate_time_indices(time_indices)
    if time_indices is not None and len(time_indices) != len(paths):
        raise ValueError(
            "--time_indices requires one value per collected input frame before "
            f"subsampling: expected {len(paths)}, got {len(time_indices)}"
        )

    if is_video or len(paths) > max_frames:
        selected_indices = np.linspace(
            0,
            len(paths) - 1,
            max_frames,
            dtype=int,
        )
        # Refuse on "the selection is not the identity" rather than on which
        # branch fired. Dropping frames rearranges a deliberate (camera, time)
        # grid; duplicating them is worse, because repeated time values are how
        # this flag encodes synchronized observations, so a short video would
        # manufacture synchronization that the footage does not contain. Both
        # pass every downstream check -- attach_frame_metadata re-verifies 1:1
        # after subsampling -- so the run would look clean either way.
        if time_indices is not None and list(selected_indices) != list(range(len(paths))):
            raise ValueError(
                "--time_indices describes a deliberate camera/time grid, and "
                f"selecting {max_frames} of {len(paths)} input frames would "
                "silently drop or duplicate its entries: raise --max_frames to "
                f"{len(paths)}, or extract the frames to a directory and pass "
                "exactly the subset you want"
            )
        paths = [paths[index] for index in selected_indices]
        if time_indices is not None:
            time_indices = [time_indices[index] for index in selected_indices]

    return paths, time_indices


def attach_frame_metadata(imgs, track_query_idx, time_indices=None):
    time_indices = validate_time_indices(time_indices)
    if time_indices is not None and len(time_indices) != len(imgs):
        raise ValueError(
            "Every loaded image must have exactly one time index after subsampling: "
            f"loaded {len(imgs)} images but have {len(time_indices)} indices"
        )

    query_indices = [
        index if 0 <= index < len(imgs) else len(imgs) // 2
        for index in track_query_idx
    ]
    for view_idx, img in enumerate(imgs):
        img["track_query_idx"] = torch.tensor(query_indices, dtype=torch.long)
        if time_indices is not None:
            img[TIME_INDEX_KEY] = torch.tensor(
                [time_indices[view_idx]],
                dtype=torch.long,
            )
    return query_indices


def save_npz(output_dict, path):
    flat = {"n_frames": np.array(len(output_dict["preds"]))}

    for i, pred in enumerate(output_dict["preds"]):
        for k, v in pred.items():
            arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
            if isinstance(arr, np.ndarray):
                flat[f"pred_{i}_{k}"] = arr

    for i, view in enumerate(output_dict["views"]):
        for k, v in view.items():
            if k == TIME_INDEX_KEY:
                continue
            arr = v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else v
            if isinstance(arr, np.ndarray):
                flat[f"view_{i}_{k}"] = arr

    if output_dict.get("track_text_mask"):
        masks = output_dict["track_text_mask"]
        flat["track_text_mask_n"] = np.array(len(masks))
        for i, m in enumerate(masks):
            if m is not None:
                flat[f"track_text_mask_{i}"] = m

    for k in ("track_dynamic_objects_text", "track_query_img_uint8"):
        if k in output_dict and output_dict[k] is not None:
            flat[k] = np.array(output_dict[k])

    flat["refine_track_visual"] = np.array(bool(output_dict.get("refine_track_visual", False)))

    np.savez_compressed(path, **flat)
    print(f"Saved → {path}")


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Image folder, single image, or video file")
    parser.add_argument("--save", required=True, help="Output .npz path")
    parser.add_argument("--checkpoint_dir", default="Luo-Yihang/4RC")
    parser.add_argument("--track_query_idx", type=int, nargs="+", default=[-1], help="Frame index/indices for tracking query; -1 = middle frame")
    parser.add_argument(
        "--time_indices",
        type=int,
        nargs="+",
        default=None,
        help=(
            "One semantic time index per collected input frame, before any "
            "subsampling to --max_frames. Repeated values mark synchronized "
            "observations and must not encode camera identity. Supplying these "
            "makes the frame count exact: any selection that would drop or "
            "duplicate a frame is refused rather than applied."
        ),
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=30,
        help=(
            "Cap on the number of collected input frames. Above it the input is "
            "resampled to exactly this many frames, which for a video also fires "
            "below the cap and duplicates frames. Raise it to the input count to "
            "keep a full (camera, time) grid; --time_indices requires that."
        ),
    )
    parser.add_argument(
        "--temporal_patch",
        default=None,
        help=(
            "Optional train_state.pt written by train_temporal_tracking.py. "
            "Overlays the finetuned parameters recorded for its freeze mode onto "
            "the base checkpoint and runs the forward the patch trained under: "
            "its refine_iters and, for a run trained with "
            "--merge_synchronized_slots, the merged head, which runs at one "
            "camera here, so --time_indices that repeat a time are refused. A "
            "patch trained with --depth_input or --camera_input is refused: this "
            "script feeds neither input. So is one on a --checkpoint_dir other "
            "than the base it trained against, compared by a hash of its "
            "config.json and weights file; one written before the trainer "
            "stored that hash loads "
            "with a warning. Without it the time embedding stays "
            "zero-initialized and --time_indices has no effect on the output."
        ),
    )
    parser.add_argument("--refine_track_visualization", action="store_true", default=False)
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.max_frames <= 0:
        parser.error("--max_frames must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    paths, is_video = collect_images(args.input)
    try:
        paths, time_indices = select_input_frames(
            paths,
            args.time_indices,
            is_video=is_video,
            max_frames=args.max_frames,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Processing {len(paths)} frames...")

    from arc.models.arc import Arc
    from arc.dust3r.inference_multiview import inference
    from arc.dust3r.utils.image import load_images

    if args.temporal_patch:
        from arc.training.checkpoint import load_temporal_patch_model

        # The helper reads the patch header, builds the base model at the
        # patch's table size, applies its freeze, overlays it, and returns the
        # forward keywords the patch trained under. --time_indices is
        # bound-checked after the load, below, against that table: checking it
        # first would read train_state.pt a third time -- it carries the
        # optimizer state, several GB -- only to speed up an error path.
        # Every refusal of the patch, or of the base it would run on, ends at
        # the command line: the header's and the base's before the base is
        # built, the strict load's (a key set or shape the base does not
        # match) after it.
        try:
            model, forward_kwargs = load_temporal_patch_model(
                args.checkpoint_dir, args.temporal_patch, device=device
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    else:
        # Bound-check against the table size before paying for the ~1B-param
        # checkpoint load. The post-load check below still runs, because a
        # checkpoint config.json may declare a different max_time_indices.
        try:
            validate_time_indices(time_indices, max_time_indices=Arc.MAX_TIME_INDICES)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))

        model = Arc.from_pretrained(args.checkpoint_dir).to(device)
        # No patch, nothing to unroll and no head geometry to choose:
        # inference()'s defaults, which are Arc.forward's own, run the
        # released weights' single per-slot pass, today's forward exactly.
        forward_kwargs = {}
        if Arc.TIME_EMBEDDING_KEY in getattr(model, "consumed_legacy_missing_keys", frozenset()):
            print(
                "Warning: this checkpoint has no time-index embedding, so it was "
                "zero-initialized. --time_indices will not change the output. Pass "
                "--temporal_patch to load a finetuned embedding."
            )
    model = model.eval()
    imgs = load_images(paths, size=512, verbose=True, patch_size=14)

    try:
        time_indices = validate_time_indices(
            time_indices,
            max_time_indices=model.max_time_indices,
        )
        attach_frame_metadata(
            imgs,
            args.track_query_idx,
            time_indices,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    # The patch's recorded iteration count and head geometry reach Arc.forward
    # through inference(), so a K=4 patch runs its trained refiner four times
    # and a merged patch its merged head, as trained. A patch without the
    # count trained one iteration and one without the flag the per-slot head
    # (read_temporal_patch_metadata); without --temporal_patch the keywords
    # are empty and the released weights run today's forward exactly.
    output_dict, profiling = inference(
        imgs, model, device, dtype="bf16-mixed", verbose=True, profiling=True, use_center_as_anchor=False,
        **forward_kwargs,
    )
    print(f"Inference: {profiling['total_time']:.2f}s")

    for pred in output_dict["preds"]:
        for k, v in pred.items():
            if isinstance(v, torch.Tensor):
                pred[k] = v.cpu()
    for view in output_dict["views"]:
        for k, v in view.items():
            if isinstance(v, torch.Tensor):
                view[k] = v.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    output_dict["refine_track_visual"] = args.refine_track_visualization
    if args.refine_track_visualization:
        from arc.viz.motion_seg import prepare_refine_mask
        prepare_refine_mask(output_dict, device, refine_track_visual=True)

    save_npz(output_dict, args.save)


if __name__ == "__main__":
    main()
