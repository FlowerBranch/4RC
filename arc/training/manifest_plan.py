"""Turn one MVTracker manifest record into a concrete 4RC window selection.

This is the replay's decision layer and nothing else: it reads a record, decides
which cameras and which frames that step should use, and returns a plan.  It
loads no scene, imports no torch and touches no filesystem beyond the
manifest itself, which is what lets the whole of it be tested on CPU against
hand-written records -- and what keeps it independent of the still-open question
of whether scenes arrive from the live dataset or through the dumper.

Three properties of the schema shape the code, all of them documented in
``sample_manifest``:

* ``track_indices`` **may repeat**, deliberately -- the loader draws from a
  "dynamic" and a "very dynamic" pool, the second a subset of the first.  A
  repeat is a second independent column with its own query timestep.  No step
  reads the draw (every step supervises the scene's whole eligible pool), but
  the plan carries it positionally, duplicates intact, so the plan report's
  ``recorded_tracks_per_step`` and ``duplicate_track_ids`` count it as recorded.
* ``data_root`` is per **row**, not per run.  A run's static-pretraining epoch
  draws from four other datasets, and those rows are perfectly replayable rows
  that this trainer simply does not want; only a *null* ``data_root`` is
  unreplayable by construction.  The two are counted separately, because a
  legitimate static epoch is hundreds of rows and would trip any threshold set
  for genuine corruption.
* ``scene_transform`` moves the labels, not the pixels, and a replay that skips
  it trains on different geometry.  It is carried through verbatim rather than
  interpreted here.

The frame window is ``frame_start + stride*k``: a fixed stride, so embedding row
``k`` always means the same interval, and offset 0, because the alternative was
measured to halve per-step supervision: query times cluster hard at t=0, so an
odd offset drops from about 81% of queries anchorable to about 16%.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, fields
from typing import Any, Iterable, Sequence

# Which bound decided T. Reported per step rather than inferred, because the
# three have very different meanings: `budget` is the memory ceiling, `rows` is
# the embedding table, and `window` means the manifest handed us a shorter clip
# than the budget would have allowed.
BOUND_BUDGET = "budget"
BOUND_EMBEDDING_ROWS = "embedding_rows"
BOUND_WINDOW = "window"

# Why a record produced no step. Kept as constants so the counters, the messages
# and the tests all name the same thing.
SKIP_UNREPLAYABLE = "unreplayable"
SKIP_EXCLUDED_DATA_ROOT = "excluded_data_root"
SKIP_TOO_FEW_VIEWS = "too_few_views"
SKIP_WINDOW_TOO_SHORT = "window_too_short"

# Only this one means the manifest is damaged; the rest are policy or geometry.
THRESHOLD_SKIP_CAUSES = frozenset({SKIP_UNREPLAYABLE})


@dataclass(frozen=True)
class StepPlan:
    """One replayable training step, fully decided."""

    step: int
    seq_name: str
    data_root: str
    cameras: tuple[int, ...]
    times: tuple[int, ...]
    frame_start: int
    seq_len: int
    stride: int
    time_bound: str
    track_indices: tuple[int, ...]
    scene_transform: dict | None
    depth_type: str | None
    # The drawing pool's size, so a replay can prove it opened the same pool
    # rather than assuming it. Deliberately has no default: ``None`` is a real
    # answer -- a held-out plan was never drawn from a manifest and has no
    # recorded pool -- and it should be given on purpose, not inherited by a
    # caller that forgot the field exists.
    real_len: int | None
    sample_index: int | None = None
    augmented: bool | None = None

    @property
    def observation_count(self) -> int:
        return len(self.cameras) * len(self.times)

    @property
    def duplicate_track_count(self) -> int:
        """How many ``track_indices`` entries repeat an earlier one.

        Non-zero is normal and expected. It describes the recorded draw only:
        no step reads ``track_indices``.
        """

        return len(self.track_indices) - len(set(self.track_indices))


@dataclass(frozen=True)
class Skipped:
    """A record that produced no step, and why."""

    step: int | None
    seq_name: str | None
    cause: str
    detail: str

    @property
    def counts_toward_threshold(self) -> bool:
        return self.cause in THRESHOLD_SKIP_CAUSES


@dataclass
class PlanTally:
    """Aggregate outcome of walking a manifest."""

    planned: list[StepPlan] = field(default_factory=list)
    skipped: list[Skipped] = field(default_factory=list)

    @property
    def skip_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for entry in self.skipped:
            counts[entry.cause] = counts.get(entry.cause, 0) + 1
        return counts

    @property
    def threshold_skip_count(self) -> int:
        return sum(1 for entry in self.skipped if entry.counts_toward_threshold)

    @property
    def considered(self) -> int:
        """Rows that were candidates for the threshold.

        Deliberate exclusions are not failures, so they leave the denominator as
        well as the numerator -- otherwise excluding a large static-pretraining
        epoch would push the unreplayable *fraction* down and hide real damage.
        """

        deliberate = sum(
            1 for entry in self.skipped if entry.cause == SKIP_EXCLUDED_DATA_ROOT
        )
        return len(self.planned) + len(self.skipped) - deliberate

    @property
    def threshold_skip_fraction(self) -> float:
        return 0.0 if self.considered == 0 else self.threshold_skip_count / self.considered


class ManifestPlanError(ValueError):
    """The manifest cannot be replayed at all, as opposed to one bad row."""


def require_cameras(
    seq_name: str,
    available_camera_ids: Sequence[int],
    requested: Sequence[int],
) -> tuple[int, ...]:
    """Check requested camera ids against what the scene actually has.

    Membership is checked against ids the caller supplies rather than by catching
    a loader exception: the loader raises ``ValueError`` for non-increasing
    times, a bad anchor and a bad upscaling factor too, and a wrapper that
    reported all of those as a camera problem would send the reader hunting in
    the wrong place.

    ``available_camera_ids`` is injected so this stays testable without a scene
    and works unchanged whichever source ends up providing scenes.
    """

    available = list(dict.fromkeys(int(value) for value in available_camera_ids))
    requested = tuple(int(value) for value in requested)
    missing = [camera for camera in requested if camera not in available]
    if missing:
        raise ManifestPlanError(
            f"scene {seq_name!r} does not have camera(s) {missing}; it has "
            f"{available}. The manifest names original camera ids, and a dump "
            "resolves them through its own view_ids -- never substitute or drop "
            "a camera, because the replay would then train on a different rig."
        )
    return requested


def select_times(
    *,
    frame_start: int,
    seq_len: int,
    view_count: int,
    budget: int,
    stride: int,
    max_time_indices: int,
) -> tuple[tuple[int, ...], str]:
    """The frames this step trains on, and which bound decided how many.

    ``T`` is the smallest of what the observation budget allows at this camera
    count, what the embedding table can index, and what the window physically
    holds.  Times are ``frame_start + stride*k`` -- a *fixed* stride, so row
    ``k`` means the same interval on every step, which is the whole reason the
    embedding can mean anything at all.

    Returns ``(times, bound)`` and never an empty selection; a window too short
    for even one frame is the caller's to reject.
    """

    if stride < 1:
        raise ValueError(f"stride must be at least 1, got {stride}")
    if view_count < 1:
        raise ValueError(f"view_count must be at least 1, got {view_count}")
    if seq_len < 1:
        raise ValueError(f"seq_len must be at least 1, got {seq_len}")

    from_budget = budget // view_count
    from_window = 1 + (seq_len - 1) // stride
    candidates = (
        (from_budget, BOUND_BUDGET),
        (max_time_indices, BOUND_EMBEDDING_ROWS),
        (from_window, BOUND_WINDOW),
    )
    count, bound = min(candidates, key=lambda pair: (pair[0], _bound_rank(pair[1])))
    if count < 1:
        raise ValueError(
            f"no frames fit: budget {budget} at {view_count} views, "
            f"max_time_indices {max_time_indices}, window {seq_len} at stride {stride}"
        )
    times = tuple(frame_start + stride * k for k in range(count))
    return times, bound


def _bound_rank(bound: str) -> int:
    """Tie-break order when two bounds give the same T.

    Deterministic rather than dict-order, and ordered by how actionable the
    answer is: the budget is a flag the operator sets, the table is a model
    constant, and the window is the manifest's own.
    """

    return {BOUND_BUDGET: 0, BOUND_EMBEDDING_ROWS: 1, BOUND_WINDOW: 2}[bound]


def _integer(value) -> int:
    """A schema integer: a JSON integer, or a float holding a whole number (as
    another writer may emit 3.0).

    Strict where ``int()`` is not: it would turn a bool, a numeric string or a
    fraction into some integer without a word (True as 1, "3" as 3, 2.5 as 2),
    and raise OverflowError, which names nothing, on an infinity.
    """

    if type(value) is int:
        return value
    if type(value) is float and value.is_integer():
        return int(value)
    raise ValueError(f"{value!r} is not an integer")


def _integers(value) -> tuple[int, ...]:
    """A schema list of integer ids, positional, duplicates intact.

    A list only: a string would iterate as digits ("0123" as cameras 0, 1, 2,
    3). The writer's own form, all JSON integers, is taken as it is.
    """

    if type(value) is not list:
        raise TypeError(f"{type(value).__name__} is not a list")
    if all(type(item) is int for item in value):
        return tuple(value)
    return tuple(_integer(item) for item in value)


def _name(value) -> str:
    """A schema string that names something: non-empty text."""

    if type(value) is not str or not value:
        raise ValueError(f"{value!r} is not a non-empty string")
    return value


# The schema's world similarity: what the provider's apply_recorded_scene_transform
# reads, rotations applied x then y.
SCENE_TRANSFORM_KEYS = frozenset({"scale", "rot_x_deg", "rot_y_deg"})
# The recorded scales a step can use. MVTracker draws U(0.8, 1.5), far inside;
# toward the ends the provider's float32 geometry overflows -- a huge scale
# times depth, or the reciprocal of a tiny one -- and the step would raise.
SCENE_SCALE_RANGE = (1e-3, 1e3)


def _scene_transform(value):
    """A schema scene transform: null, or a dict of finite numbers under
    ``SCENE_TRANSFORM_KEYS``, its scale within ``SCENE_SCALE_RANGE``.

    The provider applies it when the step loads its scene, where a malformed
    one -- a string, a key it would not read, a scale of "x", 0 or 1e-320 --
    would end the run at that step, and at the same step on every resume.
    """

    if value is None:
        return None
    if type(value) is not dict or not set(value) <= SCENE_TRANSFORM_KEYS:
        raise ValueError(f"{value!r} is not a scene transform")
    for key, number in value.items():
        if type(number) not in (int, float) or not math.isfinite(number):
            raise ValueError(f"{key} {number!r} is not a finite number")
    low, high = SCENE_SCALE_RANGE
    if not low <= value.get("scale", 1.0) <= high:
        raise ValueError(f"scale {value['scale']!r} is outside [{low:g}, {high:g}]")
    return value


def _record_field(record, key: str, read, expected: str, *, where: str):
    """``read(record[key])``, or a ManifestPlanError naming the row and the field.

    A manifest written to the schema never trips this; a hand-edited or
    foreign one would otherwise end the plan in a KeyError, TypeError or
    OverflowError that names neither, or plan a value it never held.
    """

    where = f"{where}: manifest field {key!r}"
    if key not in record:
        raise ManifestPlanError(f"{where} is missing")
    try:
        return read(record[key])
    except (TypeError, ValueError, OverflowError) as error:
        # OverflowError: math.isfinite of an integer past a float's range.
        raise ManifestPlanError(
            f"{where} is not {expected}, got {record[key]!r:.80}"
        ) from error


def plan_record(
    record: dict[str, Any],
    *,
    available_cameras=None,
    budget: int = 40,
    stride: int = 2,
    max_time_indices: int = 32,
    min_views: int = 2,
    excluded_data_roots: Iterable[str] = (),
) -> StepPlan | Skipped:
    """Decide one step from one manifest record, or say why there is none.

    ``available_cameras`` is either a mapping from scene name to camera ids or a
    callable taking the scene name; ``None`` skips the camera check, which is
    what ``--plan_only`` does when no scene source is configured yet.
    """

    seq_name = record.get("seq_name")
    # The row as a refusal names it, whatever its fields hold.
    where = f"step {record.get('step')!r} (scene {seq_name!r})"
    # Every row carries its step, the skipped ones included: it is how the plan
    # report, the skip records and --sampler_from_manifest name the row.
    step = _record_field(record, "step", _integer, "an integer", where=where)
    data_root = record.get("data_root")

    # A null data_root is the schema's marker for a row carrying no provenance at
    # all: sample_index, views, frame_start and track_indices are null with it,
    # so there is nothing to replay. Distinct from a row this trainer merely does
    # not want, which is why the two get separate counters.
    if data_root is None:
        return Skipped(
            step=step,
            seq_name=seq_name,
            cause=SKIP_UNREPLAYABLE,
            detail=(
                "data_root is null, so the row carries no provenance stamp and "
                "its loader observations are null with it"
            ),
        )
    data_root = _record_field(
        record, "data_root", _name, "a non-empty string or null", where=where
    )
    if data_root in {str(value) for value in excluded_data_roots}:
        return Skipped(
            step=step,
            seq_name=seq_name,
            cause=SKIP_EXCLUDED_DATA_ROOT,
            detail=f"data_root {data_root!r} is excluded by configuration",
        )
    # The scene the step loads, so a row with provenance must name one: an
    # absent name would otherwise plan the scene "None".
    seq_name = _record_field(
        record, "seq_name", _name, "a non-empty string", where=where
    )

    views = _record_field(
        record, "views", _integers, "a list of camera ids", where=where
    )
    if len(views) < min_views:
        return Skipped(
            step=step,
            seq_name=seq_name,
            cause=SKIP_TOO_FEW_VIEWS,
            detail=(
                f"{len(views)} view(s), need at least {min_views}: a window with "
                "fewer has no synchronized cross-view pair, which is the only "
                "thing the time index can be learned from"
            ),
        )

    if available_cameras is not None:
        ids = (
            available_cameras(seq_name)
            if callable(available_cameras)
            else available_cameras[seq_name]
        )
        require_cameras(seq_name, ids, views)

    frame_start = _record_field(
        record, "frame_start", _integer, "an integer", where=where
    )
    seq_len = _record_field(record, "seq_len", _integer, "an integer", where=where)
    if seq_len < 1:
        return Skipped(
            step=step,
            seq_name=seq_name,
            cause=SKIP_WINDOW_TOO_SHORT,
            detail=f"seq_len {seq_len} holds no frames",
        )
    # A row wider than the budget seats no time at all. The budget is the
    # operator's flag, not damage in the row, so the replay is refused by name
    # -- as the sampled pool refuses a view count above it -- rather than
    # skipped, which would quietly train without the manifest's widest steps.
    # Last before select_times, which raised a bare ValueError here: every row
    # an earlier check skips or refuses keeps that outcome.
    if len(views) > budget:
        raise ManifestPlanError(
            f"step {step} (scene {seq_name!r}) carries {len(views)} views, more "
            f"than --observation_budget {budget} can seat at one time each; raise "
            "the budget to at least the manifest's widest row"
        )

    times, bound = select_times(
        frame_start=frame_start,
        seq_len=seq_len,
        view_count=len(views),
        budget=budget,
        stride=stride,
        max_time_indices=max_time_indices,
    )

    # Positional, order-preserving, duplicates intact, so the plan report counts
    # the draw as recorded. No step reads it; see the module docstring.
    track_indices = _record_field(
        record, "track_indices", _integers, "a list of track ids", where=where
    )

    return StepPlan(
        step=step,
        seq_name=seq_name,
        data_root=data_root,
        cameras=views,
        times=times,
        frame_start=frame_start,
        seq_len=seq_len,
        stride=stride,
        time_bound=bound,
        track_indices=track_indices,
        # Absent reads as null, as it always did; present, it is checked here
        # rather than where a step loads the scene.
        scene_transform=(
            None
            if record.get("scene_transform") is None
            else _record_field(
                record,
                "scene_transform",
                _scene_transform,
                "null or a {scale, rot_x_deg, rot_y_deg} dict of finite numbers "
                "with a scale in [0.001, 1000]",
                where=where,
            )
        ),
        depth_type=record.get("depth_type"),
        # Carried so the provider can check the pool it opens against the pool
        # this row was drawn from. Read with `.get`: it is in the schema, but a
        # row that omits it should plan and skip the check, not fail to plan.
        real_len=(
            None
            if record.get("real_len") is None
            else _record_field(
                record, "real_len", _integer, "an integer or null", where=where
            )
        ),
        sample_index=record.get("sample_index"),
        augmented=record.get("augmented"),
    )


def plan_manifest(records: Iterable[dict[str, Any]], **kwargs) -> PlanTally:
    """Walk a manifest in file order, planning every record it can."""

    tally = PlanTally()
    for record in records:
        outcome = plan_record(record, **kwargs)
        if isinstance(outcome, StepPlan):
            tally.planned.append(outcome)
        else:
            tally.skipped.append(outcome)
    return tally


def plan_identity(plans: Sequence[StepPlan]) -> dict[str, Any]:
    """What a resume compares a replayed manifest by: the steps it plans.

    ``{"planned": N, "sha256": <hex>}`` over the N planned steps in order, each
    as the canonical JSON of every field the planner set -- what
    ``plans[step % len(plans)]`` hands a step. So the manifest's path, its
    lines' formatting, rows the planner skips and row fields no plan carries
    change nothing, while an edited, inserted, removed or reordered planned
    row, or a planner that plans the same rows differently, changes it. Plain
    str and int, so it round-trips through ``torch.load(weights_only=True)``
    and compares with ``==``.
    """

    digest = hashlib.sha256()
    for plan in plans:
        # Field by field rather than dataclasses.asdict, which deep-copies all
        # ~2048 recorded track ids of every plan: the same JSON, about eight
        # times faster on a 200k-row manifest.
        values = {item.name: getattr(plan, item.name) for item in fields(plan)}
        line = json.dumps(values, sort_keys=True, separators=(",", ":"))
        digest.update((line + "\n").encode("utf-8"))
    return {"planned": len(plans), "sha256": digest.hexdigest()}
