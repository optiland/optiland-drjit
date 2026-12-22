"""In-trace path signatures and detector path filters.

A ray's signature is the ordered list of its reflections and scatters, coded as
in :mod:`optiland.nonsequential.signatures`. The codes are packed into as few
64-bit words as possible: every word is a loop variable, and eight events in a
typical lens fit into one.

Signatures exist only in a trace that needs them: :func:`plan_paths` returns
None for all others, and :attr:`~optiland_drjit.kernel.RayState.path` is then
None too. Optiland versions without path support never get past that point, so
this module imports the core ``paths`` module only inside :func:`plan_paths`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import drjit as dr
import numpy as np

from optiland_drjit.device import to_float, to_numpy

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence
    from types import ModuleType

    from optiland.nonsequential.ir.path_filter_ir import PathFilterIR
    from optiland.nonsequential.ir.scene_ir import SceneIR, SensorIR

_WORD_BITS = 64
_TYPE_BITS = 2


class PathEvent(IntEnum):
    """Event types, equal to ``optiland.nonsequential.signatures.EventType``."""

    FRESNEL_R = 0
    SCATTER_R = 1
    SCATTER_T = 2
    MIRROR_R = 3


_NO_EVENT = len(PathEvent)
_REFLECTIONS = (PathEvent.FRESNEL_R, PathEvent.MIRROR_R)
_SCATTERS = (PathEvent.SCATTER_R, PathEvent.SCATTER_T)
_LEAVES = frozenset(
    {"ghost_order", "reflected_at", "scattered_at", "hit", "overflowed", "exact"}
)
_COMBINATORS = {"not": 1, "and": 2, "or": 2}


def unknown_filter_ops(node: PathFilterIR) -> Iterator[str]:
    """Yield the operations of a filter that this module cannot evaluate."""
    op = getattr(node, "op", None)
    if op not in _LEAVES and op not in _COMBINATORS:
        yield repr(op)
        return
    for operand in node.operands:
        yield from unknown_filter_ops(operand)


def has_path_filters(ir: SceneIR) -> bool:
    """Whether any detector has a path filter; sensors have none before IR v5."""
    return any(getattr(s, "path_filter", None) is not None for s in ir.sensors)


@dataclass
class PathState:
    """The signature of each ray, as part of the loop state.

    Attributes:
        words: Packed event codes, oldest event in the lowest bits.
        length: Number of events; one more than the maximum if some were lost.
        touched: One bit per ``hit()`` target that the ray has reached. None if
            no filter needs it.
        event: :class:`PathEvent` of the current interaction. None between
            bounces, so it is not a loop variable.
    """

    words: list[Any]
    length: Any
    touched: Any = None
    event: Any = None

    def mark(self, event: PathEvent, mask: Any) -> None:
        """Declare the event of the current interaction, replacing an earlier one."""
        self.event = dr.select(mask, int(event), self.event)


@dataclass(frozen=True)
class DetectorPlane:
    """Detectors that see the same rays.

    Attributes:
        members: Detector indices; only the first is tested for intersection.
        absorb: Whether rays end here, which any one member can decide.
    """

    members: tuple[int, ...]
    absorb: bool


def _same_plane(a: SensorIR, b: SensorIR) -> bool:
    """Whether two detectors have equal placement and extent.

    The kind does not matter as such: an irradiance and a spectral detector can
    share a plane. The disk of a far-field detector never equals a rectangle.
    """

    def extent(sensor: SensorIR) -> tuple[float | None, ...]:
        names = ("width", "height", "aperture_radius")
        values = (sensor.params.get(name) for name in names)
        return tuple(None if v is None else to_float(v) for v in values)

    same_place = np.array_equal(to_numpy(a.to_world), to_numpy(b.to_world))
    return same_place and extent(a) == extent(b)


def _group_planes(sensors: Sequence[SensorIR]) -> list[DetectorPlane]:
    """Group detectors as core does.

    Detectors share the rays of a plane only if one of them has a filter.
    Otherwise the first one takes every ray, as it does without signatures.
    """
    groups: list[list[int]] = []
    for i, sensor in enumerate(sensors):
        for group in groups:
            if _same_plane(sensors[group[0]], sensor):
                group.append(i)
                break
        else:
            groups.append([i])
    planes = []
    for group in groups:
        shared = any(sensors[i].path_filter is not None for i in group)
        for members in [group] if shared else [[i] for i in group]:
            absorb = any(sensors[i].absorb for i in members)
            planes.append(DetectorPlane(tuple(members), absorb))
    return sorted(planes, key=lambda plane: plane.members[0])


def _hit_targets(node: PathFilterIR) -> Iterator[tuple[int, ...]]:
    if node.op == "hit":
        yield node.primitive_ids
    for operand in node.operands:
        yield from _hit_targets(operand)


@dataclass(frozen=True)
class PathPlan:
    """What a trace has to track, decided on the host.

    Attributes:
        max_events: Events kept per ray.
        num_primitives: Surfaces in the scene.
        filters: Filter of each detector, or None.
        planes: Detectors grouped by the rays they see.
        targets: Primitives of each ``hit()`` target, in order of their bit.
    """

    max_events: int
    num_primitives: int
    filters: tuple[PathFilterIR | None, ...]
    planes: tuple[DetectorPlane, ...]
    targets: tuple[tuple[int, ...], ...]

    @property
    def event_bits(self) -> int:
        """Bits of one packed event code."""
        return max(1, (self.num_primitives << _TYPE_BITS) - 1).bit_length()

    @property
    def events_per_word(self) -> int:
        """Event codes that fit into one word."""
        return _WORD_BITS // self.event_bits

    @property
    def num_words(self) -> int:
        """Words per signature."""
        return -(-self.max_events // self.events_per_word)

    def pack(self, codes: Sequence[int]) -> list[int]:
        """Pack event codes into words; see :meth:`unpack`."""
        words = [0] * self.num_words
        for j, code in enumerate(codes):
            word, position = divmod(j, self.events_per_word)
            words[word] |= int(code) << (position * self.event_bits)
        return words

    def unpack(self, words: Sequence[int], length: int) -> tuple[int, ...]:
        """Return the first ``length`` event codes of a packed signature."""
        mask = (1 << self.event_bits) - 1
        codes = []
        for j in range(length):
            word, position = divmod(j, self.events_per_word)
            codes.append((int(words[word]) >> (position * self.event_bits)) & mask)
        return tuple(codes)


def plan_paths(ir: SceneIR, paths: bool | int) -> PathPlan | None:
    """Decide what a trace has to track.

    Args:
        ir: Lowered scene with host-side values.
        paths: The ``paths`` argument of the trace.

    Returns:
        The plan, or None if neither ``paths`` nor a filter needs signatures.

    Raises:
        NotImplementedError: If the installed Optiland has no path signatures.
        ValueError: If ``paths`` is out of range or the filters name too many
            ``hit()`` targets.
    """
    if not paths and not has_path_filters(ir):
        return None
    try:
        from optiland.nonsequential.paths import MAX_TRACKED  # noqa: PLC0415
        from optiland.nonsequential.signatures import (  # noqa: PLC0415
            resolve_max_events,
        )
    except ImportError as error:
        raise NotImplementedError(
            "The installed Optiland version has no path signatures."
        ) from error

    max_events = resolve_max_events(paths)
    filters = tuple(sensor.path_filter for sensor in ir.sensors)
    targets = tuple(
        dict.fromkeys(t for f in filters if f is not None for t in _hit_targets(f))
    )
    if len(targets) > MAX_TRACKED:
        raise ValueError(
            f"The path filters of this scene name {len(targets)} different "
            f"hit() targets; at most {MAX_TRACKED} can be tracked."
        )
    return PathPlan(
        max_events=max_events,
        num_primitives=len(ir.primitives),
        filters=filters,
        planes=tuple(_group_planes(ir.sensors)),
        targets=targets,
    )


class SignatureTracker:
    """Updates signatures and evaluates filters on the device.

    Args:
        plan: What to track.
        mod: Active Dr.Jit module.
    """

    def __init__(self, plan: PathPlan, mod: ModuleType) -> None:
        """Upload the paths that ``exact`` filters look for."""
        self.plan = plan
        self._mod = mod
        self._touch_masks = {
            i: mask
            for i in range(plan.num_primitives)
            if (mask := sum(1 << b for b, ids in enumerate(plan.targets) if i in ids))
        }
        # Not literals, so that filtering for another path does not recompile.
        self._exact: dict[tuple[int, ...], tuple[Any, list[Any]]] = {}
        for path_filter in plan.filters:
            if path_filter is not None:
                self._upload_exact(path_filter)

    def _upload_exact(self, node: PathFilterIR) -> None:
        if node.op == "exact" and self._can_occur(node.events):
            mod = self._mod
            words = [dr.opaque(mod.UInt64, w) for w in self.plan.pack(node.events)]
            length = dr.opaque(mod.UInt32, len(node.events))
            self._exact[node.events] = (length, words)
        for operand in node.operands:
            self._upload_exact(operand)

    def _can_occur(self, codes: Sequence[int]) -> bool:
        """Whether a signature can hold these codes at all."""
        limit = self.plan.num_primitives << _TYPE_BITS
        return len(codes) <= self.plan.max_events and all(
            0 <= code < limit for code in codes
        )

    def start(self, width: int) -> PathState:
        """Return the empty signatures of ``width`` new rays."""
        mod = self._mod
        return PathState(
            words=[dr.zeros(mod.UInt64, width) for _ in range(self.plan.num_words)],
            length=dr.zeros(mod.UInt32, width),
            touched=dr.zeros(mod.UInt64, width) if self._touch_masks else None,
        )

    def begin_interaction(self, path: PathState) -> None:
        """Forget the event of the previous bounce."""
        path.event = self._mod.UInt32(_NO_EVENT)

    def commit(self, path: PathState, index: Any) -> None:
        """Append the marked events to the signatures.

        Args:
            path: Signatures, updated in place.
            index: Surface that each ray has interacted with, or -1 for none.
        """
        mod, plan = self._mod, self.plan
        for i, mask in self._touch_masks.items():
            path.touched |= dr.select(index == i, mod.UInt64(mask), mod.UInt64(0))

        happened = path.event != _NO_EVENT
        code = mod.UInt64((mod.UInt32(index) << _TYPE_BITS) | path.event)
        word = path.length // plan.events_per_word
        shift = mod.UInt64((path.length % plan.events_per_word) * plan.event_bits)
        fits = happened & (path.length < plan.max_events)
        for w in range(plan.num_words):
            here = fits & (word == w)
            path.words[w] |= dr.select(here, code << shift, mod.UInt64(0))
        longer = dr.minimum(path.length + 1, plan.max_events + 1)
        path.length = dr.select(happened, longer, path.length)
        path.event = None

    def accepts(self, detector: int, path: PathState) -> Any | None:
        """Mask of rays that pass a detector's filter; None if it has none."""
        path_filter = self.plan.filters[detector]
        return None if path_filter is None else self._evaluate(path_filter, path)

    def _events(self, path: PathState) -> Iterator[tuple[Any, Any, Any]]:
        """Yield ``(exists, primitive, type)`` of every recorded event."""
        mod, plan = self._mod, self.plan
        code_mask = mod.UInt64((1 << plan.event_bits) - 1)
        for j in range(plan.max_events):
            word, position = divmod(j, plan.events_per_word)
            shift = mod.UInt64(position * plan.event_bits)
            code = mod.UInt32((path.words[word] >> shift) & code_mask)
            kind = code & ((1 << _TYPE_BITS) - 1)
            yield path.length > j, code >> _TYPE_BITS, kind

    def _any_event(
        self,
        path: PathState,
        kinds: Sequence[PathEvent],
        primitives: Sequence[int] | None,
    ) -> Any:
        """Mask of rays with an event of ``kinds`` at one of ``primitives``."""
        mod = self._mod
        found = mod.Bool(False)
        for exists, primitive, kind in self._events(path):
            match = mod.Bool(False)
            for wanted in kinds:
                match |= kind == int(wanted)
            if primitives is not None:
                there = mod.Bool(False)
                for i in primitives:
                    there |= primitive == int(i)
                match &= there
            found |= exists & match
        return found

    def _evaluate(self, node: PathFilterIR, path: PathState) -> Any:
        """Evaluate one filter node, like core's ``evaluate_filter``."""
        mod = self._mod
        if node.op == "not":
            return ~self._evaluate(node.operands[0], path)
        if node.op in ("and", "or"):
            a, b = (self._evaluate(operand, path) for operand in node.operands)
            return a & b if node.op == "and" else a | b
        if node.op == "overflowed":
            return path.length > self.plan.max_events
        if node.op == "hit":
            bit = mod.UInt64(1 << self.plan.targets.index(node.primitive_ids))
            return (path.touched & bit) != 0
        if node.op == "reflected_at":
            return self._any_event(path, _REFLECTIONS, node.primitive_ids)
        if node.op == "scattered_at":
            return self._any_event(path, _SCATTERS, node.primitive_ids)
        if node.op == "ghost_order":
            order = mod.UInt32(0)
            for exists, _, kind in self._events(path):
                order += dr.select(exists & (kind == int(PathEvent.FRESNEL_R)), 1, 0)
            accepted = mod.Int32(order) >= int(node.min_order)
            if node.max_order is not None:
                accepted &= mod.Int32(order) <= int(node.max_order)
            return accepted
        if node.op == "exact":
            if node.events not in self._exact:
                return mod.Bool(False)
            length, words = self._exact[node.events]
            accepted = path.length == length
            for word, wanted in zip(path.words, words, strict=True):
                accepted &= word == wanted
            return accepted
        raise ValueError(f"Unknown path-filter op {node.op!r}.")
