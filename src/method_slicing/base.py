from abc import ABC, abstractmethod
from typing import List

from data.final_schema import AgentBehavior


def add_extra_context(
    trajectory: List[AgentBehavior],
    slices: List[List[AgentBehavior]],
    extra_context: int,
) -> List[List[AgentBehavior]]:
    """Expand each contiguous slice by up to N neighboring steps at both ends."""
    if extra_context == 0:
        return slices

    expanded = []
    start = 0
    for current_slice in slices:
        end = start + len(current_slice)
        expanded.append(
            trajectory[
                max(0, start - extra_context) : min(len(trajectory), end + extra_context)
            ]
        )
        start = end
    return expanded


class SlicingMethod(ABC):
    @abstractmethod
    def slice(self, trajectory: List[AgentBehavior]) -> List[List[AgentBehavior]]:
        """Split a trajectory into slices of agent behaviors."""
        raise NotImplementedError()


def slices_from_ranges(
    behaviors: list[AgentBehavior],
    slice_ranges: list[list[int]] | None,
    allow_overlap: bool = False,
) -> list[list[AgentBehavior]] | None:
    if not isinstance(slice_ranges, list) or not slice_ranges:
        return None

    slices = []
    next_start = 0
    previous_start = 0
    for current_range in slice_ranges:
        if not isinstance(current_range, list) or len(current_range) != 2:
            return None
        start, end = current_range
        if (
            type(start) is not int
            or type(end) is not int
            or start < 0
            or (not allow_overlap and start != next_start)
            or (allow_overlap and (start > next_start or start < previous_start or end < next_start))
            or end <= start
            or end > len(behaviors)
        ):
            return None
        slices.append(behaviors[start:end])
        previous_start = start
        next_start = end

    return slices if next_start == len(behaviors) else None
