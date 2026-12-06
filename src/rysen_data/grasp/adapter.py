"""Unified Stage B GraspSourceAdapter interface for Route A and Route B grasp sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from ..schemas import GraspCandidate, GraspTaxonomyEntry, ObjectRecord


class GraspSourceAdapter(ABC):
    """Abstract interface producing standardized GraspCandidate proposals for Stage C/D."""

    @abstractmethod
    def generate_candidates(
        self,
        obj: ObjectRecord,
        taxonomies: Sequence[GraspTaxonomyEntry],
        *,
        pose_indices: Sequence[int] | None = None,
        max_per_pair: int = 2,
    ) -> tuple[list[GraspCandidate], dict[str, dict[str, int | str]]]:
        """Generate grasp candidates for one object across requested taxonomies and poses.

        Returns:
            candidates: All generated GraspCandidate records (including failed records if logged,
              or filtered valid records alongside structured stats).
            stats_by_type: Per-grasp-type diagnostic counters and failure reasons.
        """
