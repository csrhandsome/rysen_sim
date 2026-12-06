"""Stage D unified TrajectoryExecutor interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from ..schemas import ExecutionResult, GraspCandidate, ObjectRecord, ReferenceTrajectory


@dataclass
class ExecutionRequest:
    """Single trajectory execution request pairing object, grasp candidate, and reference."""

    episode_id: str
    obj: ObjectRecord
    grasp: GraspCandidate
    reference: ReferenceTrajectory


class TrajectoryExecutor(ABC):
    """Unified physical trajectory execution interface (D1 Scripted / D2 RL Teacher)."""

    @abstractmethod
    def execute_batch(self, requests: list[ExecutionRequest]) -> list[ExecutionResult]:
        """Execute a batch of reference trajectories in real MuJoCo-Warp physics."""
