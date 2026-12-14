"""Rubik's Cube move parser and face-alignment target planner."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# World-axis alignment quaternions [w, x, y, z] that bring each face to +Z ("top" face).
FACE_TO_TOP_QUAT: dict[str, tuple[float, float, float, float]] = {
    "U": (1.0, 0.0, 0.0, 0.0),
    "D": (0.0, 1.0, 0.0, 0.0),  # 180 deg around X
    "R": (math.sqrt(0.5), 0.0, -math.sqrt(0.5), 0.0),  # -90 deg around Y brings +X -> +Z
    "L": (math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0),   # +90 deg around Y brings -X -> +Z
    "F": (math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0),   # +90 deg around X brings -Y -> +Z
    "B": (math.sqrt(0.5), -math.sqrt(0.5), 0.0, 0.0),  # -90 deg around X brings +Y -> +Z
}


@dataclass(frozen=True)
class RubikMove:
    face: str
    turn_rad: float
    notation: str


def build_turn_sequence_from_moves(moves_str: str) -> list[RubikMove]:
    """Parse Singmaster notation like ``\"U R' F2\"`` into structured RubikMoves."""
    tokens = [tok.strip() for tok in moves_str.replace(",", " ").split() if tok.strip()]
    parsed: list[RubikMove] = []
    for tok in tokens:
        face = tok[0].upper()
        if face not in FACE_TO_TOP_QUAT:
            raise ValueError(f"Unsupported Rubik move '{tok}'. Valid faces: {sorted(FACE_TO_TOP_QUAT)}")
        suffix = tok[1:]
        if suffix == "":
            turn = 0.5 * math.pi
        elif suffix == "'":
            turn = -0.5 * math.pi
        elif suffix == "2":
            turn = math.pi
        else:
            raise ValueError(f"Unsupported turn modifier in '{tok}'. Expected '', \"'\", or '2'.")
        parsed.append(RubikMove(face=face, turn_rad=turn, notation=tok))
    return parsed


class RubikSolver:
    """High-level move planner + 3x3 facelet state tracker."""

    def __init__(self) -> None:
        self.history: list[str] = []

    def plan(self, moves: str = "U R' U2") -> list[dict[str, object]]:
        """Compile high-level cube moves into ``Reorient -> FaceTurn`` primitives."""
        seq = build_turn_sequence_from_moves(moves)
        plan: list[dict[str, object]] = []
        for mv in seq:
            quat = np.array(FACE_TO_TOP_QUAT[mv.face], dtype=np.float32)
            plan.append(
                {
                    "notation": mv.notation,
                    "face": mv.face,
                    "target_quat": quat,
                    "turn_rad": float(mv.turn_rad),
                }
            )
            self.history.append(mv.notation)
        return plan
