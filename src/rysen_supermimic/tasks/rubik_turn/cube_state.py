"""Logical 3x3x3 Rubik's cube state tracker, move algebra, and orientation mapping."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np


# Standard face normals in cube body frame:
# U: +Z, D: -Z, F: +X, B: -X, L: +Y, R: -Y
FACE_NORMALS: dict[str, tuple[int, int, int]] = {
    "U": (0, 0, 1),
    "D": (0, 0, -1),
    "F": (1, 0, 0),
    "B": (-1, 0, 0),
    "L": (0, 1, 0),
    "R": (0, -1, 0),
}
NORMAL_TO_FACE: dict[tuple[int, int, int], str] = {v: k for k, v in FACE_NORMALS.items()}

# Quaternion (wxyz) rotating each face normal onto +Z (the top working face in rubik-turn).
FACE_TO_TOP_QUAT: dict[str, tuple[float, float, float, float]] = {
    "U": (1.0, 0.0, 0.0, 0.0),
    "D": (0.0, 1.0, 0.0, 0.0),                        # 180 deg around X -> -Z to +Z
    "F": (2**-0.5, 0.0, -(2**-0.5), 0.0),             # -90 deg around Y -> +X to +Z
    "B": (2**-0.5, 0.0, 2**-0.5, 0.0),                # +90 deg around Y -> -X to +Z
    "L": (2**-0.5, 2**-0.5, 0.0, 0.0),                # +90 deg around X -> +Y to +Z
    "R": (2**-0.5, -(2**-0.5), 0.0, 0.0),             # -90 deg around X -> -Y to +Z
}


def _rot_vec_90(v: tuple[int, int, int], axis: int, turns: int) -> tuple[int, int, int]:
    """Rotate integer 3-vector by 90 * turns degrees around coordinate axis (right-hand rule)."""
    turns %= 4
    x, y, z = v
    for _ in range(turns):
        if axis == 0:
            x, y, z = x, -z, y
        elif axis == 1:
            x, y, z = z, y, -x
        else:
            x, y, z = -y, x, z
    return (x, y, z)


@dataclass
class RubikCubeLogicalState:
    """Tracks all 26 cubies' positions and sticker colors across U/D/L/R/F/B moves."""

    cubies: dict[tuple[int, int, int], dict[str, str]] = field(default_factory=dict)
    move_history: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.cubies:
            self.reset()

    def reset(self) -> None:
        self.cubies.clear()
        self.move_history.clear()
        for ix in (-1, 0, 1):
            for iy in (-1, 0, 1):
                for iz in (-1, 0, 1):
                    if (ix, iy, iz) == (0, 0, 0):
                        continue
                    stickers: dict[str, str] = {}
                    if iz == 1:
                        stickers["U"] = "U"
                    elif iz == -1:
                        stickers["D"] = "D"
                    if ix == 1:
                        stickers["F"] = "F"
                    elif ix == -1:
                        stickers["B"] = "B"
                    if iy == 1:
                        stickers["L"] = "L"
                    elif iy == -1:
                        stickers["R"] = "R"
                    self.cubies[(ix, iy, iz)] = stickers

    @staticmethod
    def parse_move(move: str) -> tuple[str, int, float]:
        """Parse move string like ``U``, ``R'``, ``F2`` -> ``(face, quarter_turns_rh, angle_rad)``."""
        face = move[0].upper()
        if face not in FACE_NORMALS:
            raise ValueError(f"Invalid Rubik move: {move!r}")
        suffix = move[1:]
        # Standard clockwise looking at the face corresponds to -90 deg right-hand about outward normal.
        if suffix == "":
            cw_quarters = 1
            angle = -np.pi / 2.0
        elif suffix == "'":
            cw_quarters = -1
            angle = np.pi / 2.0
        elif suffix == "2":
            cw_quarters = 2
            angle = np.pi
        else:
            raise ValueError(f"Invalid Rubik move suffix: {move!r}")
        return face, cw_quarters, float(angle)

    def apply_move(self, move: str) -> None:
        face, cw_quarters, _ = self.parse_move(move)
        normal = FACE_NORMALS[face]
        axis = int(np.argmax(np.abs(normal)))
        sign = normal[axis]
        # Right-hand rule quarter turns around +axis: clockwise looking along -normal is -sign * cw_quarters.
        rh_turns = (-sign * cw_quarters) % 4

        updated: dict[tuple[int, int, int], dict[str, str]] = {}
        for coord, stickers in self.cubies.items():
            if coord[axis] == sign:
                new_coord = _rot_vec_90(coord, axis, rh_turns)
                new_stickers: dict[str, str] = {}
                for geom_face, color in stickers.items():
                    new_n = _rot_vec_90(FACE_NORMALS[geom_face], axis, rh_turns)
                    new_stickers[NORMAL_TO_FACE[new_n]] = color
                updated[new_coord] = new_stickers
            else:
                updated[coord] = dict(stickers)
        self.cubies = updated
        self.move_history.append(move)

    def apply_sequence(self, moves: list[str] | str) -> None:
        seq = moves.split() if isinstance(moves, str) else moves
        for m in seq:
            self.apply_move(m)

    def is_solved(self) -> bool:
        for face, normal in FACE_NORMALS.items():
            axis = int(np.argmax(np.abs(normal)))
            sign = normal[axis]
            colors = {
                stickers[face]
                for coord, stickers in self.cubies.items()
                if coord[axis] == sign
            }
            if len(colors) != 1:
                return False
        return True

    def inverse_solution(self) -> list[str]:
        """Return exact inverse of ``move_history`` to restore the solved state."""
        inv: list[str] = []
        for m in reversed(self.move_history):
            f = m[0]
            s = m[1:]
            if s == "":
                inv.append(f + "'")
            elif s == "'":
                inv.append(f)
            else:
                inv.append(m)
        return inv

    @classmethod
    def random_scramble(cls, length: int = 6, seed: int = 0) -> tuple[RubikCubeLogicalState, list[str]]:
        rng = random.Random(seed)
        faces = ("U", "D", "L", "R", "F", "B")
        suffixes = ("", "'", "2")
        state = cls()
        scramble: list[str] = []
        last_face = ""
        for _ in range(length):
            choices = [f for f in faces if f != last_face]
            f = rng.choice(choices)
            last_face = f
            m = f + rng.choice(suffixes)
            scramble.append(m)
            state.apply_move(m)
        return state, scramble
