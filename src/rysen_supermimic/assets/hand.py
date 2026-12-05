"""Joint order and nominal placement shared by the two simulators and SDK."""

JOINTS = tuple(
    f"{finger}_j{index}"
    for finger, count in (("thumb", 4), ("index", 3), ("middle", 3), ("ring", 3), ("pinky", 3))
    for index in range(count)
)
PALM_ORIGIN = (0.0, 0.0, 0.35)
# Local +X (palm normal) -> world +Z (up), local +Z (fingers) -> world +X, local +Y -> world -Y.
PALM_QUAT = (0.0, 2**-0.5, 0.0, 2**-0.5)
GRASP_TARGET = (
    1.15, 0.25, 0.45, 0.45,  # thumb
    0.05, 0.70, 0.85,        # index
    0.00, 0.70, 0.85,        # middle
    0.00, 0.70, 0.85,        # ring
    -0.05, 0.70, 0.85,       # pinky
)


def cube_start(edge):
    return (0.110, -0.008, PALM_ORIGIN[2] + 0.032 + edge / 2)
