"""Play or sanity-check a Rysen APEX Hand System-0 task with mjlab."""

import rysen_0.tasks  # noqa: F401
from mjlab.scripts.play import main as mjlab_play_main


def main() -> None:
    mjlab_play_main()


if __name__ == "__main__":
    main()
