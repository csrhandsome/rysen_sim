"""Train a Rysen APEX Hand System-0 policy using mjlab + RSL-RL."""

import rysen_0.tasks  # noqa: F401
from mjlab.scripts.train import main as mjlab_train_main


def main() -> None:
    mjlab_train_main()


if __name__ == "__main__":
    main()
