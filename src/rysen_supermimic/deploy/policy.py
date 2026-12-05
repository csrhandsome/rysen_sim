"""Load a self-contained actor with its observation and action contract."""

import json

import numpy as np

from ..assets.hand import JOINTS
from ..tasks.reorient.config import ReorientConfig


class Policy:
    def __init__(self, path):
        import torch

        self.torch = torch
        files = {"reorient.json": ""}
        self.actor = torch.jit.load(str(path), map_location="cpu", _extra_files=files).eval()
        metadata = json.loads(files["reorient.json"])
        if metadata["version"] != 1 or tuple(metadata["joint_names"]) != JOINTS:
            raise ValueError("Actor does not use the right Apex Hand joint contract")
        self.backend = metadata.get("backend", "mujoco")
        self.cfg = ReorientConfig(**metadata["task"])
        self.limits = np.asarray(metadata["limits"], dtype=float)
        self.center = np.asarray(metadata["center"], dtype=float)

    def __call__(self, obs):
        with self.torch.inference_mode():
            return self.actor(self.torch.from_numpy(obs).unsqueeze(0))[0].numpy()
