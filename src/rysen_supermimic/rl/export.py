"""Serialize the actor and the independent-joint controller together."""

import json
from dataclasses import asdict

import torch

from ..assets.hand import JOINTS
from ..tasks.reorient.mdp import OBS_SIZE


def export_actor(actor, env, output):
    traced = torch.jit.trace(actor.eval(), torch.zeros(1, OBS_SIZE))
    metadata = json.dumps({
        "version": 1,
        "backend": env.backend,
        "joint_names": JOINTS,
        "limits": env.limits.tolist(),
        "center": env.center.tolist(),
        "task": asdict(env.cfg),
    })
    temporary = output / "actor.pt.tmp"
    traced.save(str(temporary), _extra_files={"reorient.json": metadata})
    temporary.replace(output / "actor.pt")
