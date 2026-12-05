"""Load and validate the settings for the training command."""

from dataclasses import asdict
from math import isfinite
from pathlib import Path

from .tasks.reorient.config import ReorientConfig

DEFAULT_TRAIN_CONFIG = Path("config/train/rysen.yaml")
BACKENDS = ("isaacsim", "isaac", "mujoco")


def read_settings(values, defaults, section):
    if not isinstance(values, dict):
        raise ValueError(f"{section} must be a mapping")
    settings = defaults.copy()
    for key, value in values.items():
        name = f"{section}.{key}"
        if key not in defaults:
            raise ValueError(f"Unknown setting {name}")
        expected = type(defaults[key])
        if expected is float:
            valid = type(value) in (int, float) and isfinite(value)
        elif defaults[key] is None:
            valid = value is None or (isinstance(value, str) and bool(value.strip()))
        else:
            valid = type(value) is expected
        if not valid:
            raise ValueError(f"Invalid value for {name}: {value!r}")
        settings[key] = value
    return settings


def load_train_config(path):
    import yaml

    with path.open(encoding="utf-8") as source:
        try:
            data = yaml.safe_load(source)
        except yaml.YAMLError as error:
            raise ValueError(str(error)) from error
    settings = read_settings(data, {
        "backend": "isaacsim",
        "algorithm": "ppo",
        "steps": 200_000,
        "num_envs": 512,
        "seed": 0,
        "randomize": False,
        "output": None,
        "task": {},
        "ppo": {},
        "bptt": {},
    }, "train")
    if settings["num_envs"] <= 0:
        raise ValueError("num_envs must be positive")
    for key, choices in (("backend", BACKENDS), ("algorithm", ("ppo", "bptt"))):
        if settings[key] not in choices:
            raise ValueError(f"{key} must be one of {', '.join(choices)}")
    task = read_settings(settings["task"], asdict(ReorientConfig()), "task")
    for key, value in task.items():
        if key not in ("yaw_degrees", "drop_height") and value <= 0:
            raise ValueError(f"task.{key} must be positive")
    for key, maximum in (("ema_alpha", 1), ("tolerance_degrees", 180)):
        if task[key] > maximum:
            raise ValueError(f"task.{key} must be at most {maximum}")
    settings["task"] = task
    settings["ppo"] = read_settings(settings["ppo"], {
        "learning_rate": 3e-4,
        "rollout_size": 512,
    }, "ppo")
    settings["bptt"] = read_settings(settings["bptt"], {
        "model_learning_rate": 5e-4,
        "actor_learning_rate": 1e-4,
        "critic_learning_rate": 3e-4,
        "imagination_horizon": 6,
    }, "bptt")
    for algorithm in ("ppo", "bptt"):
        for key, value in settings[algorithm].items():
            if value <= 0:
                raise ValueError(f"{algorithm}.{key} must be positive")
    return settings
