"""Run on the GPU host with the mjlab environment."""
import torch

from rysen_data.execution.rl_env import MultiObjectTrackingEnv, PHASE_TO_ID, restrict_residual

phase = torch.tensor(list(PHASE_TO_ID.values()), device="cuda")
active = torch.tensor([name in {"close", "squeeze", "lift", "hold", "transfer"}
                       for name in PHASE_TO_ID], device="cuda")
for width in (16, 22):
    a = torch.randn(len(phase), width, device="cuda")
    if width == 22:
        assert restrict_residual(a, phase, "full") is a
    for mode in ("finger", "contact"):
        result = restrict_residual(a, phase, mode)
        assert result.shape == (len(phase), 22)
        assert not result[:, :6].any()
        expected = a[:, -16:].clone()
        if mode == "contact":
            expected[~active] = 0
        assert torch.equal(result[:, 6:], expected)

env = object.__new__(MultiObjectTrackingEnv)
env.reverse_curriculum = True
env._curriculum_total_steps = 100
for step, expected in [(24, [0, 0, .5, .5]), (25, [.8, .2, 0, 0])]:
    env._global_env_steps = step
    assert env._curriculum_phase_weights().tolist() == expected
print("Phase masks and RSI weights passed")
