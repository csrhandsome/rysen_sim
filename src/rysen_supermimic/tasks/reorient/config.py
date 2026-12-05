from dataclasses import dataclass


@dataclass(frozen=True)
class ReorientConfig:
    control_hz: int = 50
    episode_seconds: float = 5.0
    cube_edge: float = 0.05
    cube_mass: float = 0.10
    yaw_degrees: float = 90.0
    tolerance_degrees: float = 12.0
    success_hold_seconds: float = 0.20
    action_scale_rad: float = 0.70
    ema_alpha: float = 0.4
    max_target_speed_rad_s: float = 2.0
    drop_height: float = 0.01
    max_cube_travel: float = 0.12

    @property
    def max_step(self):
        return self.max_target_speed_rad_s / self.control_hz
