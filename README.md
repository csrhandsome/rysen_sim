# RYSEN-SuperMimic

Apex Hand 右手固定腕部，掌面朝上。人工将带有方向标记的方块放入初始握持位置。策略以初始物体姿态为基准，在固定任务坐标系内绕 +Z 旋转 90°。默认方块边长 50 mm、质量 100 g。姿态误差小于等于 12°、方块保持手部接触且持续 0.20 秒时，仿真记为成功。

## 训练配置

`rysen-reorient train` 默认读取项目根目录的 [config/train/rysen.yaml](config/train/rysen.yaml)。在文件中可选择 `backend: isaacsim`（默认）或 `backend: mujoco`，并设置训练步数、随机种子、输出目录、任务参数和 PPO / BPTT 超参数。启动时使用与所选后端对应的 uv 环境。

`train --config 路径` 可指定另一份 YAML。命令行显式传入的 `--backend`、`--algorithm`、`--steps`、`--yaw-degrees`、`--seed`、`--output` 和 `--randomize` / `--no-randomize` 优先于 YAML。`--backend` 写在 `train` 前面。

## Isaac Sim 6.2 / Isaac Lab 3.0

两个仿真环境各自使用 Python 3.12，由 `env/isaacsim` 和 `env/mujoco` 下的 uv 项目管理。命令从项目根目录执行。Isaac 环境采用 NVIDIA 的 Isaac Lab 3.0、Isaac Sim 6.2 和 CUDA 13 依赖组合。 [NVIDIA 安装文档](https://docs.nvidia.com/isaaclab/3.0/isaac-lab/installation)

```bash
uv lock --project env/isaacsim  # 首次生成或更新锁文件时执行
uv sync --project env/isaacsim --locked
uv run --project env/isaacsim --locked rysen-reorient --backend isaac smoke
uv run --project env/isaacsim --locked rysen-reorient --backend isaac --viz=kit smoke
uv run --project env/isaacsim --locked rysen-reorient train
uv run --project env/isaacsim --locked rysen-reorient train --algorithm bptt --steps 2048
uv run --project env/isaacsim --locked rysen-reorient --backend isaac play logs/isaac-ppo/actor.pt --viewer
```

Isaac 后端加载官方右手 `_mount.usd`，在 PhysX 中保持腕部位置，并按官方示例为五个从动关节复制目标。方块上的方向标记可在 Kit 窗口中查看。Isaac 的 `--randomize` 扰动初始方块 XY，接触通过方块与手部刚体之间的法向力判定。首版采用单环境，并与 MuJoCo 共用任务、训练器和 Actor 接口。Isaac 回放读取相同后端训练的 Actor。

此处的沙箱缺少 Isaac Sim 6.2 / Isaac Lab 3.0 与可用 NVIDIA 设备，Isaac 实际场景和初始握持仍需运行验证。

## MuJoCo

`third_party/` 下的参考仓库为 `rysen-description`、`rysen-sdk`、`Dex-Supermimic` 和 `supermimic`。本项目加载官方 MJCF 和 Dex-SuperMimic 的方块资产，复用后者的 PPO 网络、回放缓冲区和网络组件。训练运行在单环境 CPU MuJoCo 上。Wuji 的上游 CUDA 入口仍从它自己的仓库运行。

```bash
uv sync --project env/mujoco --locked
uv run --project env/mujoco --locked rysen-reorient smoke --episodes 12 --randomize

uv run --project env/mujoco --locked rysen-reorient --backend mujoco train --algorithm ppo --steps 20000 --output logs/ppo-baseline
uv run --project env/mujoco --locked rysen-reorient --backend mujoco train --algorithm bptt --steps 2048 --output logs/bptt-smoke

uv run --project env/mujoco --locked rysen-reorient play logs/ppo-baseline/actor.pt --episodes 3 --seed 100 --randomize
uv run --project env/mujoco --locked rysen-reorient play logs/ppo-baseline/actor.pt --viewer
```

`smoke` 使用零动作维持初始目标。训练可用 `--yaw-degrees` 指定另一目标角度，可用 `--randomize` 启用方块质量、惯量、摩擦和初始 XY 的扰动。两个算法共用观测、动作转换和终止判定。BPTT 每次采集真实 MuJoCo 转移，用回放中的连续四步训练动力学、奖励和终止预测，再沿六步想象轨迹对 Actor 反传。每个输出目录包含带控制参数的 TorchScript `actor.pt`，BPTT 另外保存 `world_model.pt`。

## SDK 部署接口

SDK 随附的 Linux Python 二进制需要 CPython 3.10 及其原生依赖。可在 SDK 官方容器或满足这些依赖的 Python 3.10 环境安装本项目和 SDK。参见 [SDK Python 安装说明](third_party/rysen-sdk/python/README.md)。

```bash
uv sync --python 3.10 --extra rl
uv pip install --python .venv/bin/python -e third_party/rysen-sdk/python
uv run rysen-deploy logs/ppo-baseline/actor.pt --ip 192.168.0.103 --pose-file /tmp/cube_pose.json
```

上面的部署命令只读 SDK 关节反馈并输出目标角。实际控制入口使用 `--execute`，通过 SDK 的 MIT 接口发送 16 个关节目标。仿真和部署共享同一动作限位、EMA 与目标速度限制。五个被动关节由官方 MJCF 耦合约束和真机机构分别处理。

位姿文件由外部视觉跟踪器持续原子替换。它需要提供带方向标记的方块中心位置和姿态，并用相机外参转换到任务坐标系。任务坐标系原点是腕部 MJCF 的 `right_palm_link` 原点，+X 指向伸直手指方向，+Z 指向掌面外侧，+Y 与 MJCF 掌部 +Y 一致。时间戳使用同一台机器的单调时钟。

```json
{
  "monotonic_s": 12345.678,
  "position_m": [0.149, 0.040, 0.065],
  "quaternion_wxyz": [1, 0, 0, 0]
}
```

当前短训权重仅用于回放和接口验证。90° 旋转仍待训练收敛。真机运行还需要位姿跟踪器、外参标定、MIT 驱动参数和实机验证。SDK 代码已用模拟反馈检查调用序列与清理，真实 SDK 通信和电机控制尚未验证。
