# Repository Agent Instructions

本仓库采用 **本地开发 + 多机远端 GPU 执行** 的固定协作模式（当前可用远端 GPU 机器：`4090`、`5090`、`a6000`）：

1. **所有代码修改都只在本地进行**（`/data/codes/grade_two/my_projects/robot/rysen_sim` 或 `/home/three/DataFromRoot/codes/grade_two/my_projects/robot/rysen_sim`）。严禁直接在任何远端服务器上编辑源码或配置文件，防止双边代码分叉或后续 `tar` 推送覆盖远端修改。
2. **本地修改后，必须使用 `tar` 通过 SSH 推送到目标远端机器**，推送时排除 `.venv`、`env/*/.venv`、`logs`、`__pycache__`、`assets/objects/DGN_5k`、`third_party`（日常增量推送仅传 `src config docs pyproject.toml README.md AGENTS.md`）等大体积或运行产物目录。
3. **所有运行、调试、验证、评估和训练都必须在远端 GPU 机器上进行**，不要在本地机器跑重仿真或训练。

---

## 远端机器清单与环境约定

| SSH 别名 | 硬件 / 显存 | 远端仓库目录 | Python / `uv` 环境 | 备注 |
|---|---|---|---|---|
| `4090` | RTX 4090 (24 GiB) | `/home/sustechdl/code/threecheng/rysen_sim` | `~/.local/bin/uv`, `env/mjlab/.venv/bin/rysen-sm` | CUDA 13, 主力验证与 `pen-spin` / 触觉消融机；无图形桌面时自动或显式设置 `MUJOCO_GL=egl` |
| `5090` | RTX 5090 D (32 GiB) | `/home/sustechdl/three/rysen_sim` | `~/.local/bin/uv`, `env/mjlab/.venv/bin/rysen-sm` | CUDA 13, 适合全量 `8000 iter` SuperMimic / 大 batch 训练 |
| `a6000` | RTX A6000 (48 GiB) | `/home/mirnagroup/code/rysen_sim` | `~/.local/bin/uv`, `env/mjlab_cu126/.venv/bin/rysen-sm` | CUDA 12.4/12.9 (`mjlab_cu126`), `nvidia-smi` 位于 `/usr/lib/wsl/lib/nvidia-smi` |

---

## 远端同步与常见经验记录

1. **非交互式 SSH 的 `PATH` 问题**：
   - `ssh <host> '...'` 非交互 shell 默认不包含 `~/.local/bin`，调用 `uv` 前需显式加 `export PATH="$HOME/.local/bin:$PATH"`，或直接调用 `.venv/bin/python` / `.venv/bin/rysen-sm`。
2. **离线 / 缓存环境下的可编辑安装**：
   - 远端机处于离线或受限网络时，`uv pip install -e .` 会因 build isolation 访问 PyPI 失败/超时；安装或刷新 `rysen-sm` CLI 入口应使用：
     `uv pip install --python env/mjlab/.venv/bin/python --no-build-isolation --no-deps -e .`（`a6000` 使用 `env/mjlab_cu126/.venv/bin/python`）。
3. **无显示器节点渲染（`motion validate` / `play` 视频录制）**：
   - 无 `DISPLAY` 的 SSH 会话调用 `mujoco.Renderer` 会触发 GLFW X11 报错，需保证 `MUJOCO_GL=egl`（`cli.py` 的 `sm_main` 已在无 `DISPLAY` 时自动 `setdefault("MUJOCO_GL", "egl")`）。
4. **`mujoco_warp` 容量参数经验（防 overflow 与 OOM）**：
   - 619 点触觉传感器 `ContactSensorCfg` 开启时，`contact_sensor_maxmatch` 默认 `64` 会严重溢出并刷屏丢触点，需设为 `512` 固定值（`contact_sensor_maxmatch=512`）。
   - `SimulationCfg` 的 `nconmax`、`njmax` 会直接决定 Warp/MultiCCD GPU 缓冲区大小，**不要随 `num_envs` 线性放大**（否则 `1024 envs` 时如 `nconmax=8192` 会直接申请 >4 GB 单张 GPU buffer 导致 OOM）；保持固定适量值（如 `cube_reorient: nconmax=384, njmax=2048`，`pen_spin / rubik_turn: nconmax=512, njmax=4096`）。
5. **终止后台任务与多机分工**：
   - 停止通过 `ssh <host>` 启动的远端训练进程时，切忌使用带字面量的 `pkill -f "rysen-sm"`（会误杀当前 SSH shell 本身），应使用 `pkill -f "[r]ysen-sm train"` 精准清理并检查 `nvidia-smi` 确认显存释放。
   - 跨机共享新生成的动作数据集或权重（如 `data/motion/apex_pen_spin`、`checkpoints/*.pt`）可通过本地中转 `tar` 管道同步，确保各机数据一致后再并行开跑不同任务。

更详细的 `tar` 推送命令、依赖同步说明以及 `4090` 运行/训练命令，请先阅读并遵循：
- [docs/remote-4090-workflow.md](docs/remote-4090-workflow.md)
