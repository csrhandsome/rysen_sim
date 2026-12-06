# 本地开发与 4090 远端同步运行指南

## 1. 核心原则

本仓库在两台机器之间采用 **“本地改代码 → `tar` 推送 → 4090 远端运行与训练”** 的单向工作流：

1. **所有代码修改只在本地进行**
   - 本地仓库路径：`/data/codes/grade_two/my_projects/robot/rysen_sim`
   - 严禁直接在 `4090` 上修改源码、配置文件或依赖声明，防止双边代码分叉，或后续 `tar` 推送直接覆盖远端改动。
2. **修改后使用 `tar` 管道通过 SSH 推送到 `4090`**
   - SSH 主机别名：`4090`（`~/.ssh/config` 中对应 `sustechdl@100.105.129.9`）
   - 4090 仓库路径：`/home/sustechdl/code/threecheng/rysen_sim`
   - 推送时必须排除虚拟环境、日志缓存及超大静态资产目录，保证秒级同步。
3. **所有运行、调试、评估和训练都在 `4090` 上执行**
   - 本地仅做代码编辑、静态阅读、`git` 版本管理与简单语法检查。
   - 仿真、冒烟测试、强化学习训练、视频录制与回放均在 `4090` 上通过 `ssh 4090` 执行。

---

## 2. 两边目录与环境说明

- **为什么必须排除特定目录**：
  - `env/` 下包含各环境的虚拟环境（如 `env/mjlab/.venv`、`env/isaacsim/.venv`），两边环境各自独立、体积很大（本地 `env/mjlab` 约 6.3G、`env/isaacsim` 约 25G），**绝对不要通过 `tar` 同步 `.venv`**。
  - `assets/objects/DGN_5k`（约 6.2G）与 `third_party/`（约 1G）体积较大且很少改动，日常推送应默认排除；仅在确认变更时单独同步。
  - `logs/` 存放各自生成的训练日志、权重和视频，推送代码时必须排除，避免覆盖 `4090` 上的训练产物。
- **4090 上的工具路径**：
  - `4090` 已配置 RTX 4090（24 GB），`uv` 安装在 `~/.local/bin/uv`。
  - 通过非交互式 `ssh 4090 '...'` 执行命令时，默认 `PATH` 可能不包含 `~/.local/bin`，命令前应加上 `export PATH="$HOME/.local/bin:$PATH"`。
  - 当前 `4090` 上已创建 `env/mjlab/.venv`；若使用 `env/mujoco` 或 `env/isaacsim`，或修改了 `pyproject.toml` / `uv.lock`，推送后需先在 `4090` 执行一次 `uv sync`。

---

## 3. 使用 `tar` 从本地推送到 `4090`

以下命令均在**本地仓库根目录**（`/data/codes/grade_two/my_projects/robot/rysen_sim`）执行。

### 3.1 日常增量推送（推荐）

只修改了 `src/`、`config/`、`pyproject.toml`、文档等核心文件时使用，通常 1 秒内完成：

```bash
tar --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.egg-info' \
    -czf - src config pyproject.toml README.md AGENTS.md docs \
  | ssh 4090 'tar -xzf - -C ~/code/threecheng/rysen_sim'
```

### 3.2 完整项目代码推送（排除环境、日志与大目录）

修改涉及根目录其他文件或 `env/*/pyproject.toml`、`env/*/uv.lock` 等环境配置时使用：

```bash
tar --exclude='.git' \
    --exclude='.venv' \
    --exclude='env/*/.venv' \
    --exclude='logs' \
    --exclude='build' \
    --exclude='__pycache__' \
    --exclude='*.pyc' \
    --exclude='*.egg-info' \
    --exclude='assets/objects/DGN_5k' \
    --exclude='assets/objects/*.tar.gz' \
    --exclude='third_party' \
    -czf - . \
  | ssh 4090 'tar -xzf - -C ~/code/threecheng/rysen_sim'
```

### 3.3 同步注意事项

- **删除本地文件不会自动删除远端文件**：`tar -xzf` 只会覆盖和新增文件。如果本地删除或重命名了文件，需在 `4090` 手动清理旧文件，例如：
  ```bash
  ssh 4090 'rm -f ~/code/threecheng/rysen_sim/path/to/old_file.py'
  ```
- **如需同步 `third_party/` 或新增资产**：可针对具体子目录单独执行 `tar` 管道推送，避免全量传输。
- **依赖变更后同步远端环境**：若改动了 `pyproject.toml` 或 `env/*/uv.lock`，推送后在 `4090` 执行：
  ```bash
  ssh 4090 'export PATH="$HOME/.local/bin:$PATH" && cd ~/code/threecheng/rysen_sim && uv sync --project env/mjlab --locked'
  ```
- **检查远端状态**：可通过 `ssh 4090 'cd ~/code/threecheng/rysen_sim && git status -s'` 确认 `4090` 工作区已收到预期文件。

---

## 4. 在 `4090` 上运行与训练

### 4.1 冒烟测试与短时运行

#### `rysen_0`（`mjlab` + RSL-RL）

```bash
# 训练（短时冒烟验证）
ssh 4090 'export PATH="$HOME/.local/bin:$PATH" && cd ~/code/threecheng/rysen_sim && \
  uv run --project env/mjlab --locked rysen0-train Rysen0-GraspLift-Apex-v0 \
  --env.scene.num-envs 64 --agent.max-iterations 20 --log-root logs/rysen0-4090-smoke'

# 回放 / 录制视频（无头环境建议 video=True；可用 --viewer viser 开启 Web 可视化）
ssh 4090 'export PATH="$HOME/.local/bin:$PATH" && cd ~/code/threecheng/rysen_sim && \
  uv run --project env/mjlab --locked rysen0-play Rysen0-GraspLift-Apex-v0 \
  --checkpoint-file logs/rysen0-4090-smoke/rysen0_grasp_lift/<run_dir>/model_20.pt \
  --video True --video-length 200'
```

可选任务还包括 `Rysen0-GraspLift-Apex-NoTactile-v0`。

#### `rysen_supermimic`（`mujoco` / `isaacsim`）

需先确保 `4090` 上对应的 `env/mujoco` 或 `env/isaacsim` 已执行过 `uv sync --locked`：

```bash
# MuJoCo 冒烟与训练
ssh 4090 'export PATH="$HOME/.local/bin:$PATH" && cd ~/code/threecheng/rysen_sim && \
  uv run --project env/mujoco --locked rysen-reorient smoke --episodes 12 --randomize'

ssh 4090 'export PATH="$HOME/.local/bin:$PATH" && cd ~/code/threecheng/rysen_sim && \
  uv run --project env/mujoco --locked rysen-reorient --backend mujoco train --algorithm ppo --steps 20000 --output logs/ppo-baseline'

# Isaac Sim / Isaac Lab 训练
ssh 4090 'export PATH="$HOME/.local/bin:$PATH" && cd ~/code/threecheng/rysen_sim && \
  uv run --project env/isaacsim --locked rysen-reorient train'
```

### 4.2 长时间后台训练

长时间训练建议使用 `nohup`（或登录 `4090` 后在 `tmux` 中运行），避免 SSH 断开导致进程中止：

```bash
ssh 4090 'export PATH="$HOME/.local/bin:$PATH" && cd ~/code/threecheng/rysen_sim && \
  mkdir -p logs && \
  nohup uv run --project env/mjlab --locked rysen0-train Rysen0-GraspLift-Apex-v0 \
    > logs/train_4090.log 2>&1 < /dev/null &'
```

查看运行状态与日志：

```bash
ssh 4090 'nvidia-smi'
ssh 4090 'tail -n 50 ~/code/threecheng/rysen_sim/logs/train_4090.log'
ssh 4090 'pgrep -af rysen0-train'
```

---

## 5. 从 `4090` 拉取运行结果（可选）

仅把训练日志、checkpoint 或渲染视频拉回本地查看（不要回传源码）：

```bash
# 拉取单个视频或 checkpoint
scp 4090:~/code/threecheng/rysen_sim/rysen0_grasp_lift_demo.mp4 ./

# 通过 tar 拉取指定日志目录
ssh 4090 'tar -czf - -C ~/code/threecheng/rysen_sim logs/rysen0-4090-smoke' | tar -xzf -
```
