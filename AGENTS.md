# Repository Agent Instructions

本仓库采用 **本地开发 + `4090` 远端执行** 的固定协作模式：

1. **所有代码修改都只在本地进行**（`/data/codes/grade_two/my_projects/robot/rysen_sim`）。不要直接在 `4090` 上编辑源码或配置文件。
2. **本地修改后，必须使用 `tar` 通过 SSH 推送到 `4090`**（`/home/sustechdl/code/threecheng/rysen_sim`），推送时排除 `.venv`、`env/*/.venv`、`logs`、`__pycache__`、`assets/objects/DGN_5k`、`third_party` 等大体积或运行产物目录。
3. **所有运行、验证、评估和训练都必须在 `4090` 上进行**，不要在本地机器跑重仿真或训练。

详细的 `tar` 推送命令、依赖同步说明以及 `4090` 运行/训练命令，请先阅读并遵循：
- [docs/remote-4090-workflow.md](docs/remote-4090-workflow.md)
