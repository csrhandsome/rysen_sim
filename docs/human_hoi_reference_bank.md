# Human-HOI Reference Bank Expansion (DexX-Force DexYCB & SPIDER `retarget_full`)

## 1. 上游来源、许可与重叠核查

| 来源 | 数据集 / 路径 | 数量 | 上游许可 | 使用限制 |
|---|---|---|---|---|
| **DexX-Force (Dexonomy 子集)** | `Ruoqu/DexX-Force` (`context/0002–0008.tar`, `references/dexonomy/`) | **2,951**（已导入） | **CC BY-NC 4.0** (Dexonomy / ShapeNet 等继承许可) | 仅限非商业研究；保留来源署名 |
| **DexX-Force (DexYCB 子集)** | `Ruoqu/DexX-Force` (`context/0008.tar`, `references/dexycb/`) | **82** | **CC BY-NC 4.0** (DexYCB / SPIDER); YCB 物体模型 **CC BY 4.0**; Sharpa **Apache-2.0** | 仅限非商业研究；保留来源署名 |
| **SPIDER `retarget_full` (`dexycb_lifted/sharpa/right`)** | `retarget/retarget_full` (`processed/dexycb_lifted/sharpa/right/`) | **259**（另有 `hot3d_v2/sharpa`: 1,016, `hrdexdb_24f/sharpa`: 246, `oakink_lifted/sharpa`: 91） | **CC BY-NC 4.0** (Meta Platforms SPIDER / DexYCB 源条款; HF 卡片标注 `apache-2.0`，但 `FULL_RELEASE.md` 声明源数据集条款仍适用) | 仅限非商业研究；保留 SPIDER、DexYCB 与 YCB 署名 |

### 重叠关系核查
- DexX-Force 中的 **82 条** DexYCB Reference **100%（82/82）** 为 SPIDER `retarget/retarget_full` 中 `dexycb_lifted/sharpa`（**259 条**）的严格子集。
- SPIDER `retarget_full` 相对 DexX-Force 新增 **177 条** 独立的 `dexycb_lifted/sharpa` 连续人类示范轨迹，二者并集共 **259 条**。

---

## 2. 处理链路（Sharpa → Rysen APEX，无 3 关键帧简化）

1. **复用已有 Sharpa → Rysen APEX 重定向能力**（`src/rysen_data/grasp/sharpa_retarget.py` + `ApexDiffFK`）：
   - 解剖学 21 槽位映射：
     - 掌心：`right_hand_C_MC`
     - 拇指：`right_thumb_{MC, PP, DP, fingertip/tip}`
     - 食/中/无名/小指：`right_<finger>_{MCP_VL, MP, DP, fingertip/tip}`
   - 对 DexX-Force 82 条：直接读取 `teacher_reference.npz` 中的 `body_pos_w`（30 Hz）与 `object_pose`，按 `summary.json` 的 `table_z`（0.415 m）与桌面中心 `(0.45, 0.0)` 平移至 Rysen `table_z = 0.0` 坐标系。
   - 对 SPIDER 259 条：解析 `scene.xml`（剥离外置 mesh 后使用 MuJoCo `mj_kinematics` 前向运动学提取 Sharpa 28-DoF 对应的世界系关键点），并将 `floor z = -0.001` 对齐至 `table_z = 0.0`。
2. **保留完整时序运动**：
   - 使用 `retarget_keypoints_batch` 逐帧联合优化手腕 `wrist_pos(t), wrist_rv(t)` 与手指 `q16(t)`，并以 `50 Hz` 连续重采样（线性插值 + SLERP），不简化为 `pregrasp/grasp/squeeze` 三关键帧插值。
   - 仅依据连续物体高度 `obj_z(t) - obj_z(0)` 为帧打上 `approach / close / lift / hold` 阶段标签，以便 `metrics.py` 与 `rl_env.py` 兼容评测。

---

## 3. 已验证结果（`4090`, MuJoCo 4.0.1 + MuJoCo-Warp）

### 3.1 运动学轨迹 vs 物理优化轨迹（30 条 Pilot 对比）

| 来源轨迹 | 执行器 | 适配人类任务 / 物理 / 严格成功率 | 手腕位置 / 旋转误差 | 手指 MAE | 触觉覆盖 (`>0.05N` / 双区) | 有效数据吞吐 |
|---|---|---|---|---|---|---|
| SPIDER `trajectory_kinematic.npz` | PD Replay (`execute-scripted`) | **8/30 (26.67%)** | **5.65 mm / 3.83°** | **0.040 rad** | 63.33% / 26.67% | **8.27 valid fps (6.13 eps/min)** |
| SPIDER `trajectory_kinematic.npz` | `geom_only` RL Zero-Shot | **5/30 (16.67%)** | **7.78 mm / 5.24°** | **0.077 rad** | 53.33% / 16.67% | **4.76 valid fps (3.53 eps/min)** |
| SPIDER `trajectory_mjwp.npz` | PD Replay (`execute-scripted`) | **2/30 (6.67%)** | **17.51 mm / 8.38°** | **0.066 rad** | 66.67% / 6.67% | **2.07 valid fps (1.41 eps/min)** |
| SPIDER `trajectory_mjwp.npz` | `geom_only` RL Zero-Shot | **0/30 (0.00%)** | **19.21 mm / 7.97°** | **0.113 rad** | 63.33% / 0.00% | **0.00 valid fps** |

### 3.2 全量导入与 PD Replay 验证
- **DexX-Force DexYCB 82 条**（`data/runs/dexx_dexycb_82`）：重定向 `82/82`（`tip_mean = 3.02 mm`）；PD Replay 适配成功率 `8/82 (9.76%)`，手腕跟踪 `3.24 mm / 1.14°`，触觉 `>0.05N` 覆盖 `54/82 (65.85%)`，有效吞吐 `3.30 valid fps`。
- **SPIDER DexYCB 运动学 259 条**（`data/runs/spider_dexycb_259_kin`）：重定向 `259/259`（`tip_mean = 4.66 mm`）；PD Replay 适配成功率 `29/259 (11.20%)`（物理 `28/259 = 10.81%`，严格 `23/259 = 8.88%`），手腕跟踪 `8.78 mm / 5.01°`，触觉 `>0.05N` 覆盖 `147/259 (56.76%)`，有效吞吐 `3.60 valid fps`（`2,301` 有效帧 / `20,775` 总帧）。

### 3.3 统一 Reference Bank 与混合 PPO 训练
- **统一 Reference Bank**（`data/runs/unified_ref_bank/`）：共 **3,386** 条 Reference（`m1_smoke` 94 + `dexx_2954_retargeted` 2,951 + `dexx_dexycb_82` 82 + `spider_dexycb_259_kin` 259）。
- **混合 PPO 训练集与 RSI 状态池**（`data/runs/mixed_human_synth_ppo/`）：`94` 条合成 `m1_smoke` + `180` 条人类来源 `spider_dexycb_259_kin` = **274 条 Reference / 190 个物体**（适配 192 envs），使用未改动的 `--recipe dexx_geom_only` 进行 PPO Teacher 训练。
