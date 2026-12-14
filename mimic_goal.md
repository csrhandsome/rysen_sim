
第一阶段实现转笔，第二阶段实现魔方整体旋转，第三阶段实现真正的魔方单层旋转和连续复原。

# 一、整体技术方案

采用 MJLab + MuJoCo Warp + SuperMimic + Reference Motion + Residual RL 的技术路线。

This Mermaid diagram exceeds the terminal renderer's size limits.
flowchart TD
    A[参考动作数据] --> B[运动重定向 Retargeting]
    B --> C[Rysen Reference Motion]
    C --> D[物理可行性优化]
    D --> E[Reference State Pool]

    E --> F[MJLab GPU 并行仿真]
    G[Rysen Apex Hand] --> F
    H[Pen / Cube / Rubik] --> F

    F --> I[Replay Buffer]
    I --> J[World Model]
    J --> K[Imagination Rollout]
    K --> L[Actor + Critic]
    L --> F

    L --> M[转笔策略]
    L --> N[魔方重定向策略]
    L --> O[魔方拧动策略]

    N --> P[高层技能调度器]
    O --> P
    P --> Q[连续魔方操作]

核心思想是让策略学习如何维持和修正灵巧手操作过程中的接触关系，同时利用世界模型预测未来状态，提高训练效率。

# 二、目前仓库有哪些可以复用的东西

## 2.1 rysen_supermimic 现有实现

目前已经具备一些基础能力。

| 模块 | 当前实现 | 后续处理 |
|---|---|---|
| assets/apex.py | 官方 Apex Hand MJCF 加载 | 保留并扩展 |
| assets/hand.py | 16 个驱动关节及初始姿态 | 保留 |
| tasks/reorient/ | 刚体方块旋转 | 扩展为 GPU 并行任务 |
| rl/ppo.py | PPO 训练 | 保留作为基线 |
| rl/world_model.py | 多步动力学预测与 BPTT | 重构为通用世界模型 |
| rl/export.py | 策略导出 | 扩展多任务支持 |
| deploy/ | 策略推理与部署 | 保留并扩展 |
| cli.py | 训练命令入口 | 增加任务选择 |

其中一个比较大的问题是，当前 world_model.py 直接依赖 reorient 的观测维度。

from ..tasks.reorient.mdp import ACTION_SIZE, OBS_SIZE

JOINT_STATE_END = 2 * ACTION_SIZE
TARGET_END = 3 * ACTION_SIZE
CUBE_ROTATION_START = TARGET_END + 3
PHYSICS_END = OBS_SIZE - 6

这导致现有世界模型很难直接支持转笔和有内部关节的魔方。

后续需要把任务相关的状态定义、奖励计算和控制器逻辑从世界模型中独立出来。

## 2.2 复用你当前 git status 中的工作

我认为这部分改动非常有价值，尤其是 rysen_data 正在建设的数据生成、参考动作和强化学习能力。

| 当前改动 | 在新框架中的用途 |
|---|---|
| execution/state_pool.py | 参考状态初始化 RSI |
| execution/rl_teacher.py | 特权信息 Teacher 训练 |
| execution/rl_env.py | 强化学习环境设计参考 |
| execution/mapo.py | 后续多专家策略训练 |
| execution/diagnostics.py | 接触、掉落和稳定性诊断 |
| execution/swanlab_logger.py | SwanLab 实验管理 |
| grasp/dexx_retarget.py | 动作重定向设计参考 |
| grasp/sharpa_retarget.py | 跨灵巧手动作迁移参考 |
| grasp/qp_solver.py | 约束优化组件 |
| planning/motion_planner.py | 初始抓取和动作衔接 |
| human_hoi_reference_bank.md | 人手操作参考数据建设 |

特别是你现在的 state_pool.py，已经考虑了：

- 21 维完整手部关节状态。
- 16 维主动控制量。
- 手腕位姿及速度。
- 物体位姿及速度。
- 控制器状态。
- 触觉接触力。

这些都非常适合扩展到转笔任务的 Reference State Initialization。

不过当前状态池主要围绕 pregrasp → close → lift → hold 设计，需要增加周期运动相位、换指状态以及魔方内部关节状态。

建议保持三个目录的职责清晰。

rysen_data
    数据生成、动作重定向、参考轨迹、状态池

rysen_supermimic
    手内操作、世界模型、技能策略训练

rysen_0
    已有抓取任务及其他机器人任务

不需要把现有 rysen_data 重新实现一遍。

# 三、如何参考 Dex-Supermimic

参考仓库已经实现了三个任务。

| 参考任务 | 功能 | 迁移目标 |
|---|---|---|
| hand1-reorient | Wuji Hand 1 方块旋转 | Apex 方块旋转 |
| hand2-reorient | Wuji Hand 2 方块旋转 | Apex 多目标姿态控制 |
| hand2-pen-spin | Wuji Hand 2 转笔 | Apex 转笔 |

这里有一个很重要的区别。

Dex-Supermimic 的 Cube Reorientation 是整个刚体方块在手中旋转，并没有实现真正的魔方拧动。

因此我们需要在它的基础上增加一个可动的魔方物理模型，以及对应的分层控制策略。

另外，参考仓库中的转笔任务采用：

- 50 Hz 控制频率。
- 200 Hz 物理仿真。
- Reference Motion Tracking。
- Reference + Residual 控制器。
- World Model 多步预测。
- Actor、Critic 和 Failure Head。

其 Wuji Hand 2 策略输出为 20 维，而当前 Rysen Apex Hand 是 16 维主动控制。

所以可以迁移它的算法、任务设计和参考动作数据，但需要重新进行动作重定向和策略训练，不能直接加载 Wuji 的策略权重控制 Rysen。

重点参考以下文件：

- Pen Spin Task
- Pen Spin Environment
- Pen World Model Adapter
- Pen Spin 算法及张量说明

# 四、任务一：Rysen 转笔

这是我建议优先完成的任务。

## 4.1 训练流程

Wuji Pen Spin Motion / Human Motion
                 │
                 ▼
        提取手指与笔的运动关系
                 │
                 ▼
          Rysen Retargeting
                 │
                 ▼
         物理仿真与轨迹优化
                 │
                 ▼
          Reference Motion
                 │
                 ▼
       Reference State Pool
                 │
                 ▼
      Residual RL + SuperMimic
                 │
                 ▼
        Rysen Pen Spin Policy

## 4.2 笔的物理模型

优先复用 Dex-Supermimic 中的笔资产。

third_party/Dex-Supermimic/src/dex_supermimic/
    assets/resources/aruco_pen250/

同时增加一个简单的参数化笔模型，便于课程学习。

初始参数建议如下，后续根据 Rysen 手指尺寸及仿真结果调整。

| 参数 | 初始设置 |
|---|---:|
| 笔长度 | 180～250 mm |
| 笔半径 | 5～9 mm |
| 笔质量 | 10～25 g |
| 摩擦系数 | 0.6～1.5 |
| 控制频率 | 50 Hz |
| 物理频率 | 200 Hz 起步 |
| Episode | 5～10 s |

笔的两端可以增加独立配重，后续训练不同转动惯量下的泛化能力。

物理频率需要通过高速旋转时的接触稳定性测试决定是否进一步提高。

## 4.3 动作重定向

这是整个转笔任务最关键的部分。

Wuji 和 Rysen 的手指长度、运动范围、自由度及关节耦合关系不同，简单复制关节角度很容易造成笔和手指穿透，或者换指时直接掉笔。

建议采用 物体中心的动作重定向（Object-Centric Retargeting）。

对于每一帧参考动作，提取：

- 笔的位置和朝向。
- 笔的线速度和角速度。
- 五个指尖相对于笔的位置。
- 手指与笔的接触关系。
- 手掌相对于笔的位置。

然后求解 Rysen 的关节姿态。

\[
q_t^*=\arg\min_q
\left(
w_f L_{\mathrm{finger}}
+w_c L_{\mathrm{contact}}
+w_p L_{\mathrm{penetration}}
+w_s L_{\mathrm{smooth}}
+w_r L_{\mathrm{regularization}}
\right)
\]

其中：

| 损失 | 作用 |
|---|---|
| L_{finger} | 保持指尖和笔的相对位置 |
| L_{contact} | 保持关键接触关系 |
| Lₚₑₙₑₜᵣₐₜᵢₒₙ | 避免手指与笔穿透 |
| Lₛₘₒₒₜₕ | 保证连续动作平滑 |
| L_{regularization} | 避免不自然的关节姿态 |

优化过程需要显式考虑 Rysen 的关节限制、主动驱动和被动耦合关系。

完成几何重定向后，还需要在 MuJoCo 中进行物理回放和动力学修正，筛选能够稳定执行的轨迹片段。

## 4.4 Reference Motion 数据结构

建议统一使用 .npz 保存。

@dataclass
class PenSpinReference:
    time: np.ndarray             # [T]
    phase: np.ndarray            # [T]

    hand_qpos: np.ndarray        # [T, 21]
    hand_qvel: np.ndarray        # [T, 21]
    hand_ctrl: np.ndarray        # [T, 16]

    pen_pos: np.ndarray          # [T, 3]
    pen_quat: np.ndarray         # [T, 4]
    pen_linvel: np.ndarray       # [T, 3]
    pen_angvel: np.ndarray       # [T, 3]

    fingertip_pos: np.ndarray    # [T, 5, 3]
    contact_mask: np.ndarray     # [T, 5]

其中完整关节顺序需要与 rysen_data 的 canonical joint order 进行校验。

通过这个统一格式，后续可以接入多种动作来源。

- Dex-Supermimic 上游转笔数据。
- 人手 HOI 数据。
- 动作捕捉数据。
- 自己通过优化生成的转笔动作。
- 训练成功的模型产生的轨迹。

## 4.5 控制器

建议使用参考动作加残差控制。

uₜ = clip ( uₜʳᵉᶠ+α aₜ, uₘᵢₙ,uₘₐₓ )

其中：

- uₜʳᵉᶠ 为参考动作。
- aₜ 为策略输出的 16 维残差。
- α 为动作修正幅度。

再经过 EMA 平滑和速度限制。

residual = torch.tanh(action) * residual_scale

target = reference_ctrl + residual

target = torch.clamp(
    target,
    joint_lower,
    joint_upper,
)

ctrl = ema_alpha * target + (1 - ema_alpha) * prev_ctrl

这样策略可以集中学习：

- 如何避免笔滑落。
- 什么时候松开某根手指。
- 什么时候接住笔。
- 如何补偿摩擦力和惯性差异。
- 如何从轻微偏离参考动作的状态恢复。

## 4.6 观测空间

建议采用 Asymmetric Actor-Critic。

### Actor

使用未来有可能在真实机器人上获得的信息。

| 观测 | 维度 |
|---|---:|
| 主动关节位置 | 16 |
| 主动关节速度 | 16 |
| 上一次控制目标 | 16 |
| 当前参考控制目标 | 16 |
| 未来两个参考控制目标 | 32 |
| 笔的位置 | 3 |
| 笔的姿态 6D | 6 |
| 笔的线速度 | 3 |
| 笔的角速度 | 3 |
| 动作相位 sin/cos | 2 |
| 五指触觉汇总 | 5 |
| 合计 | 118 |

这里的 118 维是建议的第一版设计，实际维度由环境配置自动生成。真实部署时，笔的状态需要视觉追踪或状态估计器提供。

### Critic

增加仿真中的特权信息。

- 全部关节状态。
- 各指节接触力。
- 笔的真实位姿和速度。
- 笔的质量和转动惯量。
- 摩擦系数。
- 电机控制参数。
- 参考轨迹误差。
- 接触点位置。

触觉消融实验按第 7.4 节定义 Student 输入。实验中移除上表的五指触觉汇总，避免 Baseline 获得触觉信息。

## 4.7 奖励函数

转笔的奖励不能只考虑角速度，否则可能出现策略直接把笔甩出去获取奖励的情况。

建议采用如下初始权重。

| Reward | 初始权重 | 目标 |
|---|---:|---|
| Pen position tracking | 2.0 | 跟踪笔的运动中心 |
| Pen orientation tracking | 3.0 | 跟踪参考姿态 |
| Angular velocity tracking | 1.5 | 保持正确旋转速度 |
| Hand pose tracking | 1.0 | 保持参考手型 |
| Fingertip tracking | 1.5 | 保持换指动作 |
| Contact tracking | 1.0 | 学习接触时序 |
| Spin progress | 2.0 | 鼓励有效旋转 |
| Action smoothness | -0.05 | 控制平滑 |
| Energy | -0.01 | 降低能耗 |
| Excessive contact force | -0.1 | 限制过大接触力 |
| Drop | -10.0 | 防止掉笔 |

其中 Spin progress 应根据参考旋转轴、笔的位置和有效抓持区域共同计算，并允许参考动作中的短暂脱离接触。

对于普通对称圆柱笔，还需要区分笔绕自身长轴的自旋与笔绕手指的转动，避免错误统计旋转圈数。

## 4.8 课程学习

我建议分阶段训练。

| 阶段 | 任务 | 建议晋级条件 |
|---|---|---|
| Stage 0 | 稳定夹笔 | 5 秒不掉落 |
| Stage 1 | 笔姿态微调 | 完成 ±30° 跟踪 |
| Stage 2 | 局部换指 | 完成一次接触转移 |
| Stage 3 | 半圈旋转 | 完成 180° |
| Stage 4 | 单圈旋转 | 完成 360° 并重新稳定 |
| Stage 5 | 连续旋转 | 连续完成 3 圈 |
| Stage 6 | 泛化训练 | 随机质量、摩擦及扰动 |

训练时配合 RSI，从参考轨迹的不同阶段初始化。

Reference Motion

0%       25%       50%       75%       100%
│─────────│─────────│─────────│─────────│
夹笔      推动      换指      接笔       复位
↑         ↑         ↑         ↑
随机从这些物理有效状态开始训练

这能够减少策略每次都需要从初始夹笔状态探索到后半段动作的困难。

# 五、任务二：Rysen 拧魔方

我建议把这个任务拆成三个逐步增加难度的子任务。

## 5.1 Cube Reorientation — 魔方整体旋转

这个任务可以直接基于现有的 tasks/reorient 继续开发。

当前配置已经支持：

cube_edge = 0.05
cube_mass = 0.10
yaw_degrees = 90.0
control_hz = 50

后续扩展为：

- X/Y/Z 三个方向旋转。
- 任意目标四元数。
- 连续目标姿态更新。
- 保持抓持并连续旋转。
- 多种方块尺寸和质量。

输入目标姿态，输出 16 维手指驱动目标。

当前方块姿态 + 目标姿态 + 手部状态
                 │
                 ▼
        Reorientation Policy
                 │
                 ▼
            16D Action

这个模型主要负责把魔方需要拧动的某一面调整到适合手指操作的位置。

## 5.2 Rubik Face Turn — 真正的单层旋转

这里需要新增一个具有内部运动自由度的魔方资产。

第一版建议先实现 单轴可转动魔方。

          ┌─────┬─────┬─────┐
          │     │     │     │
          ├─────┼─────┼─────┤
          │     │     │     │  ← 可旋转层
          ├─────┼─────┼─────┤
          │     │     │     │
          └─────┴─────┴─────┘
                    ↻
           Internal Hinge Joint
                    │
             固定其余两层

物理模型由两个主要刚体组成。

rubik_base
    ├── freejoint
    ├── lower_two_layers
    └── top_layer
          └── hinge_joint

内部转轴引入：

- 摩擦阻力。
- 阻尼。
- 每 90° 的定位效果。
- 静摩擦和启动阻力。
- 每层独立碰撞几何体。

策略必须通过实际手指接触产生相对转矩。内部转轴不会接受策略直接驱动。

训练目标如下。

θ_{target} ∈ {-90^{∘},90^{∘},180^{∘}}

奖励函数重点关注：

| Reward | 目标 |
|---|---|
| Face angle tracking | 目标层旋转至指定角度 |
| Base stability | 保持其余两层稳定 |
| Grasp stability | 避免魔方掉落 |
| Contact distribution | 建立合理的支撑和施力接触 |
| Alignment | 完成后对齐魔方 |
| Action smoothness | 避免冲击动作 |

这个任务可以先验证 Rysen 在固定手腕条件下是否具有足够的对指能力和接触力矩。

## 5.3 完整魔方操作

完成单轴任务后，再实现可以改变旋转面的魔方模型。

真正的 3×3×3 魔方存在 26 个外部块以及内部约束，不同面共享角块和棱块。

因此不能简单地给六个面分别添加六个相互独立的 hinge joint，否则会产生错误的物理拓扑。

建议分两步实现。

| 方案 | 用途 |
|---|---|
| 动态分层魔方模型 | 大规模 GPU 策略训练 |
| 高保真多刚体魔方模型 | 最终物理验证 |

动态分层模型在每次完成并对齐一个 90° 转动后，更新魔方块排列及下一次可动层的约束关系。需要先验证 MuJoCo Warp 对这种约束更新方式的支持和并行效率。

高保真模型则用于验证训练出来的动作能否在更真实的魔方机构中执行。

# 六、多个模型应该如何分配

我建议采用 独立技能策略 + 分层调度，后续有需要再引入你已经在开发的 MAPO。

┌────────────────────────┐
│ Task Command           │
│                        ├─────┐
└────────────────────────┘     │
                               │
                               │
┌────────────────────────┐     │
│ Skill Manager          │     │
│                        ├◄────┘
│                        ├───────┐
│                        ├───────╪─┐
│                        ├───────╪─╪─┐
│                        ├───────╪─╪─╪─┐
│                        ├◄──────╪─╪─╪─╪─────────────┐
└────────────────────────┘       │ │ │ │             │
                                 │ │ │ │             │
                                 │ │ │ │             │
┌────────────────────────┐       │ │ │ │             │
│ Pen Spin Policy        │       │ │ │ │             │
│                        ├◄──────┘ │ │ │             │
│                        ├─────────╪─╪─╪─┐           │
└────────────────────────┘         │ │ │ │           │
                                   │ │ │ │           │
                                   │ │ │ │           │
┌────────────────────────┐         │ │ │ │           │
│ Cube Reorient Policy   │         │ │ │ │           │
│                        ├◄────────┘ │ │ │           │
│                        ├───────────╪─╪─╪─┐         │
└────────────────────────┘           │ │ │ │         │
                                     │ │ │ │         │
                                     │ │ │ │         │
┌────────────────────────┐           │ │ │ │         │
│ Rubik Face Turn Policy │           │ │ │ │         │
│                        ├◄──────────┘ │ │ │         │
│                        ├─────────────╪─╪─╪─┐       │
└────────────────────────┘             │ │ │ │       │
                                       │ │ │ │       │
                                       │ │ │ │       │
┌────────────────────────┐             │ │ │ │       │
│ Recovery Policy        │             │ │ │ │       │
│                        ├◄────────────┘ │ │ │       │
│                        ├───────────────╪─╪─╪─┐     │
└────────────────────────┘               │ │ │ │     │
                                         │ │ │ │     │
                                         │ │ │ │     │
┌────────────────────────┐               │ │ │ │     │
│ 统一关节控制器         │               │ │ │ │     │
│                        ├◄──────────────┘ │ │ │     │
│                        ├◄────────────────┘ │ │     │
│                        ├◄──────────────────┘ │     │
│                        ├◄────────────────────┘     │
│                        ├───────────────────────┐   │
└────────────────────────┘                       │   │
                                                 │   │
                                                 │   │
┌────────────────────────┐                       │   │
│ Rysen Apex Hand        │                       │   │
│                        ├◄──────────────────────┘   │
│                        ├─────────────────────────┐ │
└────────────────────────┘                         │ │
                                                   │ │
                                                   │ │
┌────────────────────────┐                         │ │
│ 视觉与触觉反馈         │                         │ │
│                        ├◄────────────────────────┘ │
│                        ├───────────────────────────┘
└────────────────────────┘

初期训练三个主要模型即可。

| 模型 | 输入目标 | 输出 | 算法 |
|---|---|---|---|
| PenSpin | 参考运动及相位 | 16D 残差 | SuperMimic |
| CubeReorient | 目标四元数 | 16D 关节目标 | PPO → SuperMimic |
| RubikTurn | 目标面旋转角度 | 16D 动作 | PPO → SuperMimic |
| Recovery（后续） | 恢复稳定抓取 | 16D 动作 | PPO |
| Skill Selector（后续） | 任务状态 | 技能编号 | 规则 → MAPO |

每个技能模型先独立训练自己的 World Model、Actor 和 Critic。

后期可以研究共享手部编码器、技能蒸馏或者 MoE。

### 魔方复原的高层逻辑

魔方完整复原可以采用传统求解器生成动作序列，强化学习负责执行物理操作。

例如求解器给出：

R U R' U' F2

调度器执行：

R
 ├── Reorient：将右面调整到操作位置
 ├── Stabilize：保持抓持
 ├── FaceTurn：顺时针旋转 90°
 └── Verify：检查旋转结果

U
 ├── Reorient：将上面调整到操作位置
 ├── Stabilize
 ├── FaceTurn
 └── Verify

整个过程中维护魔方逻辑状态和实际世界姿态之间的对应关系。

这样能够将魔方组合求解与灵巧手物理操作分开处理。

# 七、SuperMimic 世界模型设计

这是整个框架值得重点投入的部分。

建议按照 Dex-Supermimic 的架构重构现有 rl/world_model.py。

This Mermaid diagram doesn't fit the current terminal width.
flowchart LR
    A[真实仿真 Rollout] --> B[Replay Buffer]
    B --> C[World Model Training]

    C --> D[Dynamics Model]
    C --> E[Contact Head]
    C --> F[Failure Head]

    G[Actor] --> H[Predicted Action]
    H --> D
    D --> I[Predicted Next State]
    I --> J[Analytic Reward]
    I --> K[Critic]
    J --> L[BPTT]
    K --> L
    L --> G

## 7.1 World Model

学习以下动力学映射。

x̂ₜ₊₁ = f_{θ}(xₜ,uₜ,ξ)

其中：

- xₜ 为当前物理状态。
- uₜ 为实际控制指令。
- ξ 为质量、摩擦、电机增益等环境参数。

预测内容包括：

@dataclass
class DynamicsPrediction:
    hand_qpos: Tensor
    hand_qvel: Tensor

    object_pos: Tensor
    object_rot6d: Tensor
    object_linvel: Tensor
    object_angvel: Tensor

    internal_joint_pos: Tensor
    internal_joint_vel: Tensor

    contact_logits: Tensor
    failure_logits: Tensor

转笔、方块旋转和魔方旋转通过不同的 Task Adapter 使用对应的状态字段。

## 7.2 不需要通过网络预测的部分

以下内容直接按照确定性逻辑更新：

- Reference motion 的下一帧。
- 动作相位。
- EMA 控制器状态。
- 关节目标限制。
- 任务目标。
- 课程学习阶段。

这也是参考仓库中值得保留的设计。

## 7.3 训练配置建议

考虑你目前使用的是单张 RTX 4090，建议从较小配置开始。

| 参数 | 初始值 | 后续扩展 |
|---|---:|---:|
| 并行环境数 | 256 | 1024～4096 |
| Actor | 256×256×128 | 512×512×256 |
| Critic | 512×512×256 | 1024×512×256 |
| World Model | 512×512×512 | 1024×1024×1024 |
| Imagination Horizon | 4 | 8～16 |
| Replay Buffer | 100k | 500k～1M |
| Learning Rate | 3e-4 | 按实验调整 |
| Control Frequency | 50 Hz | 50 Hz |

这些是初始实验参数，实际并行规模需要在 4090 上测量显存占用、仿真吞吐量和接触稳定性。

## 7.4 Tactile Encoder 实验目标

先在转笔任务上回答两个问题：加入触觉能否减少换指时掉笔？使用相同触觉数据时，CNN 能否比 MLP 提高连续转笔成功率？随后在魔方单层旋转任务上复用这套实验设计。

| 实验 | World Model | Teacher | Student 触觉输入与编码方式 |
|---|---|---|---|
| Baseline | Frozen | Frozen | 无触觉 |
| Exp 1 | Frozen | Frozen | MLP，输入展平的 619 点法向力 |
| Exp 2 | Frozen | Frozen | CNN，按触觉垫内的测点空间布局卷积，再融合各垫特征 |

### 复用已有仿真触觉

沿用 [Rysen 触觉传感器](src/rysen_0/sensors/tactile.py) 和 [Grasp Lift 观测配置](src/rysen_0/tasks/grasp_lift/env_cfg.py) 的采集方式。Apex 右手有 16 个触觉垫，覆盖掌心和五指。接入新任务时，核对物体碰撞匹配、619 个测点的顺序、力的单位及归一化。用无接触和指定指尖接触两种场景检查读数。

保存编码前的逐点法向力及测点名称。MLP 和 CNN 使用相同的采样时刻、历史长度、归一化和输出维度。CNN 需先核实测点坐标映射，对填充位置加掩码，避免将编号相邻的测点误当成空间邻居。

### 冻结与训练边界

每个任务先用仿真特权状态训练 World Model 和 Teacher。动力学、奖励、终止预测及 Teacher 均不依赖 Student 的触觉特征。同一任务的三组实验加载并冻结同一套 World Model 和 Teacher 权重，只训练 Student 和对应的 Encoder。Student 从仿真采集的观测和 Teacher 动作进行蒸馏，无需在想象轨迹中生成触觉。

更换 Encoder 时复用原 World Model。若更改物理状态或动作定义，需重新检查权重兼容性。若新策略产生训练集未覆盖的接触行为，先评估多步预测误差，再决定是否微调。

### 评估

三组共享非触觉观测、示范数据、训练预算和评估初始状态。Baseline 同时屏蔽逐点触觉、触觉垫汇总和接触标志，保留相同的碰撞物理。记录各组参数量和推理延迟，并按相同的多组随机种子报告均值与标准差。转笔比较换指掉落率、连续三圈成功率和有效圈数，魔方比较单层旋转成功率及角度误差。

# 八、建议的代码目录结构

所有主要实现放在你指定的 src/rysen_supermimic 下。

src/rysen_supermimic/
├── __init__.py
├── cli.py
├── registry.py
├── train_config.py
│
├── assets/
│   ├── hand.py
│   ├── apex.py
│   ├── apex_mjlab.py
│   ├── pen.py
│   ├── cube.py
│   ├── rubik.py
│   └── resources/
│       ├── pen/
│       └── rubik/
│
├── common/
│   ├── controllers.py
│   ├── observations.py
│   ├── contacts.py
│   ├── tactile.py
│   ├── rotations.py
│   ├── randomization.py
│   └── metrics.py
│
├── motion/
│   ├── reference.py
│   ├── motion_library.py
│   ├── retarget.py
│   ├── contact_optimizer.py
│   ├── state_pool.py
│   └── validate.py
│
├── tasks/
│   ├── reorient/              # 保留已有实现
│   │
│   ├── pen_spin/
│   │   ├── task.py
│   │   ├── env_cfg.py
│   │   ├── adapter.py
│   │   ├── curriculum.py
│   │   └── mdp/
│   │       ├── actions.py
│   │       ├── commands.py
│   │       ├── observations.py
│   │       ├── rewards.py
│   │       ├── events.py
│   │       └── terminations.py
│   │
│   ├── cube_reorient/
│   │   ├── task.py
│   │   ├── env_cfg.py
│   │   ├── adapter.py
│   │   └── mdp/
│   │
│   └── rubik_turn/
│       ├── task.py
│       ├── env_cfg.py
│       ├── adapter.py
│       ├── cube_state.py
│       └── mdp/
│
├── rl/
│   ├── ppo.py
│   ├── world_model.py
│   ├── export.py
│   └── supermimic/
│       ├── runner.py
│       ├── actor.py
│       ├── critic.py
│       ├── dynamics.py
│       ├── failure_head.py
│       ├── replay.py
│       ├── imagination.py
│       ├── task_adapter.py
│       └── losses.py
│
├── skills/
│   ├── manager.py
│   ├── recovery.py
│   ├── rubik_solver.py
│   └── transition.py
│
├── evaluation/
│   ├── evaluate.py
│   ├── diagnostics.py
│   ├── record.py
│   └── benchmark.py
│
└── deploy/
    ├── policy.py
    ├── run.py
    └── skill_runner.py

训练配置建议放在：

config/train/supermimic/
├── pen_spin.yaml
├── cube_reorient.yaml
├── rubik_turn.yaml
├── world_model.yaml
└── domain_randomization.yaml

开发过程中保留现有的 rysen-reorient 命令，避免影响之前的实验。

# 九、最终使用方式

建议新增统一 CLI，以下是计划实现的命令接口。

### 1. 准备转笔参考数据

uv run --project env/mjlab rysen-sm motion download \
    --task pen-spin

### 2. 动作重定向

uv run --project env/mjlab rysen-sm motion retarget \
    --task pen-spin \
    --source wuji-hand2 \
    --target apex-right

### 3. 物理回放与验证

uv run --project env/mjlab rysen-sm motion validate \
    --task pen-spin \
    --video

### 4. 训练转笔

uv run --project env/mjlab rysen-sm train \
    --task pen-spin \
    --algorithm supermimic \
    --num-envs 1024 \
    --logger swanlab

### 5. 训练方块旋转

uv run --project env/mjlab rysen-sm train \
    --task cube-reorient \
    --algorithm supermimic \
    --num-envs 1024

### 6. 训练魔方单层旋转

uv run --project env/mjlab rysen-sm train \
    --task rubik-turn \
    --algorithm supermimic \
    --num-envs 1024

### 7. 模型回放

uv run --project env/mjlab rysen-sm play \
    --task pen-spin \
    --checkpoint logs/pen-spin/best.pt \
    --viewer viser

所有运行和验证均遵循仓库要求，在 4090 远端完成。

# 十、训练评估指标

建议直接接入你当前正在实现的 SwanLab 日志系统。

### 转笔任务

| 指标 | 含义 |
|---|---|
| spin/complete_turns | 有效完成圈数 |
| spin/continuous_turns | 最大连续圈数 |
| spin/rotation_speed | 有效旋转速度 |
| spin/drop_rate | 掉笔率 |
| spin/position_error | 笔位置跟踪误差 |
| spin/orientation_error | 笔姿态跟踪误差 |
| spin/contact_accuracy | 接触时序准确率 |
| spin/success_rate | 完整转笔成功率 |

### 魔方任务

| 指标 | 含义 |
|---|---|
| cube/reorientation_success | 整体旋转成功率 |
| rubik/face_turn_success | 单层旋转成功率 |
| rubik/angle_error | 单层旋转角度误差 |
| rubik/base_drift | 支撑部分漂移量 |
| rubik/sequence_length | 连续成功操作次数 |
| rubik/drop_rate | 掉落率 |

### 世界模型

| 指标 | 含义 |
|---|---|
| wm/one_step_error | 单步预测误差 |
| wm/multi_step_error | 多步预测误差 |
| wm/contact_f1 | 接触预测准确性 |
| wm/failure_auc | 失败预测能力 |
| wm/rotation_error | 姿态预测误差 |

世界模型需要同时评估真实仿真中的策略表现，防止策略利用世界模型的预测误差获得虚假的高奖励。

# 十一、具体开发顺序

我建议按照下面的顺序落地。

| 阶段 | 开发内容 | 验收结果 |
|---|---|---|
| P0 | MJLab Apex Hand 环境 | GPU 并行仿真正常，关节映射正确 |
| P1 | Pen 资产和接触检测 | 可以稳定夹笔 |
| P2 | Reference Motion 和 Retargeting | 可以回放 Rysen 转笔参考动作 |
| P3 | RSI 和 Residual PPO | 完成至少一次有效换指及旋转 |
| P4 | SuperMimic World Model | 多步预测及策略训练正常 |
| P5 | 完整转笔训练 | 单圈及连续转笔 |
| P6 | Cube Reorientation | 连续完成多个目标姿态 |
| P7 | 单轴 Rubik Turn | 正反方向拧动 90° |
| P8 | 多面魔方及技能调度 | 连续执行魔方操作序列 |
| P9 | MAPO、蒸馏和 Sim2Real | 多技能融合及部署验证 |

# 十二、我的最终建议

优先把转笔做通，同时建设后续魔方任务可以直接复用的训练框架。

第一版技术选型如下。

| 项目 | 选择 |
|---|---|
| 灵巧手 | Rysen Apex Hand Right |
| 仿真框架 | MJLab + MuJoCo Warp |
| 训练设备 | 远端 RTX 4090 |
| 参考实现 | Dex-Supermimic |
| 动作数据 | Wuji Pen Spin Motion |
| 动作迁移 | Object-Centric Retargeting |
| 控制方式 | Reference + Residual |
| 初始化 | Reference State Initialization |
| 基线算法 | PPO |
| 核心算法 | SuperMimic |
| 多技能扩展 | MAPO / Hierarchical Policy |
| 实验管理 | SwanLab |

我认为目前最大的技术风险是 Wuji 转笔轨迹迁移到 Rysen 后的物理可行性。因此第一批开发应该重点完成笔资产、动作重定向、接触优化、参考状态池和物理回放，再进行大规模强化学习训练。

最终期望得到三个可以独立使用的模型。

checkpoints/
├── apex_pen_spin.pt
├── apex_cube_reorient.pt
└── apex_rubik_turn.pt

后续通过统一的技能管理器进行组合，就可以逐步实现连续转笔、手中旋转魔方以及真正的魔方拧动。

本次完成的是基于现有仓库源码的实现方案设计，尚未修改代码或启动远端训练。上述训练参数和成功标准均为建议值，实际可行性需要在 4090 上验证。
