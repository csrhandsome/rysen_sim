# Native Rysen APEX Visual-Tactile Interaction Data Production Pipeline Architecture (`dexonomy-data`)

This document records the architecture, reference project audits, native Rysen APEX MuJoCo-Warp specifications, and empirical iteration log for the **`dexonomy-data`** branch.

## Branch Scope & Naming Convention

All work on `dexonomy-data` focuses exclusively on **Dexonomy-to-Rysen visual-tactile interaction data processing**, organized into **two decoupled parts**:

1. **Part 1 — Interpolation & Scripted Physical Execution** (already committed baseline):
   - Stage A (`ObjectRegistry`, `GraspTaxonomyRegistry`) -> Stage B (`NativeApexGraspSynthesizer`) -> Stage C (8-stage SE(3) + 16-DoF minimum-jerk/SLERP motion planner) -> D1 `ScriptedExecutor` (open-loop reference tracking under full native physics).
2. **Part 2 — RL-Based Physical Data Collection** (scalable closed-loop interaction generator):
   - D2 `MultiObjectTrackingEnv` + `PhysicsStatePool` + asymmetric privileged PPO Teacher + `RLTrackingExecutor` (`execute-rl`) producing paired `(reference, physical execution)` trajectories under contact/perturbation diversity.

> **Iteration Naming Convention**: Do **not** label ongoing iterations as `V1`, `V2`, `V3` (`V几`). Name experiments descriptively by mechanism/configuration (e.g., `t0_baseline`, `pregrasp_rsi`, `phys_rsi`, future `dr_mass_friction`, etc.) and append results chronologically to **Section 6.2 (RL Data Collection Iteration Log)** below.

---

## 1. License & Usage Matrix

| Component / Source | Path / URL | Verified License | Usage Scope & Constraints |
|---|---|---|---|
| **Rysen APEX Hand Assets** | `third_party/rysen-description` | **Apache-2.0** | Free to use, modify, redistribute with notice. Source of truth: `apex_hand/urdf/`, compiled MJCF `apex_hand/mjcf/`. |
| **Rysen SDK & Docs** | `third_party/rysen-sdk` | **BSD-3-Clause** | Free to use with copyright retention. Hardware MIT gains and tactile specs referenced. |
| **mjlab** | `third_party/mjlab` | **Apache-2.0** | `mjlab 1.6.0` + `mujoco 4.0.1` + `mujoco_warp 4.0.1`. |
| **Dexonomy** | `third_party/Dexonomy`, `JiayiChenPKU/Dexonomy` | **CC BY-NC 4.0** | **Non-commercial research only.** Grasp taxonomy, Warp matcher, and GraspADMM patterns. |
| **DGN_5k Object Assets** | `assets/objects/DGN_5k` | **CC BY-NC 4.0** (Dexonomy) + Upstream | Upstream subsets: ShapeNetCore (`core_*`, ShapeNet Terms), ShapeNetSem (`sem_*`, ShapeNet Terms), MuJoCo Scanned Objects / GSO (`mujoco_*`, **CC BY 4.0**), DDG (`ddg_*`, YCB/KIT/BigBIRD/GD). Strictly non-commercial when bundled with ShapeNet/Dexonomy. |
| **DexCraft** | `third_party/DexCraft` | **No top-level license** (All rights reserved; bundled Shadow Apache-2.0/BSD-3-Clause, LEAP MIT) | Do **not** copy DexCraft Python code verbatim. Stage C motion planning is implemented clean-room in `src/rysen_data/planning/`. |
| **dexx_lab (Dex-X)** | `third_party/dexx_lab` | **MIT** (project) + **BSD-3-Clause** (IsaacLab/rsl_rl) | `data/robotool_batch` is MANO-derived (non-commercial); `tools/sysid` SAGE files have unconfirmed license (do not copy). Architectural patterns & schema conventions adapted cleanly. |
| **DexX-Force** | `Ruoqu/DexX-Force` (HuggingFace) | **Inherited source licenses** (CC BY-NC 4.0 for Dexonomy/DexYCB) | `FORMAT.md` schema & conventions referenced for paired reference/execution layout. |

---

## 2. Reference Project Module Breakdown

### 2.1 Dexonomy (`third_party/Dexonomy`)
- **Publicly released**: `dexonomy/op/{convert_template,gen_init,gen_grasp,gen_grasp_admm,eval_data,compute_stats}.py`, `dexonomy/sim/mujoco_env.py`, `dexonomy/qp/{qp_single,qp_batched}.py`, `dexonomy/util/{warp_util,torch_util,np_util,traj_util}.py`, 36 Shadow templates (`33` Feix types + `3` custom).
- **Missing / unreleased**: Uninitialized `third_party/mujoco_menagerie` and `third_party/BODex` submodules; `assets/hand/inspire/` absent; GUI template annotation tool unreleased; `scene_cfg` only includes `floating/` (tabletop/clutter/articulated `scene_cfg` are TODO).
- **Reused vs. Newly Built**:
  - Reused directly: `DGN_5k` objects (`processed_data`, `scene_cfg`, `valid_split`), Warp GPU closest-point & ray-segment collision (`dexonomy/util/warp_util.py` with Warp >= 1.12 `wp.torch` shim).
  - Built cleanly for APEX: `GraspTaxonomyRegistry` (12 native Rysen APEX templates anchored on `right_*_tactile*` pads), pure-PyTorch/SciPy force-closure QP (`src/rysen_data/grasp/qp_solver.py`, zero `qpsolvers`/`clarabel` dependency), and coupling-aware `squeeze` + native physics validation (`src/rysen_data/grasp/native_synth.py`).

### 2.2 DexCraft (`third_party/DexCraft`)
- **Publicly released**: ManiSkill3/SAPIEN3 environments (`ShadowGrasp-v1`, 6 tool-use envs), `dexcraft/dexonomy.py`, `scripts/dexonomy/{replay_grasp,collect_dataset}.py` (`mplib` screw/pose planner).
- **Missing / unreleased**: All policy, pretraining, fine-tuning, and evaluation code (`G2D-Pretrain`). Note: `ShadowGrasp-v1` disables object gravity and truncates on slip rather than testing sustained gravity lift.
- **Reused vs. Newly Built**: Zero code copied due to missing license. Clean-room Stage C 8-stage SE(3) + finger minimum-jerk/SLERP planner (`src/rysen_data/planning/`) with object-free approach collision avoidance (`SceneCollisionChecker`), contact-enabled close/squeeze/lift/hold/transfer, and real gravity execution.

### 2.3 Dex-X / DexX-Force (`third_party/dexx_lab`, `FORMAT.md`)
- **Publicly released**: `scripts/retarget.py` (2-stage Adam IK via `pytorch_kinematics`), `scripts/train_teacher.py` (Asymmetric PPO), `franka_sharpa_force_*env*.py`, `scripts/collect_reference_rollouts.py`, 4 sample demos, `FORMAT.md`.
- **Missing / unreleased**: Full 10K trajectory generator/dataset inside `dexx_lab`, upstream monocular MANO/pose pipeline, Sharpa tactile UV map (uses 5 synthetic elastomer offsets). Note: `retarget.py` contact-optimization vars are dead/unused, `priv_info_buf.zero_()` erases friction/mass/COM every step, and `collect_reference_rollouts.py` does not record tactile forces.
- **Adopted & Improved**:
  - Adopted `S = T + 1`, `state[k] -> action[k] -> state[k+1]` alignment, paired reference + execution archiving (`manifest.jsonl` + `.npz`), and dual object-filtered vs net tactile/force channels.
  - Upgraded to native Rysen APEX 619 tactile taxels + 16 pad forces + 5 finger forces + 6D wrist constraint wrench + 16D actuator forces + 27D generalized torques in `mujoco_warp 4.0.1`.

---

## 3. Native Rysen APEX Hand & MuJoCo-Warp Specification

Source MJCF: `third_party/rysen-description/apex_hand/mjcf/apex_hand_right/apex_hand_right_convex_decomp_tactile.xml` (unmodified vendor parameters: `timestep=0.002` s / 500 Hz, `integrator="implicitfast"`, `cone="elliptic"`).

### 3.1 Joints, Couplings & Actuators
- **21 hand joints** (`16` active + `5` coupled mimic):
  - **Thumb (5 joints, 4 active)**: `right_thumb_j0` `[0, 1.5707]`, `right_thumb_j1` `[-0.1745, 1.0471]`, `right_thumb_j2` `[0, 1.3960]`, `right_thumb_j3` `[-0.3490, 1.3960]` (**pull-only** `forcerange="0 1"` + return spring `k=0.017192`), `right_thumb_j4` (`[-0.3490, 1.3960]`, **coupled `j4 = j3`**).
  - **Index / Middle / Ring / Pinky (4 joints each = 16 joints, 3 active each = 12 active)**:
    - `*_j0` (MCP abd): `[-0.4363, 0.4363]` rad
    - `*_j1` (MCP flex): `[-0.3490, 1.5707]` rad
    - `*_j2` (PIP flex): `[-0.0872, 1.7453]` rad (**pull-only** `forcerange="0 1"` + return spring `k=0.016371`)
    - `*_j3` (DIP flex): `[-0.0872, 1.7453]` rad (**coupled `j3 = j2`**)
- **Actuators**: 16 `<position>` actuators (`kp=20.0`, `kv=0.17`). `forcerange`: `thumb_j0 [-1.2, 1.2]`, `thumb_j1 [-0.6, 0.6]`, `thumb_j2 [-2.3, 2.3]`, `*_j0 [-2.0, 2.0]`, `*_j1 [-3.2, 3.2]`, and all 5 distal drivers (`thumb_j3`, `*_j2`) `[0.0, 1.0]` N·m.
- **5 Equalities**: `<equality><joint>` with `polycoef="0 1 0 0 0"`, `solref="0.002 1"`, `solimp="0.999 0.9999 1e-05 0.5 2"`.
- **SE(3) Wrist Control**: `right_palm_link` carries `<freejoint name="right_palm_free"/>`, welded to world `<body name="wrist_mocap" mocap="true">` (`solref="0.02 1"`, `solimp="0.9 0.95 0.001 0.5 2"`). Avoids Euler gimbal lock and `±pi` angle wrap discontinuities across arbitrary Feix grasp orientations, preserves full rigid-body contact physics, and exposes exact 6D generalized wrist wrench via `qfrc_constraint[:, :6]`.
- **Control Frequency**: `50 Hz` (`decimation=10` at `dt=0.002` s, configurable).

### 3.2 Tactile Sensors & MuJoCo-Warp Forces
- **16 Tactile Pad Bodies**: `right_palm_tactile` (89 taxels), `right_thumb_tactile{0,1,2}` (48, 32, 58), `right_{index,middle,ring,pinky}_tactile{0,1,2}` (36, 14, 48 each) = **619 taxel spheres** (`size=0.001` m, inset 1.5 mm, local `+z` outward normal) + **10 fingertip/pad sites**.
- **Critical `mjlab` Filter Fix**: In `mjlab.sensor.ContactSensor`, passing `secondary_policy="any"` sets `secondary_name = None` and silently disables object filtering. We explicitly use `secondary_policy="first"` (matching `object/object`) for `tactile_pad_obj` / `tactile_619_obj`, and `secondary=None` for `tactile_pad_net` / `tactile_619_net`.
- **MuJoCo-Warp Fields Logged**: `actuator_force (16)`, `qfrc_actuator (27)`, `qfrc_constraint (27)`, `qfrc_bias (27)`, `qfrc_passive (27)`, `tactile_619_obj_normal (619)`, `tactile_619_net_normal (619)`, `tactile_pad_obj_force_w (16, 3)`, `tactile_pad_net_force_w (16, 3)`, `tactile_pad_contact_pos (16, 3)`, `tactile_pad_contact_valid (16)`, `tactile_finger_obj_force_w (5, 3)`. `wp_model.opt.run_rne_postconstraint = True` is enabled on initialization.

---

## 4. Stage B Route A vs. Route B Comparison & Decision

| Criterion | Route A: Retarget Shadow Dexonomy Grasps | Route B: Native Dexonomy Synthesis on Rysen APEX (Chosen Primary) |
|---|---|---|
| **Upstream Data Availability** | Requires external 9.5M `Dexonomy_GRASP_shadow.tar.gz` + `mujoco_menagerie` Shadow XML (not present locally/4090). | Directly uses local `DGN_5k` + native `apex_hand_right_convex_decomp_tactile.xml` with zero external downloads. |
| **Kinematic Fidelity** | Shadow (24-DoF, tendon coupling, distinct thumb CMC & palm width) differs substantially from APEX (21-DoF, 5 `<equality>` couplings, pull-only distal flexion). | Exact APEX kinematics, joint limits, `<equality>` couplings, and unidirectional `forcerange="0 1"` constraints respected natively. |
| **Tactile Alignment** | Retargeted contacts drift from APEX's 16 `right_*_tactile*` pads and still require full MuJoCo refinement. | Contacts are synthesized directly on `right_*_tactile*` single-hull pad bodies, matching the 619-taxel tactile pads 1:1. |
| **Extensibility to New Objects** | Limited to objects already present in `Dexonomy_GRASP_shadow`. | Generalizes automatically to any mesh (`DGN_5k`, basic primitives, or future commercial assets). |

Both routes share the unified `GraspSourceAdapter` / `GraspCandidate` interface (`src/rysen_data/grasp/adapter.py`), keeping Route A importable later if needed.

---

## 5. Algorithm-Agnostic Dataset Format (`rysen_v1.0`)

Storage layout under `<dataset_dir>/`:
- `manifest.jsonl`: one JSON line per episode (`episode_id`, `ref_id`, `grasp_id`, `object_id`, `grasp_type`, `executor_type`, `success`, `failure_reason`, `num_states`, `num_actions`, `control_hz`, `physics_dt`, `metrics`, relative `episode_path`, `reference_path`).
- `grasps/candidates.jsonl`: serialized `GraspCandidate` records with `source_reference`, `adapted_grasp`, `retargeting_error`, `validation_status`.
- `references/<ref_id>.npz`: Stage C planned reference commands (`timestamps_s`, `phase_id`, `wrist_pos_ref`, `wrist_quat_wxyz_ref`, `finger_qpos_ref`, `object_initial_pose`, `object_goal_pose`).
- `episodes/<episode_id>.npz`: Stage D physical execution rollouts (`S = T + 1` states, `T` actions; convention `state[k] -> action[k] -> state[k+1]`; units: meters, seconds, radians, Newtons, N·m, kg; quaternions: `wxyz` world frame).
  - Supports BC / Diffusion / Flow Matching (`joint_pos`, `tactile_*`, `action_*`), Reference-conditioned / Residual RL (`reference_frame` + paired `references/<ref_id>.npz`), Goal-conditioned RL (`object_pos`, `object_goal_pose`), World Models (`state[k]`, `action[k]`, `state[k+1]`, `actuator_force`, `qfrc_constraint`), and Teacher-Student distillation (`tactile_619_obj_normal`, `object_*`, `qfrc_*`).

---

## 6. Verified Benchmark Results & Iteration Log (on `4090`, `mujoco 4.0.1` + `mujoco_warp 4.0.1`)

### 6.1 Part 1 — Robot, Registries, Planning & Scripted Baseline

- **Robot & SE(3) Wrist Verification (`rysen-data inspect-robot`)**:
  - Native `apex_hand_right_convex_decomp_tactile.xml`: `21` hand joints (`16` active, `5` coupled via 1:1 `<equality><joint>`), `16` actuators (`kp=20.0, kv=0.17`, unidirectional `forcerange=[0, 1]` on 5 distal flex joints), `16` tactile pad bodies, `619` taxel spheres, `10` sites.
  - SE(3) mocap-weld tracking across 4 orientations including `pitch = ±90°`: `max_pos_err = 6.46e-5 m`, `max_rot_err = 0.842°`.
- **Stage A (`rysen-data build-registry --physics-sample 20`)**:
  - `5,751` DGN_5k directories scanned -> `5,697` valid (`721` categories: Core `2,366`, Sem `1,948`, GSO `920`, DDG `517`), `54` invalid (`missing files`).
  - CPU MuJoCo gravity settle check (`-9.81 m/s²`): `20/20` sampled objects passed (`75/79` poses stable).
  - `GraspTaxonomyRegistry`: `12/12` native Rysen APEX Feix archetypes validated (`max_surface_contact_error_m = 0.0`, `all_self_collision_free = True`).
- **Stage B (`rysen-data synthesize-grasps --num-objects 10 --diverse-categories --grasp-types all --max-per-pair 2`)**:
  - `10/10` diverse DGN_5k objects covered (`100%`), `9/12` distinct grasp types succeeded, `47` physically verified `GraspCandidate`s generated.
- **Stage C (`rysen-data plan-trajectories --episodes-per-grasp 2`)**:
  - Open-finger skeleton + standoff planning: `94/94` trajectories planned (`100%`, `0` planning failures).
- **Part 1 Execution Baseline (`rysen-data execute-scripted` + `validate-dataset`)**:
  - `94/94` episodes schema-valid (`S = T + 1`, finite arrays, `rysen_v1.0`).
  - **`27/94` (`28.72%`)** physical execution success across `9_palmar_pinch` (`7/20`), `12_precision_disk` (`7/12`), `13_precision_sphere` (`8/20`), `11_power_sphere` (`2/8`), `27_quadpod` (`2/10`), `16_lateral` (`1/12`).
  - Successful episode physical averages: `lift_height = 0.178 m`, `hold_slip = 0.0006 m`, `transfer_pos_err = 0.0108 m`, `peak_tactile_619 = 3.35 N`, `mean_object_force = 8.72 N`.

### 6.2 Part 2 — RL Data Collection Iteration Log (Strict `t=0` Paired Evaluation over Same 94 Trajectories)

All evaluations below roll out strictly from `t=0` across all 94 trajectories with `include_619=True` and identical `EvalCriteriaConfig` criteria (`lift >= 0.10 m`, `hold_slip <= 0.045 m`, `transfer_err <= 0.075 m`, `sustained_contact_ratio >= 0.75`, `not dropped`).

| Experiment ID | Key Configuration / Diagnostic Findings | Rollout Success (all 94 from `t=0`) | Notes / Key Metrics |
|---|---|---:|---|
| **`scripted` (Part 1 Baseline)** | Open-loop `ScriptedExecutor` | **27 / 94 (28.72%)** | `lift=0.178m`, `slip=0.0006m`, `terr=0.0108m`, `f_mean=8.72N` |
| **`zero_residual` (Control)** | `execute-rl --zero-residual` | **25 / 94 (26.60%)** | `90/94` pass/fail agreement with `scripted` (`cmd pos/q16 diff = 0.0`) |
| **`t0_baseline`** | Fixed `t=0` reset, `init_std=0.25`, `128 envs × 150 iters` | **9 / 94 (9.57%)** | Initial residual std perturbed valid grasps; fixed `VariantEntityCfg` `scene.compile()` ID bug |
| **`pregrasp_rsi`** | Fixed `pregrasp` (`75%`) + `t=0` (`25%`), near-zero head init (`init_std=0.10`), `time_outs=True` | **20 / 94 (21.28%)** | Rescued `5` (`27_quadpod`, `9_palmar_pinch`); diagnostics revealed: (a) `rsl_rl` `time_outs=True` bootstrap caused `Mean value loss -> 3,605`, (b) `28/94` trajectories had `obj_disp > 2mm` by `pregrasp_t` (state mismatch), (c) pure force reward caused 4 single-thumb clamp regressions (`lost_contact=0.00` despite `12N` force) |
| **`phys_rsi` (Current Best)** | **`50%` `t=0` + `50%` `PhysicsStatePool`** (curriculum over `pregrasp/close/lift/hold` real D1 snapshots), **`time_outs=False`**, online `metrics.py`-aligned accumulators & rolling-100 telemetry (`t0` vs `RSI`), multi-region gated contact & hold-slip reward, **`192 envs × 200 iters` (`1.84M` steps)** | **33 / 94 (35.11%)** | **+6.39% over Part 1 (`22.2%` relative gain)**; `94/94` schema valid; `lift=0.180m`, `slip=0.0030m`, `terr=0.0190m`, `f_mean=20.49N`, `f619=7.33N` |

#### Supporting Audits for `phys_rsi`
- **State Pool Restore Continuity (`src/rysen_data/execution/state_pool.py`)**: Extracted `300` snapshots across `94/94` trajectories (`pregrasp=94`, `close=89`, `lift=71`, `hold=46`; spanning both `d1_pass` and recoverable `d1_fail` states). Exact `t0` restore position error `0.00e+00 m` across all 16 audited snapshots; 15-step zero-residual drift on `pregrasp`/`lift`/`hold` remained `0.02–0.81 mm` with smooth force handoff (`lift: 8.31 -> 8.17 N`, `hold: 17.77 -> 17.82 N`).
- **`4090` Full-Training Concurrency Benchmark (5-iter gatekeeper with optimizer, rollout storage, TensorBoard)**:
  - `128 envs`: `750–797 SPS`, `11,639 / 24,564 MiB` VRAM
  - **`192 envs` (selected)**: `1,022–1,145 SPS`, `17,283 / 24,564 MiB` VRAM (`>7.2 GiB` safety margin)
  - `256 envs`: `1,208–1,361 SPS`, `22,717 / 24,564 MiB` VRAM (`~1.8 GiB` margin — tight against peak contacts)
- **Paired `scripted` vs `RL phys_rsi` Breakdown (94 trajectories)**:
  - **2×2 Contingency**: Both Pass = `17`, Regressed (`Scripted=1, RL=0`) = `10`, **Rescued (`Scripted=0, RL=1`) = `16`**, Both Fail = `51` (**union coverage = `43/94` = `45.7%`**).
  - **By Grasp Type**: `9_palmar_pinch` `7/20 -> 14/20` (`2.0×`), `27_quadpod` `2/10 -> 5/10` (`2.5×`), `24_tip_pinch` `0/6 -> 2/6`, `11_power_sphere` `2/8 -> 3/8`, `16_lateral` `1/12 -> 1/12`, `13_precision_sphere` `8/20 -> 5/20`, `12_precision_disk` `7/12 -> 3/12`.
  - **Single-Thumb Clamp Fix**: Single-region `lost_contact(0.00)` regressions with high lift+force dropped from `4` (`pregrasp_rsi`) to `1` (`phys_rsi`).

#### Approach Residual and Grasp Acquisition Experiments

- **`approach_gain_0` and `approach_gain_0.5`** used the `phys_rsi` checkpoint and scaled residual actions through pregrasp only. Each run passed **28/94 (29.79%)** under the same full t=0 criteria and validated **94/94** episode schemas. Each recovered two failures and lost seven passes relative to `phys_rsi`.
- **Lift diagnosis.** Of the 49 `phys_rsi` episodes that failed the lift criterion, 39 never reached 3 cm during lift, eight reached 3–10 cm, and two reached 10 cm before dropping below it at the lift endpoint.
- **`phys_rsi_midpoint`** passed **24/94 (25.53%)** using the iteration-100 checkpoint of `phys_rsi`. Compared with the scripted baseline it kept 14 passes, regressed 13, and rescued 10.
- **`tabletop_tracking`** passed **27/94 (28.72%)**, with 94/94 schemas valid. It used the same `phys_rsi` checkpoint with a measured XY compensation capped at 12 mm before squeeze and faded through transfer.
- **`grasp_acquisition`** passed **27/94 (28.72%)**, with 94/94 schemas valid. At the same 192 environments and 200 iterations as `phys_rsi`, it rewarded a second contact region, removed standalone total-force reward during close, and penalized tabletop drift during close and squeeze.
- **`low_noise_finetune`** starts from the `phys_rsi` actor and critic with a fresh optimizer and an exploration standard deviation of 0.035. It uses the same reward as `phys_rsi`.
- **`expanded_rsi`** uses the same fine-tuning recipe and adds 132 snapshots from 33 accepted RL rollouts to the 300 scripted snapshots. The 432-snapshot pool covers all 94 references and restores both the previous action and its running average for RL snapshots.
- **`privileged_actor`** gives the teacher existing critic observations, including several future reference frames and simulated object properties. A 16-environment training smoke test passed.

### 6.3 Local Acceptance Showcase Video

- **Local Path**: `videos/rysen_data_pipeline_showcase.mp4` (`9.7 MB` / `10,136,657 bytes`, H.264 `1088×576`, `25 fps`, `815` frames / `32.6 s`)
- **Contents**: 6 closed-loop `rl_teacher` (`dataset_rl_phys_rsi`) rollouts executed from `t=0` across 6 distinct DGN_5k objects and 6 distinct grasp types (`11_power_sphere` on `Creatine_Monohydrate`, `16_lateral` on `Nickelodeon_Michelangelo`, `24_tip_pinch` on `Court_Attitude`, `12_precision_disk` on `Razer_Abyssus`, `9_palmar_pinch` on `ddg_kit_HeringTin`, `27_quadpod` on `sem_DiscCase`), side-by-side with live MuJoCo EGL 3D view + 6-region object force / 619-taxel / wrist-wrench / actuator-torque telemetry HUD.

