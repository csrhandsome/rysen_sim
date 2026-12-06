# Native Rysen APEX Visual-Tactile Interaction Data Production Pipeline Architecture

This document records the verified engineering audit of all reference repositories, the native Rysen APEX hand and MuJoCo Warp simulation specifications, the Stage B synthesis route decision, and the algorithm-agnostic dataset schema (`rysen_v1.0`).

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

## 6. Verified Benchmark Results (on `4090`, `mujoco 4.0.1` + `mujoco_warp 4.0.1`)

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
- **Stage D1 Scripted Execution Baseline (`rysen-data execute-scripted` + `validate-dataset`)**:
  - `94/94` episodes schema-valid (`S = T + 1`, finite arrays, `rysen_v1.0`).
  - `27/94` (**28.72%**) physical execution success across `9_palmar_pinch` (`7/20`), `12_precision_disk` (`7/12`), `13_precision_sphere` (`8/20`), `11_power_sphere` (`2/8`), `27_quadpod` (`2/10`), `16_lateral` (`1/12`).
  - Successful episode physical averages: `lift_height = 0.178 m`, `hold_slip = 0.00057 m`, `transfer_pos_err = 0.0108 m`, `peak_tactile_619 = 3.35 N`, `mean_object_force = 8.72 N`.
- **Stage D2 Multi-Object RL Teacher (`rysen-data train-rl-teacher` + `execute-rl`)**:
  - First 120-iteration run (`task-321`) revealed that `VariantEntityCfg` (`Simulation._init_with_variants`) compiles a copy of `scene.spec`, leaving `Entity.indexing.root_body_id == -1` unless `scene.compile()` is called prior to `scene.initialize()`.
  - The 1-line `self.scene.compile()` fix has been applied locally in `src/rysen_data/execution/rl_env.py`, and `src/rysen_data/dataset/render.py` (`rysen-data render-video`) has been verified on a 1-clip D1 smoke render (`1088×576` H.264, `130` frames).
  - Re-training/re-evaluating D2 with the `scene.compile()` fix and pulling the final showcase `.mp4` locally require `4090` (`100.105.129.9`) to come back online.

