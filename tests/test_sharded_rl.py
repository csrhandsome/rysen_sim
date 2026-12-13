"""Unit tests for sharded object rotation, state pool slicing, routing summary, and streaming writer."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from rsl_rl.env import VecEnv
from tensordict import TensorDict
import torch

from rysen_data.dataset.storage import DatasetReader, DatasetWriter
from rysen_data.execution.rl_env import partition_objects_balanced
from rysen_data.execution.rl_teacher import RLTrackingExecutor, ShardedOnPolicyRunner
from rysen_data.execution.state_pool import (
    PhysicsStatePool,
    PhysicsStateSnapshot,
    slice_state_pool_for_references,
)
from rysen_data.schemas import (
    ExecutionMetrics,
    ExecutionResult,
    GraspCandidate,
    ReferenceTrajectory,
)


def _make_dummy_ref(idx: int, oid: str) -> ReferenceTrajectory:
    s_cnt = 6
    return ReferenceTrajectory(
        ref_id=f"ref_{idx}",
        grasp_id=f"grasp_{idx}",
        object_id=oid,
        grasp_type="1_Large_Diameter",
        template_id="tmpl_0",
        control_hz=50.0,
        object_initial_pose=np.array([0, 0, 0.05, 1, 0, 0, 0], dtype=np.float64),
        object_goal_pose=np.array([0, 0, 0.20, 1, 0, 0, 0], dtype=np.float64),
        timestamps_s=np.arange(s_cnt, dtype=np.float64) * 0.02,
        phase_id=np.arange(s_cnt, dtype=np.int32),
        wrist_pos_ref=np.zeros((s_cnt, 3), dtype=np.float32),
        wrist_quat_wxyz_ref=np.tile(np.array([[1, 0, 0, 0]], dtype=np.float32), (s_cnt, 1)),
        finger_qpos_ref=np.zeros((s_cnt, 16), dtype=np.float32),
        planner_status="valid",
    )


def _make_dummy_snap(ref_idx: int, phase_tag: str, step_t: int, succ: bool) -> PhysicsStateSnapshot:
    return PhysicsStateSnapshot(
        ref_idx=ref_idx,
        phase_tag=phase_tag,
        step_t=step_t,
        wrist_pose=np.array([0, 0, 0.2, 1, 0, 0, 0], dtype=np.float32),
        wrist_vel_w=np.zeros(6, dtype=np.float32),
        hand_qpos_21=np.zeros(21, dtype=np.float32),
        hand_qvel_21=np.zeros(21, dtype=np.float32),
        obj_pose=np.array([0, 0, 0.05, 1, 0, 0, 0], dtype=np.float32),
        obj_vel_w=np.zeros(6, dtype=np.float32),
        mocap_pos=np.zeros(3, dtype=np.float32),
        mocap_quat_wxyz=np.array([1, 0, 0, 0], dtype=np.float32),
        ctrl_16=np.zeros(16, dtype=np.float32),
        recorded_pad_force_sum_n=1.0,
        d1_success=succ,
        prefix_lift_height_m=0.0,
        prefix_min_lht_z=1e9,
        prefix_lht_steps=0,
        prefix_lht_contact_steps=0,
        prefix_hold_started=False,
        prefix_hold_rel0=np.zeros(3, dtype=np.float32),
        prefix_hold_slip_max=0.0,
        previous_residual=np.zeros(22, dtype=np.float32),
        smoothed_residual=np.zeros(22, dtype=np.float32),
    )


class _DummyShardedVecEnv(VecEnv):
    def __init__(self, num_envs: int = 8, obs_dim: int = 32, critic_dim: int = 36) -> None:
        self.num_envs = num_envs
        self.num_actions = 22
        self.max_episode_length = 12
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.device = "cpu"
        self.cfg = {"dummy": True}
        self._obs_dim = obs_dim
        self._critic_dim = critic_dim
        self.shard_idx = 0
        self.rotations = 0

    def _obs(self) -> TensorDict:
        base = float(self.shard_idx + 1) * 0.1
        return TensorDict(
            {
                "actor": torch.full((self.num_envs, self._obs_dim), base)
                + 0.05 * torch.randn(self.num_envs, self._obs_dim),
                "critic": torch.full((self.num_envs, self._critic_dim), base)
                + 0.05 * torch.randn(self.num_envs, self._critic_dim),
            },
            batch_size=[self.num_envs],
        )

    def get_observations(self) -> TensorDict:
        return self._obs()

    def reset(self) -> tuple[TensorDict, dict]:
        self.episode_length_buf.zero_()
        return self.get_observations(), {}

    def rotate_shard(self) -> dict:
        self.rotations += 1
        self.shard_idx = (self.shard_idx + 1) % 3
        self.episode_length_buf.zero_()
        return {
            "epoch": 0,
            "shard_idx": self.shard_idx,
            "num_shards": 3,
            "shard_num_objects": 10,
            "shard_num_references": 20,
            "build_time_s": 0.01,
        }

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        self.episode_length_buf += 1
        dones = (self.episode_length_buf >= self.max_episode_length).long()
        self.episode_length_buf[dones > 0] = 0
        rewards = -0.1 * (actions ** 2).mean(dim=-1) + 1.0
        extras = {"time_outs": torch.zeros(self.num_envs, dtype=torch.bool)}
        return self.get_observations(), rewards, dones, extras


class ShardedRLTestSuite(unittest.TestCase):
    def test_partition_objects_balanced(self) -> None:
        oids = [f"obj_{i:04d}" for i in range(900)]
        s1 = partition_objects_balanced(oids, 64, np.random.default_rng(42))
        s2 = partition_objects_balanced(oids, 64, np.random.default_rng(42))
        self.assertEqual(s1, s2)
        flat = [x for chunk in s1 for x in chunk]
        self.assertEqual(len(flat), 900)
        self.assertEqual(set(flat), set(oids))
        sizes = [len(c) for c in s1]
        self.assertLessEqual(max(sizes), 64)
        self.assertLessEqual(max(sizes) - min(sizes), 1)

    def test_slice_state_pool_for_references(self) -> None:
        refs = [_make_dummy_ref(i, f"obj_{i // 2}") for i in range(6)]
        by_ref = {
            0: {"pregrasp": [_make_dummy_snap(0, "pregrasp", 1, True)]},
            2: {
                "close": [_make_dummy_snap(2, "close", 2, False)],
                "lift": [_make_dummy_snap(2, "lift", 3, False)],
            },
            5: {"hold": [_make_dummy_snap(5, "hold", 4, True)]},
        }
        full_pool = PhysicsStatePool(
            len(refs),
            by_ref,
            {"dataset_dir": "dummy", "refs_total": 6, "refs_covered": 3},
        )
        sub_refs = [refs[5], refs[2]]
        sub_pool = slice_state_pool_for_references(full_pool, refs, sub_refs)
        self.assertEqual(sub_pool.num_refs, 2)
        self.assertEqual(sub_pool.summary["refs_total"], 2)
        self.assertEqual(sub_pool.summary["refs_covered"], 2)
        self.assertEqual(sub_pool.summary["total_snapshots"], 3)
        self.assertEqual(sub_pool.summary["d1_pass_snapshots"]["hold"], 1)
        self.assertEqual(sub_pool.summary["d1_fail_snapshots"]["close"], 1)
        self.assertEqual(sub_pool.summary["d1_fail_snapshots"]["lift"], 1)
        self.assertEqual(sub_pool.by_ref[0]["hold"][0].ref_idx, 0)
        self.assertEqual(sub_pool.by_ref[1]["close"][0].ref_idx, 1)
        self.assertIn((0, 3), sub_pool.flat_indices)
        self.assertIn((1, 1), sub_pool.flat_indices)

    def test_sharded_runner_mlp_and_mapo(self) -> None:
        for name, actor_cfg, alg_cfg in (
            (
                "mlp_adaptive",
                {
                    "class_name": "MLPModel",
                    "hidden_dims": [64, 64],
                    "activation": "elu",
                    "obs_normalization": True,
                    "distribution_cfg": {
                        "class_name": "GaussianDistribution",
                        "init_std": 0.06,
                        "std_type": "log",
                        "std_range": [0.03, 0.35],
                    },
                },
                {
                    "class_name": "PPO",
                    "num_learning_epochs": 2,
                    "num_mini_batches": 2,
                    "learning_rate": 3e-4,
                    "schedule": "adaptive",
                    "gamma": 0.99,
                    "lam": 0.95,
                    "entropy_coef": 0.0,
                    "desired_kl": 0.015,
                    "max_grad_norm": 1.0,
                    "value_loss_coef": 0.5,
                    "use_clipped_value_loss": False,
                    "clip_param": 0.2,
                    "normalize_advantage_per_mini_batch": True,
                },
            ),
            (
                "mapo6_adaptive",
                {
                    "class_name": "rysen_data.execution.mapo:MoEActorModel",
                    "hidden_dims": [64, 64],
                    "router_hidden_dims": [32, 32],
                    "expert_hidden_dims": [32, 32],
                    "num_experts": 6,
                    "activation": "elu",
                    "obs_normalization": True,
                    "distribution_cfg": {
                        "class_name": "GaussianDistribution",
                        "init_std": 0.06,
                        "std_type": "log",
                        "std_range": [0.03, 0.35],
                    },
                    "detach_router_encoder": True,
                },
                {
                    "class_name": "rysen_data.execution.mapo:MAPOPPO",
                    "use_mapo": True,
                    "averaged_mapo": False,
                    "num_learning_epochs": 2,
                    "num_mini_batches": 2,
                    "learning_rate": 3e-4,
                    "schedule": "adaptive",
                    "gamma": 0.99,
                    "lam": 0.95,
                    "entropy_coef": 0.0,
                    "desired_kl": 0.015,
                    "max_grad_norm": 1.0,
                    "value_loss_coef": 0.5,
                    "use_clipped_value_loss": False,
                    "clip_param": 0.2,
                    "normalize_advantage_per_mini_batch": True,
                },
            ),
        ):
            with self.subTest(mode=name):
                torch.manual_seed(7)
                env = _DummyShardedVecEnv(num_envs=8)
                train_cfg = {
                    "seed": 7,
                    "num_steps_per_env": 6,
                    "max_iterations": 5,
                    "save_interval": 2,
                    "experiment_name": "test_sharded",
                    "run_name": name,
                    "logger": "tensorboard",
                    "obs_groups": {"actor": ["actor"], "critic": ["critic"]},
                    "actor": actor_cfg,
                    "critic": {
                        "class_name": "MLPModel",
                        "hidden_dims": [64, 64],
                        "activation": "elu",
                        "obs_normalization": True,
                    },
                    "algorithm": alg_cfg,
                }
                with tempfile.TemporaryDirectory() as tmp:
                    runner = ShardedOnPolicyRunner(
                        env, copy.deepcopy(train_cfg), log_dir=tmp, device="cpu", shard_rotate_iters=2
                    )
                    runner.learn(num_learning_iterations=5, init_at_random_ep_len=False)
                    # 5 iterations rotating every 2 -> rotates after iter 1 (it+1=2) and iter 3 (it+1=4).
                    self.assertEqual(env.rotations, 2)
                    self.assertEqual(len(runner.rotation_history), 2)
                    self.assertEqual(runner.current_learning_iteration, 4)
                    self.assertTrue((Path(tmp) / "model_4.pt").is_file())

    def test_routing_accumulator_summary(self) -> None:
        w0 = np.array([0.5, 0.3, 0.2], dtype=np.float64)
        w1 = np.array([0.8, 0.1, 0.1], dtype=np.float64)
        e0 = -float(np.sum(w0 * np.log(w0)))
        e1 = -float(np.sum(w1 * np.log(w1)))
        acc = {
            "num_experts": 3,
            "steps": 2,
            "entropy_sum": e0 + e1,
            "pairwise_dist_sum": 1.2 + 0.6,
            "weight_sum": (w0 + w1).tolist(),
            "argmax_counts": [2, 0, 0],
            "by_grasp_type": {
                "1_Large_Diameter": {
                    "steps": 2,
                    "entropy_sum": e0 + e1,
                    "pairwise_dist_sum": 1.8,
                    "weight_sum": (w0 + w1).tolist(),
                    "argmax_counts": [2, 0, 0],
                }
            },
        }
        s = RLTrackingExecutor.summarize_routing_accumulators(acc)
        self.assertAlmostEqual(s["mean_routing_entropy"], (e0 + e1) / 2.0, places=4)
        self.assertAlmostEqual(s["mean_expert_pairwise_dist"], 0.9, places=4)
        self.assertEqual(s["argmax_expert_fracs"], [1.0, 0.0, 0.0])
        self.assertEqual(s["by_grasp_type"]["1_Large_Diameter"]["dominant_expert"], 0)

    def test_dataset_writer_streaming_matches_bundle(self) -> None:
        cands = [
            GraspCandidate(
                grasp_id="grasp_0",
                object_id="obj_0",
                grasp_type="1_Large_Diameter",
                template_id="tmpl_0",
                pose_index=0,
                object_initial_pose=[0, 0, 0.05, 1, 0, 0, 0],
                object_scale=[1, 1, 1],
                pregrasp_wrist_pose=[0, 0, 0.2, 1, 0, 0, 0],
                pregrasp_finger_qpos=[0.0] * 16,
                grasp_wrist_pose=[0, 0, 0.1, 1, 0, 0, 0],
                grasp_finger_qpos=[0.0] * 16,
                squeeze_wrist_pose=[0, 0, 0.1, 1, 0, 0, 0],
                squeeze_finger_qpos=[0.1] * 16,
                target_contact_positions=[[0, 0, 0.05]],
                target_contact_normals=[[0, 0, -1]],
                target_contact_bodies=["right_palm_link"],
                source_reference={},
                retargeting_error={},
                validation_status="valid",
            )
        ]
        refs = [_make_dummy_ref(0, "obj_0")]
        arrays = {
            "timestamps_s": refs[0].timestamps_s.copy(),
            "phase_id": refs[0].phase_id.copy(),
            "actuator_force": np.zeros((5, 16), dtype=np.float32),
            "wrist_wrench_constraint": np.zeros((6, 6), dtype=np.float32),
        }
        res = ExecutionResult(
            episode_id="ep_ref_0",
            ref_id="ref_0",
            grasp_id="grasp_0",
            object_id="obj_0",
            grasp_type="1_Large_Diameter",
            executor_type="scripted",
            control_hz=50.0,
            physics_dt=0.002,
            metrics=ExecutionMetrics(0.15, 0.15, 0.001, 0.01, 2.0, 1.0, 5.0, 3.0, 0.5, False, True, ""),
            arrays=arrays,
            metadata={"template_id": "tmpl_0"},
        )
        with tempfile.TemporaryDirectory() as t1, tempfile.TemporaryDirectory() as t2:
            s1 = DatasetWriter(Path(t1)).write_bundle(cands, refs, [res])
            w2 = DatasetWriter(Path(t2))
            ref_map = w2.write_static_metadata(cands, refs)
            row = w2.write_episode(res, ref_map[res.ref_id])
            s2 = w2.finalize_manifest([row], num_candidates=len(cands), num_references=len(refs))
            self.assertEqual(s1, s2)
            self.assertEqual(DatasetReader(Path(t2)).validate_all()["episodes_passed_schema"], 1)


if __name__ == "__main__":
    unittest.main()
