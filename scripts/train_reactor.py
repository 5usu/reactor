"""Entry point: bilevel ReActor training.

Outer loop: update retargeting parameters `p`.
Inner loop: PPO step on the tracking policy `phi`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from reactor.evaluation.metrics import body_position_error
from reactor.motion.motion_loader import MotionDataset
from reactor.retargeting.losses import LossWeights, retargeting_loss
from reactor.retargeting.mapping import retarget_motion
from reactor.retargeting.optimizer import RetargetingOptimizer
from reactor.retargeting.parameters import ParamLimits, RetargetingParams
from reactor.rl.policy import Policy
from reactor.rl.ppo import PPOConfig, PPOTrainer
from reactor.rl.rollout_buffer import RolloutBuffer
from reactor.rl.sampler import AdaptiveMotionSampler
from reactor.robot.correspondence import load_correspondence
from reactor.robot.robot_model import RobotModel
from reactor.sim.env import EnvConfig, RetargetingEnv
from reactor.sim.pd_controller import PDController
from reactor.utils.config import load_yaml
from reactor.utils.logging import MetricLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/train.yaml"))
    return parser.parse_args()


def build_components(cfg: dict):
    robot_cfg = load_yaml(cfg["robot_config"])
    retarget_cfg = load_yaml(cfg["retargeting_config"])

    motion_dataset = MotionDataset(cfg["motion_path"], device=cfg["device"])
    robot = RobotModel.from_urdf(robot_cfg["urdf"])
    correspondence = load_correspondence(cfg["robot_config"])

    params = RetargetingParams(
        num_pairs=correspondence.num_pairs,
        num_clips=len(motion_dataset),
    ).to(cfg["device"])

    limits = ParamLimits(
        max_pos_offset=retarget_cfg["max_pos_offset"],
        max_rot_offset_rad=retarget_cfg["max_rot_offset_rad"],
        max_vertical_offset=retarget_cfg["max_vertical_offset"],
        min_global_scale=retarget_cfg["min_global_scale"],
        max_global_scale=retarget_cfg["max_global_scale"],
    )

    outer_optim = RetargetingOptimizer(params, limits, lr=cfg["retargeting_optimizer"]["learning_rate"])

    # Backend wiring left to the user — choose Isaac Lab / MuJoCo / Genesis / etc.
    backend = None
    pd = PDController(
        kp=torch.ones(len(robot.joint_names)) * 50.0,
        kd=torch.ones(len(robot.joint_names)) * 2.0,
    )
    env = RetargetingEnv(backend=backend, robot=robot, pd=pd, cfg=EnvConfig(**cfg["sim"]))

    policy = Policy(obs_dim=env.obs_dim, action_dim=env.action_dim).to(cfg["device"])
    ppo = PPOTrainer(policy, PPOConfig(**cfg["ppo"]))
    buffer = RolloutBuffer(
        num_envs=cfg["sim"]["num_envs"],
        horizon=cfg["sim"]["horizon"],
        obs_dim=env.obs_dim,
        action_dim=env.action_dim,
        device=cfg["device"],
    )

    sampler = AdaptiveMotionSampler(num_clips=len(motion_dataset))
    weights = LossWeights(**retarget_cfg["loss_weights"])

    return (
        motion_dataset,
        robot,
        correspondence,
        params,
        outer_optim,
        env,
        policy,
        ppo,
        buffer,
        sampler,
        weights,
    )


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    torch.manual_seed(cfg["seed"])

    (
        motion_dataset,
        robot,
        correspondence,
        params,
        outer_optim,
        env,
        policy,
        ppo,
        buffer,
        sampler,
        weights,
    ) = build_components(cfg)

    logger = MetricLogger(cfg["logging"]["log_dir"], backend=cfg["logging"]["backend"])

    for it in range(cfg["num_iterations"]):
        clips, clip_ids = motion_dataset.sample_with_weights(
            batch_size=1, clip_length=cfg["clip_length"], weights=sampler.weights
        )
        clip = clips[0]
        clip_id = int(clip_ids[0].item())

        reference = retarget_motion(
            source_clip=clip,
            robot=robot,
            correspondence=correspondence,
            params=params,
            clip_id=clip_id,
        )

        env.set_reference(reference)
        ppo_metrics = ppo.train_step(env, buffer)

        simulated = env.rollout(policy, reference)
        loss = retargeting_loss(reference, simulated, weights)

        outer_optim.step(loss)

        tracking_err = body_position_error(reference.positions, simulated.positions)
        sampler.update(
            clip_ids=clip_ids,
            failures=torch.tensor([float(tracking_err.item())]),
        )

        if it % cfg["logging"]["log_every"] == 0:
            logger.log(
                {
                    "outer/loss": float(loss.item()),
                    "outer/tracking_err": float(tracking_err.item()),
                    **ppo_metrics,
                },
                step=it,
            )

    logger.close()


if __name__ == "__main__":
    main()
