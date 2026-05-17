# ReActor

Skeleton implementation of physics-aware motion retargeting via bilevel optimization.

```
min_p L(p, phi*(p))
s.t. phi*(p) = argmax_phi R(p, phi)
```

- **Outer loop:** update retargeting parameters `p` (scales, position/rotation offsets, vertical corrections).
- **Inner loop:** PPO-train a tracking policy `phi` against the parameterized reference.

## Layout

```
configs/           YAML configs (robot, retargeting bounds, training)
data/              Motions and robot descriptions (gitignored)
scripts/           CLI entry points (train, preprocess, evaluate, export, visualize)
reactor/
  motion/          Motion clips, loader, transforms, contact heuristics
  robot/           Robot model + sparse semantic correspondences
  retargeting/     Parameters p, source->target mapping, outer loss, optimizer
  rl/              Policy, PPO, rollout buffer, adaptive sampler, rewards
  sim/             Physics-backend interface, PD controller, reference-conditioned env
  evaluation/      Tracking + artifact metrics, downstream evaluation
  utils/           Rotation math, config IO, logging
```

## Status

This is a scaffold. The following are **stubs** you must implement:

- `motion/motion_loader._load` — parse your motion format (AMASS / BVH / NPZ).
- `robot/robot_model.from_urdf` and FK — wire a URDF parser.
- `robot/nominal_pose.*` — nominal transforms between source and target bodies.
- `motion/transforms.finite_difference_angular_velocity`, `resample_clip_to_fps`.
- `sim/physics_backend.PhysicsBackend` — implement against Isaac Lab / MuJoCo / Genesis.
- `sim/env.RetargetingEnv.{reset, get_observation, step, get_simulated_state, rollout}`.
- `evaluation/downstream_tracking.evaluate_downstream_tracking`.
- `scripts/preprocess_amass.py`, `scripts/evaluate_retargeting.py`, `scripts/export_motion.py`, `scripts/visualize_motion.py`.

The remaining modules — retargeting parameters, mapping, outer loss, PPO, rollout buffer,
reward shaping, rotation utilities, adaptive sampler — are functional reference
implementations you can iterate on.

## Suggested implementation order

1. Load + visualize a single human motion clip.
2. Load the robot URDF and verify the nominal pose.
3. Author sparse correspondences for your robot.
4. Run `retarget_motion` and visualize the result kinematically.
5. Plug in a physics backend and play retargeted joint targets through PD.
6. Train PPO on a fixed reference.
7. Enable the outer loop: alternate PPO updates with `RetargetingOptimizer.step`.
8. Add vertical-offset correction, adaptive sampling, and evaluation metrics.
