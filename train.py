"""Trains the Booster K1 velocity-command walking policy (mjlab + RSL-RL PPO).

Checkpoints go to ``logs/<run name>/model_<iteration>.pt`` (every ``--save-interval``
iterations, each with an ONNX export next to it). At the end the final policy is
``logs/<run name>/policy.onnx``. Watch it walk with ``play.py``.

Metrics are written for TensorBoard (``tensorboard --logdir logs``) unless
``--logger wandb`` is given.
"""

from __future__ import annotations

import argparse
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import k1_walk  # registers the Solo-K1-Walk-* tasks (and imports mjlab in the right order)


def latest_checkpoint(log_dir: Path) -> Path | None:
    """The ``model_<iteration>.pt`` with the highest iteration in ``log_dir``, if any."""
    checkpoints = [p for p in log_dir.glob("model_*.pt") if p.stem.removeprefix("model_").isdigit()]
    return max(checkpoints, key=lambda p: int(p.stem.removeprefix("model_")), default=None)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="Solo-K1-Walk-Flat", choices=sorted(k1_walk.TASKS))
    parser.add_argument("--iterations", type=int, default=10_000, help="total PPO iterations")
    parser.add_argument("--num-envs", type=int, default=4096, help="parallel simulated robots")
    parser.add_argument("--save-interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default=None, help="folder name under logs/ (default: date and time)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from the newest checkpoint in logs/<run name>/ (give --run-name)",
    )
    parser.add_argument("--logger", default="tensorboard", choices=["tensorboard", "wandb"])
    parser.add_argument("--device", default=None, help="e.g. cuda:0 or cpu (default: cuda:0 if available)")
    args = parser.parse_args()
    if args.resume and not args.run_name:
        parser.error("--resume needs --run-name to know which run to continue")

    import torch
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

    env_cfg = load_env_cfg(args.task)
    agent_cfg = load_rl_cfg(args.task)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    agent_cfg.seed = args.seed
    agent_cfg.max_iterations = args.iterations
    agent_cfg.save_interval = args.save_interval
    agent_cfg.logger = args.logger

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    run_name = args.run_name or time.strftime("%Y-%m-%d_%H-%M-%S")
    log_dir = Path("logs") / run_name
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = latest_checkpoint(log_dir) if args.resume else None

    print(f"[k1-walk] training {args.task} on {device} with {args.num_envs} envs for {args.iterations} iterations")
    print(f"[k1-walk] logs and checkpoints: {log_dir.resolve()}")
    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner_cls = load_runner_cls(args.task) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), str(log_dir), device)
    if checkpoint is not None:
        print(f"[k1-walk] resuming from {checkpoint}")
        runner.load(str(checkpoint))
    remaining = args.iterations - runner.current_learning_iteration
    if remaining > 0:
        runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=checkpoint is None)

    # The runner exports <run name>.onnx with every save, carrying the metadata play.py needs.
    policy = log_dir / "policy.onnx"
    exported = log_dir / f"{log_dir.name}.onnx"
    if exported.exists():
        shutil.copyfile(exported, policy)
    else:
        runner.export_policy_to_onnx(str(log_dir), policy.name)
    print(f"[k1-walk] policy exported to {policy}")
    env.close()


if __name__ == "__main__":
    main()
