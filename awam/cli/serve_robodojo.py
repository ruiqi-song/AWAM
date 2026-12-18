"""Serve project-local RoboDojo EvalEnv through the existing AWAM/RPent RPC."""

import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "third_party/RPent"))
    from robots.robodojo.env_server import (
        build_parser,
        build_config,
        _serve_environment,
    )
    from awam.simulation.environments.robodojo_native import NativeRoboDojoAgent

    parser = build_parser()
    parser.add_argument(
        "--physics-device",
        choices=("cpu", "cuda"),
        help="Explicit native physics backend; camera rendering remains on --cuda-device",
    )
    args = parser.parse_args()
    if args.num_envs != 1:
        raise ValueError("Native AWAM RPC requires one scene per process")
    if args.random:
        raise ValueError("Native online RPC requires an explicit saved layout")
    config = build_config(args)
    config.task_config.physics_device = args.physics_device
    agent = NativeRoboDojoAgent(
        config,
        meta=dict(
            task=args.task,
            layout=args.layout,
            env_cfg_type=args.env_cfg_type,
            device_id=args.cuda_device,
            num_envs=1,
            max_episode_steps=args.max_episode_steps,
            mode=args.mode,
            random=False,
        ),
        video_dir=args.video_dir or "",
    )
    _serve_environment(agent, args)


if __name__ == "__main__":
    main()
