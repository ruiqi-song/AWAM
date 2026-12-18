"""Native Primitive execution and measured physical labels for FPO++."""

import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "third_party/RPent"))
    from robots.robodojo.env_server import build_parser, build_config
    from awam.simulation.environments.robodojo_native import NativeRoboDojoAgent

    from train_awam.post_training.robodojo.primitive_environment import (
        PrimitiveEnvironment,
    )
    from awam.adapters.robodojo.physical_evidence import (
        validate_planner_devices,
    )

    parser = build_parser()
    parser.set_defaults(max_episode_steps=None)
    parser.add_argument(
        "--strict-contact-policy",
        action="store_true",
        help="Include robot/table contacts in forbidden-contact monitoring",
    )
    parser.add_argument(
        "--render-profile", choices=("default", "FXAA"), default="default"
    )
    parser.add_argument("--physics-device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    cfg = build_config(args)
    import torch

    torch.cuda.set_device(args.cuda_device)
    if args.num_envs != 1 or args.random:
        raise ValueError("One explicit saved native layout required")
    cfg.task_config.scene_queries = True
    cfg.task_config.physics_device = args.physics_device
    cfg.task_config.render_profile = args.render_profile
    agent = NativeRoboDojoAgent(
        cfg,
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
    )
    facade = None
    try:
        planner_devices = validate_planner_devices(
            agent.env.robot_manager.planner, f"cuda:{args.cuda_device}"
        )
        import yaml

        binding_specs = yaml.safe_load(
            (root / "train_awam/configs/robodojo/native_bindings.yaml").read_text()
        )["tasks"]
        task_spec = binding_specs.get(args.task.removesuffix("_random"), {})
        print(f"Native planner devices: {planner_devices}", flush=True)

        facade = PrimitiveEnvironment(agent, args, cfg, root=root, task_spec=task_spec)
        facade.serve(
            transport="http",
            host="127.0.0.1",
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        try:
            if facade is not None:
                facade.abort()
        finally:
            agent.close()


if __name__ == "__main__":
    main()
