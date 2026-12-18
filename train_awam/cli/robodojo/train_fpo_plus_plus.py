"""Train native joint WAM, PHead and critic with synchronous FPO++ generations."""

import argparse
from pathlib import Path
import sys


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--contexts",
        type=Path,
        help="JSON list of independent native environment contexts",
    )

    parser.add_argument(
        "--reward-mode",
        choices=("fine", "auto"),
        default="fine",
        help="Auto keeps available Primitive labels and falls back to official task progress",
    )

    parser.add_argument("--iterations", type=int, default=2)

    parser.add_argument("--workers", type=int, default=2)

    parser.add_argument(
        "--stream-updates",
        action="store_true",
        help="Update completed contexts while independent samplers finish the same frozen generation",
    )

    parser.add_argument("--contexts-per-batch", type=int)

    parser.add_argument("--minibatch-chunks", type=int, default=2)

    parser.add_argument("--resume", type=Path)

    parser.add_argument(
        "--replay-iteration",
        type=Path,
        help="Recover a collected generation with zero completed updates from its matching checkpoint",
    )

    parser.add_argument(
        "--validation-matrix",
        action="store_true",
        help="Certified Record validation: J1/K1 smoke, J1/K2 short training, J2/K2 feedback",
    )

    parser.add_argument("--environment-timeout", type=float, default=1200.0)

    parser.add_argument("--output", type=Path, required=True)

    parser.add_argument("--device", default="cuda:0")

    parser.add_argument("--sim-device", type=int, default=0)

    parser.add_argument(
        "--sim-physics-device",
        choices=("cpu", "cuda"),
        help="Backend override must match the certificate; default inherits its validated backend",
    )

    parser.add_argument(
        "--collector-devices",
        help="Comma-separated resident sampler GPUs, e.g. cuda:4,cuda:5; learner remains on --device",
    )

    parser.add_argument("--collector-service", type=Path, help=argparse.SUPPRESS)

    parser.add_argument(
        "--max-rejected-contexts",
        type=int,
        default=0,
        help="Per-batch native admission rejection budget; every selected task/Primitive group must remain covered",
    )

    parser.add_argument("--rounds", type=int, default=1)

    parser.add_argument("--intents", type=int, default=1)

    parser.add_argument("--horizon", type=int, default=28)

    parser.add_argument("--probes", type=int, default=2)

    parser.add_argument("--epochs", type=int, default=1)

    parser.add_argument("--planner-config", type=Path, default=Path("api.yaml"))

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("ckpts/primitive9_balance_ab_20261120/last.pt"),
    )

    parser.add_argument(
        "--deployment-config",
        type=Path,
        default=Path("train_awam/configs/robodojo/deployment.json"),
    )

    parser.add_argument(
        "--collect-only",
        action="store_true",
        help="Validate native collection without parameter updates",
    )

    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="Enumerate all official tasks/conditions and native collection gaps; no simulator or update",
    )

    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[3]

    out = args.output.resolve()

    out.relative_to(root / "outputs")

    if any(
        v < 1
        for v in (
            args.rounds,
            args.intents,
            args.horizon,
            args.probes,
            args.epochs,
            args.iterations,
            args.workers,
            args.minibatch_chunks,
        )
    ):
        parser.error("Positive J/K/H/N/U required")

    if not 0 < args.environment_timeout <= 3600:
        parser.error("Environment timeout must be in (0,3600] seconds")

    if args.max_rejected_contexts < 0:
        parser.error("Nonnegative rejection budget required")

    collector_devices = (
        args.collector_devices.split(",") if args.collector_devices else []
    )

    if (
        any(not d.startswith("cuda:") or not d[5:].isdigit() for d in collector_devices)
        or len(set(collector_devices)) != len(collector_devices)
        or args.device in collector_devices
        or (args.collector_service and collector_devices)
    ):
        parser.error(
            "Collector GPUs must be unique CUDA devices separate from the learner"
        )

    if args.replay_iteration and (
        not args.resume
        or collector_devices
        or args.collector_service
        or args.collect_only
        or args.validation_matrix
        or args.stream_updates
    ):
        parser.error(
            "Replay requires --resume and no collection, streaming or validation-matrix flags"
        )

    if collector_devices:
        args.workers = len(collector_devices)

    if (
        args.stream_updates
        and not args.collector_service
        and len(collector_devices) < 2
    ):
        parser.error("Streaming updates require at least two independent sampler GPUs")

    if args.validation_matrix and args.collect_only:
        parser.error("Validation matrix requires parameter updates")

    if args.collector_service and not (args.collector_service / "owner.json").is_file():
        parser.error("Collector service must be launched by the managed learner")

    return args


def main():
    args = parse_args()
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "third_party/RPent"))
    from train_awam.post_training.robodojo.training import RoboDojoTraining

    RoboDojoTraining(args).run()


if __name__ == "__main__":
    main()
