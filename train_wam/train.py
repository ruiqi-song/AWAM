"""TrainWAM-owned WAM SFT entrypoint."""
from __future__ import annotations

import argparse
from pathlib import Path


def configure_physical_head(cfg, *, enabled=False):
    """Keep model and both dataset contracts paired before model allocation."""
    from omegaconf import open_dict
    reader = 'train_wam.data.physical_head.PhysicalHeadDataset'
    factory = 'train_wam.training.physical_head.create_joint_wam'
    with open_dict(cfg):
        if enabled:
            for split in ('train', 'val'):
                current = cfg.data[split].get('_target_')
                if current not in ('train_wam.data.dataset.PrimitiveWAMDataset', reader):
                    raise ValueError('joint Physical Head requires a Primitive reader with bound supervision')
                cfg.data[split]['_target_'] = reader
            cfg.model['_target_'] = factory
        joint_model = cfg.model.get('_target_') == factory
        joint_readers = [cfg.data[split].get('_target_') == reader for split in ('train', 'val')]
        if any(joint_readers) != joint_model or (joint_model and not all(joint_readers)):
            raise ValueError('joint Physical Head model and train/val readers must be configured together')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument('--joint-physical-head', action='store_true',
                        help='Joint native WAM/Physical Head SFT; requires hash-bound physical supervision for both splits.')
    parser.add_argument('--eval-only', action='store_true',
                        help='Load the checkpoint and evaluate without optimizer updates or checkpoint saves.')
    parser.add_argument("--override", action="append", default=[],
                        help="Explicit OmegaConf key=value override; repeat as needed.")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    # Resolve the single vendored policy implementation after CLI parsing so
    # configuration inspection does not initialize the training stack.
    import sys
    wam_source = str(repo / "train_wam" / "model" / "src")
    if wam_source not in sys.path:
        sys.path.insert(0, wam_source)
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict
    from wam import runtime as wam_runtime
    from wam.utils.config_resolvers import register_default_resolvers
    from train_wam.training.trainer import TrainWAMFasterTrainer

    upstream_configs = repo / "train_wam" / "model" / "configs"
    register_default_resolvers()
    with initialize_config_dir(config_dir=str(upstream_configs), version_base="1.3"):
        cfg = compose(
            config_name="train",
            overrides=["task=robotwin_wam_3cam_384_1e-4"],
        )

    local = OmegaConf.load(args.config.resolve())
    local_data = local.pop("data")
    local.pop("schema")
    # The vendored Hydra tree is structured. TrainWAM owns additional
    # validation/retention policy keys, so admit them only at this composition
    # boundary rather than modifying the vendored schema.
    with open_dict(cfg):
        cfg = OmegaConf.merge(cfg, local)
    with open_dict(cfg):
        cfg.data = local_data
        # The owned reader emits the fixed 14-D state/action contract directly;
        # it has no upstream ``data.train.processor`` configuration subtree.
        cfg.model.proprio_dim = 14
        cfg.model.video_dit_config.action_dim = 14
        cfg.model.action_dit_config.action_dim = 14
        if args.override:
            cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.override))
        cfg.output_dir = str(args.output_dir.resolve())
        # DiffSynth treats ``model_id`` as a hub identifier below its model
        # base directory. Resolve project-relative local assets at runtime so
        # they cannot be mistaken for remote repository IDs.
        for key in ("model_id", "tokenizer_model_id", "action_dit_pretrained_path"):
            value = Path(str(cfg.model[key]))
            if not value.is_absolute() and (repo / value).exists():
                cfg.model[key] = str((repo / value).resolve())
        if cfg.resume:
            resume = Path(str(cfg.resume))
            if not resume.is_absolute():
                cfg.resume = str((repo / resume).resolve())
        if args.smoke:
            cfg.max_steps = 1
            cfg.log_every = 1
            cfg.eval_every = 1
            cfg.save_every = 1
            import os
            cfg.data.train.max_samples = (None if cfg.get("sampling") else
                max(64, cfg.batch_size * int(os.environ.get("WORLD_SIZE", "1"))))
            cfg.data.val.max_samples = 4
            cfg.validation_scope = "smoke_validation_first_4"
            cfg.wandb.enabled = False
            if cfg.get("validation_action_panel", False):
                cfg.batch_size = 1
                cfg.num_workers = 0
                cfg.data.train.max_samples = 8
                cfg.data.val.max_samples = 3
                cfg.validation_scope = "smoke_first_development_episode_early_middle_tail"
        if args.eval_only:
            cfg.eval_only = True
            cfg.wandb.enabled = False

    configure_physical_head(cfg, enabled=args.joint_physical_head)

    # Process-local dependency injection: the vendored package remains
    # unmodified while TrainWAM owns metric policy and SFT behavior.
    wam_runtime.Wan22Trainer = TrainWAMFasterTrainer
    args.output_dir.mkdir(parents=True, exist_ok=True)
    wam_runtime.run_training(cfg)


if __name__ == "__main__":
    main()
