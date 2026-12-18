"""TrainWAM-owned adaptations around the vendored WAM trainer."""
from __future__ import annotations

from contextlib import nullcontext

import json
import math
import os
from pathlib import Path
import shutil
import warnings

import torch
from accelerate.utils import send_to_device
from torch.utils.data import DataLoader, Subset

from wam.trainer import Wan22Trainer
from train_wam.training.sampler import TaskEpochSampler, StratifiedTaskEpochSampler
from awam.contracts.common import copy_verified_file


class TrainWAMFasterTrainer(Wan22Trainer):
    """Keep project-specific W&B policy outside ``train_wam/model``."""

    @staticmethod
    def _apply_dit_only_train_mode(model):
        Wan22Trainer._apply_dit_only_train_mode(model)
        head = getattr(model, "physical_head", None)
        if head is not None:
            head.requires_grad_(True)
            head.train()

    def _trainable_parameters(self, model):
        parameters = super()._trainable_parameters(model)
        head = getattr(model, "physical_head", None)
        if head is not None:
            parameters.extend(head.parameters())
        return parameters

    def __init__(self, model, train_dataset, val_dataset=None, *, cfg):
        if any(getattr(dataset, "review_only", False)
               for dataset in (train_dataset, val_dataset)):
            raise ValueError("review-only dataset inspection cannot be used for training")
        # ZeRO clones master weights while Accelerator.prepare initializes the
        # optimizer. Load a new dataset's policy before those copies exist.
        resume = cfg.get("resume")
        self._preloaded_task_checkpoint = None
        if bool(cfg.get("strict_pretrained_load", False)) and resume:
            path = Path(str(resume))
            if not path.is_dir():
                self._task_checkpoint_audit = self._load_strict_checkpoint(model, path)
                self._task_checkpoint_audit["load_phase"] = "before_optimizer_and_accelerator_prepare"
                self._preloaded_task_checkpoint = str(path.absolute())
                output = Path(str(cfg.output_dir))
                output.mkdir(parents=True, exist_ok=True)
                if int(os.environ.get("RANK", "0")) == 0:
                    self._write_checkpoint_audit(output, self._task_checkpoint_audit)
                if self._task_checkpoint_audit["status"] != "PASS":
                    raise ValueError("pretrained checkpoint is incompatible; see checkpoint_load_audit.json")
        super().__init__(model, train_dataset, val_dataset, cfg=cfg)
        # PyTorch's foreach AdamW materializes a model-sized temporary list.
        # Permit an explicit low-memory path without changing the optimizer,
        # trainable scope, state dtype or update budget.
        optimizer_foreach = cfg.get("optimizer_foreach")
        if optimizer_foreach is not None:
            if type(optimizer_foreach) is not bool:
                raise ValueError("optimizer_foreach must be a boolean")
            for group in self.optimizer.param_groups:
                group["foreach"] = optimizer_foreach
        if str(self.cfg.get("checkpoint_selection_metric", "action_l2")) != "action_l2":
            raise ValueError("TrainWAM WAM checkpoint selection must use action_l2")
        if str(self.cfg.get("checkpoint_retention", "best_and_last")) != "best_and_last":
            raise ValueError("TrainWAM WAM retention must be best_and_last")
        # Disable the vendored val-loss selector. TrainWAM owns selection below.
        self._best_validation_loss = float("-inf")
        self._best_action_l2 = float("inf")
        self._action_l2_candidate = None
        self._last_validation_metrics = None
        self._eval_fixed_sample_seed = int(self.cfg.get("eval_fixed_sample_seed", 42))
        self._validation_scope = str(self.cfg.get(
            "validation_scope", "configured_validation_index"))
        self._task_action_panel = bool(self.cfg.get("validation_action_panel", False))
        if self.accelerator.is_main_process and self.val_dataset is not None:
            samples = []
            if self._task_action_panel:
                indices = self._action_panel_indices()
            else:
                indices = [int(torch.randint(0, len(self.val_dataset), (1,), generator=
                           torch.Generator(device="cpu").manual_seed(
                               self._eval_fixed_sample_seed + rank)).item())
                           for rank in range(self.accelerator.num_processes)]
            for position, index in enumerate(indices):
                rank = position % self.accelerator.num_processes
                entry = {"rank": rank, "validation_index": index}
                schedule = getattr(self.val_dataset, "schedule", None)
                if schedule is not None:
                    entry["sample_id"] = str(schedule[index][1])
                samples.append(entry)
            (Path(self.eval_dir) / "fixed_samples.json").write_text(json.dumps({
                "schema": "train-wam-fixed-validation-panel/v1",
                "seed": self._eval_fixed_sample_seed,
                "world_size": self.accelerator.num_processes,
                "scope": (("frozen_task_temporal_subset" if self.cfg.get("validation_action_panel_max_per_task") else "entire_configured_validation_index") if self._task_action_panel
                          else "one_fixed_sample_per_rank"),
                "samples": samples,
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        best_metadata = Path(self.weights_dir) / "best.json"
        if best_metadata.is_file():
            payload = json.loads(best_metadata.read_text(encoding="utf-8"))
            if payload.get("selection_metric") == "action_l2":
                self._best_action_l2 = float(payload["metric_value"])

    def evaluate(self):
        """Validate actions through the same official cache path as deployment."""
        metrics = self._evaluate_task_action_panel()
        metrics.update(self._evaluate_full_validation_losses())
        metrics["video_metrics_computed"] = False
        metrics["inference_mode"] = "one_pass_future_cache"
        self._last_validation_metrics = dict(metrics)
        if self.accelerator.is_main_process:
            self._action_l2_candidate = dict(metrics)
            (Path(self.eval_dir) / f"task_metrics_step_{self.global_step:06d}.json").write_text(
                json.dumps({"global_step": self.global_step, **metrics}, indent=2,
                           sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        return metrics

    def train(self):
        if bool(self.cfg.get('eval_only', False)):
            metrics = self.evaluate()
            self.accelerator.wait_for_everyone()
            return metrics
        return super().train()

    @staticmethod
    def _checkpoint_reference(path):
        project = Path(__file__).resolve().parents[2]
        value = Path(path).absolute()
        if value.is_relative_to(project):
            return value.relative_to(project).as_posix()
        # Runtime resolves symlinked local model files. Persist the project
        # alias, not a path escaping the workspace to the storage mount.
        alias = project / "data_public/data_models"
        if alias.exists() and value.is_relative_to(alias.resolve()):
            return (Path("data_public/data_models") / value.relative_to(alias.resolve())).as_posix()
        return os.path.relpath(value, project)

    @staticmethod
    def _write_checkpoint_audit(output, audit):
        (Path(output) / "checkpoint_load_audit.json").write_text(
            json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    @classmethod
    def _load_strict_checkpoint(cls, model, path):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if getattr(model, "physical_head", None) is not None:
            model.validate_head_checkpoint(payload)
        modules = {"mot": model.mot, "proprio_encoder": model.proprio_encoder}
        if getattr(model, "physical_head", None) is not None and "physical_head" in payload:
            modules["physical_head"] = model.physical_head
        audit = {"schema": "train-wam-strict-checkpoint-load/v1",
                 "checkpoint": cls._checkpoint_reference(path),
                 "optimizer_restored": False, "training_step_restored": False,
                 "modules": {}, "status": "PASS"}
        if getattr(model, "physical_head", None) is not None and "physical_head" not in payload:
            audit["physical_head_initialization"] = "NEW_RANDOM_HEAD; parent WAM weights strictly loaded"
        for name, module in modules.items():
            if module is None:
                raise ValueError(f"task SFT requires {name}")
            expected = module.state_dict()
            found = payload.get(name, {})
            if not isinstance(found, dict):
                raise ValueError(f"checkpoint state must be a tensor dictionary: {name}")
            invalid = sorted(key for key, value in found.items()
                             if not isinstance(value, torch.Tensor)
                             or not torch.isfinite(value).all())
            missing = sorted(set(expected) - set(found))
            unexpected = sorted(set(found) - set(expected))
            mismatch = {key: {"expected": list(expected[key].shape),
                              "found": list(found[key].shape)}
                        for key in set(expected) & set(found)
                        if key not in invalid and expected[key].shape != found[key].shape}
            audit["modules"][name] = {"expected_tensor_count": len(expected),
                                      "checkpoint_tensor_count": len(found),
                                      "missing_keys": missing, "unexpected_keys": unexpected,
                                      "shape_mismatches": mismatch, "invalid_tensors": invalid}
            if missing or unexpected or mismatch or invalid:
                audit["status"] = "FAIL"
        if audit["status"] == "PASS":
            for name, module in modules.items():
                module.load_state_dict(payload[name], strict=True)
        return audit

    def _audit_optimizer_master_weights(self, *, refresh):
        plugin = getattr(getattr(self.accelerator, "state", None), "deepspeed_plugin", None)
        if plugin is None:
            return {"backend": "ordinary_optimizer", "refresh_required": False}
        optimizer = getattr(self.model, "optimizer", None)
        if optimizer is None:
            optimizer = getattr(getattr(self, "optimizer", None), "optimizer", None)
        stage = int(plugin.deepspeed_config.get("zero_optimization", {}).get("stage", 0))
        if stage not in (1, 2):
            raise ValueError("strict task checkpoint master-weight audit supports DeepSpeed ZeRO stages 1/2")
        if refresh:
            method = getattr(optimizer, "refresh_fp32_params", None)
            if not callable(method):
                raise ValueError("DeepSpeed optimizer cannot refresh master weights after checkpoint load")
            method()
        masters = getattr(optimizer, "single_partition_of_fp32_groups", None)
        partitions = getattr(optimizer, "parallel_partitioned_bit16_groups", None)
        groups = getattr(optimizer, "real_dp_process_group", None)
        if masters is None or partitions is None or groups is None or not masters:
            raise ValueError("DeepSpeed optimizer does not expose auditable master-weight partitions")
        if not len(masters) == len(partitions) == len(groups):
            raise ValueError("DeepSpeed optimizer master partition count differs")
        samples = []
        for index, (master, parts, group) in enumerate(zip(masters, partitions, groups)):
            partition_id = torch.distributed.get_rank(group=group)
            low = parts[partition_id].detach().reshape(-1)
            high = master.detach().reshape(-1)
            if low.numel() != high.numel() or not low.numel():
                raise ValueError("DeepSpeed optimizer master partition shape differs")
            positions = sorted({0, low.numel() // 2, low.numel() - 1})
            low_sample = low[positions].float().cpu()
            high_sample = high[positions].float().cpu()
            if not torch.equal(low_sample, high_sample):
                raise ValueError("DeepSpeed master weights differ from loaded model weights")
            samples.append({"group": index, "partition_rank": partition_id,
                            "positions": positions, "max_abs_error": 0.0})
        return {"backend": "deepspeed", "zero_stage": stage,
                "refresh_required": bool(refresh), "refreshed": bool(refresh),
                "verification": "first/middle/last scalar of each local master partition",
                "samples": samples}

    def _resume_or_load_checkpoint(self):
        """Task SFT requires complete compatible weights and fresh optimizer state."""
        if not bool(self.cfg.get("strict_pretrained_load", False)) or not self.resume:
            return super()._resume_or_load_checkpoint()
        path = Path(str(self.resume))
        if path.is_dir():
            return super()._resume_or_load_checkpoint()
        preloaded = getattr(self, "_preloaded_task_checkpoint", None) == str(path.absolute())
        if preloaded:
            audit = self._task_checkpoint_audit
        else:
            audit = self._load_strict_checkpoint(self.accelerator.unwrap_model(self.model), path)
            audit["load_phase"] = "after_accelerator_prepare_with_master_refresh"
        try:
            if audit["status"] != "PASS":
                raise ValueError("pretrained checkpoint is incompatible; see checkpoint_load_audit.json")
            audit["optimizer_master_weights"] = self._audit_optimizer_master_weights(refresh=not preloaded)
            audit["parameter_scope"] = self._trainable_scope_audit()
        except Exception:
            audit["status"] = "FAIL"
            raise
        finally:
            if self.accelerator.is_main_process:
                self._write_checkpoint_audit(self.output_dir, audit)

    def _trainable_scope_audit(self):
        model = self.accelerator.unwrap_model(self.model)
        result = {}
        for name in ("mot", "proprio_encoder", "physical_head", "vae", "text_encoder"):
            module = getattr(model, name, None)
            parameters = [] if module is None else list(module.parameters())
            result[name] = {"loaded": module is not None,
                            "parameter_count": sum(value.numel() for value in parameters),
                            "trainable_parameter_count": sum(value.numel() for value in parameters if value.requires_grad)}
        return result

    def load_training_state(self, state_dir: str):
        super().load_training_state(state_dir)
        if not bool(self.cfg.get("validation_action_panel", False)):
            return
        if self.cfg.get("resume_schedule_policy") == "retarget_to_config":
            self._retarget_scheduler()
        # The native loop increments epoch only after fetching StopIteration,
        # so an epoch-end checkpoint still records the completed epoch and its
        # final batch. An empty resumed DataLoaderShard does not advance its
        # iteration counter. Normalize this boundary before its first iterator
        # is created, otherwise it silently repeats the previous epoch's seed.
        batches_per_epoch = len(self.train_loader)
        if not 0 <= self.batch_in_epoch <= batches_per_epoch:
            raise ValueError("task checkpoint batch offset is outside the configured epoch")
        if self.batch_in_epoch == batches_per_epoch:
            self.epoch += 1
            self.batch_in_epoch = 0
            self.train_sampler.set_epoch_offset(self.epoch)
            self.train_sampler.clear_resume_batch_offset()

    def _retarget_scheduler(self):
        """Preserve optimizer state and retarget its LR to the authorized horizon."""
        old_lrs = [float(group["lr"]) for group in self.optimizer.param_groups]
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate
            group["initial_lr"] = self.learning_rate
        rebuilt = self._build_scheduler(self.cfg.lr_scheduler_type, self.max_steps,
                                        warmup_steps=int(self.max_steps * .05))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning, module="torch.optim.lr_scheduler")
            for _ in range(self.global_step):
                rebuilt.step()
        self.scheduler.load_state_dict(rebuilt.state_dict())
        if self.accelerator.is_main_process:
            (Path(self.output_dir) / "schedule_retarget.json").write_text(json.dumps({
                "global_step": self.global_step, "max_steps": self.max_steps,
                "warmup_steps": int(self.max_steps * .05), "old_lrs": old_lrs,
                "new_lrs": [float(group["lr"]) for group in self.optimizer.param_groups],
                "optimizer_and_rng_restored": True,
            }, indent=2) + "\n")

    def _init_wandb(self):
        if not self.wandb_enabled or not self.accelerator.is_main_process:
            return
        import wandb
        from omegaconf import OmegaConf
        settings = self.cfg.wandb
        run_id = settings.get("id")
        self.wandb_run = wandb.init(
            entity=settings.workspace, project=settings.project, name=settings.name,
            group=settings.group, mode=settings.mode, dir=self.output_dir,
            id=run_id, resume="allow" if run_id else None,
            config=OmegaConf.to_container(self.cfg, resolve=True))
        self.wandb_run.summary["continuation_status"] = "training"
        (Path(self.output_dir) / "wandb_run.json").write_text(json.dumps({
            "id": self.wandb_run.id, "url": self.wandb_run.url,
            "project": self.wandb_run.project, "entity": self.wandb_run.entity,
        }, indent=2) + "\n")
        history = settings.get("history_jsonl")
        if history:
            first = self.wandb_run.step
            limit = int(settings["history_until_step"])
            with Path(history).open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        continue  # A stopped writer may leave a partial final record.
                    row = json.loads(line)
                    step = int(row["global_step"])
                    if first <= step <= limit:
                        self.wandb_run.log({key: value for key, value in row.items()
                            if key.startswith(("train/", "performance/"))}, step=step)

    def _build_loader(self, dataset, worker_init_fn=None):
        if not bool(self.cfg.get("validation_action_panel", False)) and not self.cfg.get('sampling'):
            return super()._build_loader(dataset, worker_init_fn=worker_init_fn)
        sampling = self.cfg.get('sampling')
        sampler_type = StratifiedTaskEpochSampler if sampling else TaskEpochSampler
        sampling_args = ({'weights_path': sampling['weights'],
                          'weights_sha256': sampling['sha256']} if sampling else {})
        self.train_sampler = sampler_type(
            dataset=dataset, seed=self.seed, batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes, **sampling_args)
        return DataLoader(
            dataset, batch_size=self.batch_size, shuffle=False, sampler=self.train_sampler,
            num_workers=self.num_workers, pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn)

    def compute_training_loss(self, train_model, sample):
        if (bool(self.cfg.get("validation_action_panel", False))
                or "physical_head_target" in sample):
            # Calling an unwrapped custom method bypasses DDP reducer setup
            # and DeepSpeed forward hooks. FastWAM.forward returns training_loss.
            result = self.model(sample)
            loss, details = result
            if not bool(torch.isfinite(loss).all()):
                raise FloatingPointError("task SFT training loss is non-finite")
            for name, value in details.items():
                if not bool(torch.isfinite(torch.as_tensor(value)).all()):
                    raise FloatingPointError(f"task SFT {name} is non-finite")
            return result
        return super().compute_training_loss(train_model, sample)

    @staticmethod
    def _masked_action_totals(prediction, target, action_is_pad, normalizer, raw_target=None):
        """Return per-group absolute/squared sums and true scalar denominators."""
        prediction = torch.as_tensor(prediction).detach().float().cpu()
        target = torch.as_tensor(target).detach().float().cpu()
        if prediction.shape != target.shape or target.ndim != 2 or target.shape[1] != 14:
            raise ValueError("task action inference must match [T,14] supervision")
        pad = torch.as_tensor(action_is_pad).bool().cpu()
        if pad.shape != (target.shape[0],) or bool(pad.all()):
            raise ValueError("task action validation requires a nonempty valid prefix")
        prediction = normalizer.denormalize_action(prediction)
        if raw_target is None:
            target = normalizer.denormalize_action(target)
        else:
            native_target = torch.as_tensor(raw_target).detach().float().cpu()
            if native_target.shape != target.shape or not bool(torch.isfinite(native_target).all()):
                raise ValueError("raw native action target must be finite and match [T,14]")
            target = native_target
        difference = (prediction - target)[~pad].double()
        if not bool(torch.isfinite(difference).all()):
            raise FloatingPointError("task action inference produced non-finite valid actions")
        groups = (tuple(range(14)), tuple(range(6)) + tuple(range(7, 13)),
                  tuple(range(6)), tuple(range(7, 13)), (6, 13))
        return torch.stack([torch.tensor([difference[:, columns].abs().sum().item(),
                                          difference[:, columns].square().sum().item(),
                                          difference[:, columns].numel()], dtype=torch.float64)
                            for columns in groups])

    def _action_panel_indices(self):
        if not getattr(self, "_task_action_panel", True):
            return sorted({int(torch.randint(0, len(self.val_dataset), (1,), generator=
                torch.Generator().manual_seed(self._eval_fixed_sample_seed + rank)).item())
                for rank in range(self.accelerator.num_processes)})
        limit = self.cfg.get("validation_action_panel_max_per_task")
        if limit is None:
            return list(range(len(self.val_dataset)))
        if int(limit) < 1:
            raise ValueError("action panel per-task limit must be positive")
        by_task = {}
        for index, (_, sid, _) in enumerate(self.val_dataset.schedule):
            by_task.setdefault(self.val_dataset.sample_tasks[sid], []).append(index)
        selected = []
        for task, indices in sorted(by_task.items()):
            n = min(len(indices), int(limit))
            selected.extend(indices[round(i*(len(indices)-1)/max(n-1,1))] for i in range(n))
        return sorted(selected)

    @torch.no_grad()
    def _evaluate_task_action_panel(self):
        """Evaluate every frozen validation row using deployed action inference."""
        if self.val_dataset is None:
            raise ValueError("task action panel requires validation data")
        dataset = self.val_dataset
        tasks = sorted(set(dataset.sample_tasks.values()))
        task_indices = {task: index for index, task in enumerate(tasks)}
        totals = torch.zeros((len(tasks), 5, 3), dtype=torch.float64,
                             device=self.accelerator.device)
        sample_counts = torch.zeros(len(tasks), dtype=torch.float64,
                                    device=self.accelerator.device)
        endpoint_categories = ('instruction_end', 'primitive_end', 'instruction_only_end', 'middle_window')
        endpoint_totals = torch.zeros((4, 3, len(tasks), 5, 3), dtype=torch.float64,
                                      device=self.accelerator.device)
        endpoint_counts = torch.zeros((4, len(tasks)), dtype=torch.float64,
                                     device=self.accelerator.device)
        has_endpoints = callable(getattr(dataset, 'endpoint_info', None))
        model = self.accelerator.unwrap_model(self.model)
        head = getattr(model, "physical_head", None)
        head_counts = torch.zeros((5, 3), dtype=torch.float64, device=self.accelerator.device)
        from awam.execution.physical_head import LABELS, capture_video_feature
        was_training = model.dit.training
        model.eval()
        evidence = []
        try:
            for index in self._action_panel_indices()[self.accelerator.process_index::self.accelerator.num_processes]:
                sample = dataset[index]
                row = dataset.row(index)
                kwargs = {
                    "input_image": sample["video"][:, 0].unsqueeze(0),
                    "num_video_frames": sample["video"].shape[1],
                    "action_horizon": sample["action"].shape[0],
                    "proprio": sample["proprio"][0],
                    "num_inference_steps": self.eval_num_inference_steps,
                    "seed": self._eval_fixed_sample_seed + index,
                    "tiled": False,
                }
                if "context" in sample:
                    kwargs.update(prompt=None, context=sample["context"],
                                  context_mask=sample["context_mask"])
                else:
                    kwargs["prompt"] = sample["prompt"]
                # Native inference owns its precision; no whole-model autocast.
                with (capture_video_feature(model) if head is not None else nullcontext()) as captured:
                    prediction = model.infer_action_one_pass_future_cache(**kwargs)["action"]
                if head is not None:
                    logits = head(captured.feature.to(next(head.parameters())))[0]
                    guessed = torch.cat((torch.nn.functional.one_hot(logits[:3].argmax(), 3),
                                         (logits[3:].sigmoid() >= .5).long())).bool()
                    target = sample["physical_head_target"].to(guessed.device).bool()
                    mask = sample["physical_head_mask"].to(guessed.device).bool()
                    head_counts += torch.stack((mask, mask & (guessed == target),
                                                mask & target), dim=1).to(head_counts)

                local = self._masked_action_totals(prediction, sample["action"],
                    sample["action_is_pad"], dataset.normalizer,
                    raw_target=(dataset.raw_action_target(index)
                                if hasattr(dataset, "raw_action_target") else None))
                task_index = task_indices[row["task"]]
                totals[task_index] += local.to(self.accelerator.device)
                sample_counts[task_index] += 1
                if has_endpoints:
                    from train_wam.training.endpoints import tail_mask
                    flags = dataset.endpoint_info(index)
                    raw = dataset.raw_action_target(index) if hasattr(dataset, 'raw_action_target') else None
                    for ci, category in enumerate(endpoint_categories):
                        if not flags[category]:
                            continue
                        endpoint_counts[ci, task_index] += 1
                        for ti, size in enumerate((0, 4, 8)):
                            pad = sample['action_is_pad'] if size == 0 else ~tail_mask(sample['action_is_pad'], size)
                            values = self._masked_action_totals(prediction, sample['action'], pad,
                                                               dataset.normalizer, raw_target=raw)
                            endpoint_totals[ci, ti, task_index] += values.to(self.accelerator.device)
                evidence.append({"sample_id": row["sample_id"], "task": row["task"],
                                 "valid_action_rows": int(local[0, 2].item()) // 14,
                                 "seed": kwargs["seed"], "action_l1": float(local[0, 0] / local[0, 2]),
                                 "action_l2": float(local[0, 1] / local[0, 2])})
        finally:
            if was_training:
                self._set_dit_only_train_mode()
        (Path(self.eval_dir) / f"task_samples_step_{self.global_step:06d}_rank_{self.accelerator.process_index:03d}.jsonl").write_text(
            "".join(json.dumps(item, sort_keys=True, allow_nan=False) + "\n" for item in evidence),
            encoding="utf-8")
        totals = self.accelerator.reduce(totals, reduction="sum").cpu()
        sample_counts = self.accelerator.reduce(sample_counts, reduction="sum").cpu()
        endpoint_totals = self.accelerator.reduce(endpoint_totals, reduction='sum').cpu()
        endpoint_counts = self.accelerator.reduce(endpoint_counts, reduction='sum').cpu()
        if int(sample_counts.sum().item()) != len(self._action_panel_indices()):
            raise RuntimeError("task validation action-panel denominator drift")
        group_names = ("action", "joint", "left_arm", "right_arm", "gripper")

        def summarize(values):
            output = {}
            for name, value in zip(group_names, values):
                if value[2] <= 0:
                    continue
                output[f"{name}_l1"] = float(value[0] / value[2])
                output[f"{name}_l2"] = float(value[1] / value[2])
            output["valid_action_rows"] = int(values[0, 2].item()) // 14
            return output

        head_metrics = {}
        if head is not None:
            counts = self.accelerator.reduce(head_counts, reduction="sum").cpu()
            head_metrics = {
                "inference_physical_head_reference": {
                    "scope": "dataset reference agreement; not executed simulator GT",
                    "inference_mode": "one_pass_future_cache",
                    "labels": {label: {"known": int(row[0]), "positive": int(row[2]),
                        "agreement": float(row[1] / row[0]) if row[0] else None}
                        for label, row in zip(LABELS, counts)},
                }
            }
        endpoint_metrics = {}
        if has_endpoints:
            for ci, category in enumerate(endpoint_categories):
                endpoint_metrics[category] = {'sample_count': int(endpoint_counts[ci].sum()),
                    **{label: {**summarize(endpoint_totals[ci, ti].sum(dim=0)),
                        'per_task': {task: {'sample_count': int(endpoint_counts[ci, j]),
                            **summarize(endpoint_totals[ci, ti, j])}
                            for j, task in enumerate(tasks) if endpoint_counts[ci, j] > 0}}
                        for ti, label in enumerate(('full_window', 'tail_4', 'tail_8'))}}
        return {**summarize(totals.sum(dim=0)), **head_metrics,
                'endpoint_metrics': endpoint_metrics,
                'endpoint_metric_policy': 'overlapping instruction/primitive categories; final4/8 valid actions; padding excluded; denormalized target units match overall metrics',
                "rollout_panel_scope": ("fixed_validation_panel" if not getattr(self, "_task_action_panel", True) else
                    "frozen_task_temporal_subset" if self.cfg.get("validation_action_panel_max_per_task") else "entire_configured_validation_index"),
                "rollout_panel_sample_count": len(self._action_panel_indices()),
                "action_metric_units": "native_radians_and_normalized_gripper_commands",
                "action_metric_target": ("raw_native_actions_before_normalization_clipping" if hasattr(dataset, "raw_action_target") else "denormalized_training_targets"),
                "action_l2_definition": "mean_squared_error_over_valid_scalar_targets",
                "action_inference_mode": "one_pass_future_cache",
                "action_inference_steps": self.eval_num_inference_steps,
                "per_task": {task: {"sample_count": int(sample_counts[index]),
                                     **summarize(totals[index])}
                             for index, task in enumerate(tasks) if sample_counts[index] > 0}}

    @torch.no_grad()
    def _evaluate_full_validation_losses(self):
        """Evaluate every frozen validation-index row exactly once.

        Each rank owns a disjoint strided subset; unlike a distributed sampler,
        this does not pad or repeat rows. Native total/action/video diffusion
        losses are accumulated with their true batch denominators.
        """
        if self.val_dataset is None:
            return {}
        model = self.accelerator.unwrap_model(self.model)
        was_dit_training = model.dit.training
        model.eval()
        local_indices = range(
            self.accelerator.process_index,
            len(self.val_dataset),
            self.accelerator.num_processes,
        )
        loader = DataLoader(
            Subset(self.val_dataset, local_indices),
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        names = ("val_loss", "loss_action", "loss_video")
        head_names = ("loss_physical_head", "physical_head_loss_result", "physical_head_loss_consequence", "physical_head_result_accuracy") if getattr(model, "physical_head", None) is not None else ()
        names += head_names
        sums = torch.zeros(len(names), device=self.accelerator.device, dtype=torch.float64)
        count = torch.zeros((), device=self.accelerator.device, dtype=torch.float64)
        devices = ([(self.accelerator.device.index
                     if self.accelerator.device.index is not None else torch.cuda.current_device())]
                   if self.accelerator.device.type == "cuda" else [])
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self._eval_fixed_sample_seed + self.accelerator.process_index)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(
                    self._eval_fixed_sample_seed + self.accelerator.process_index)
            for sample in loader:
                sample = send_to_device(sample, self.accelerator.device)
                with self.accelerator.autocast():
                    result = model.training_loss(sample)
                if not isinstance(result, tuple) or len(result) < 2:
                    raise TypeError("WAM training_loss must return (loss, loss_dict)")
                loss, loss_dict = result[:2]
                missing = {"loss_action", "loss_video"} - set(loss_dict)
                if missing:
                    raise KeyError(f"validation loss_dict is missing {sorted(missing)}")
                batch_count = int(sample["video"].shape[0])
                values = (loss.detach(), loss_dict["loss_action"], loss_dict["loss_video"]) + tuple(loss_dict[name] for name in head_names)
                for index, value in enumerate(values):
                    sums[index] += torch.as_tensor(
                        value, device=self.accelerator.device, dtype=torch.float64
                    ) * batch_count
                count += batch_count
        totals = self.accelerator.reduce(torch.cat((sums, count.reshape(1))), reduction="sum")
        sample_count = int(totals[-1].item())
        if sample_count != len(self.val_dataset):
            raise RuntimeError(
                "full validation denominator drift: "
                f"{sample_count} != {len(self.val_dataset)}")
        if was_dit_training:
            self._set_dit_only_train_mode()
        means = totals[:-1] / totals[-1]
        return {
            "val_loss": float(means[0].item()),
            "val_loss_action": float(means[1].item()),
            "val_loss_video": float(means[2].item()),
            "sample_count": sample_count,
            "evaluation_scope": self._validation_scope,
            **{f"val_{name}": float(means[3+index].item()) for index, name in enumerate(head_names)},
        }

    @staticmethod
    def _replace_with_link_or_copy(source: Path, target: Path) -> None:
        temporary = target.with_name(f".{target.name}.{os.getpid()}")
        if temporary.exists():
            temporary.unlink()
        try:
            os.link(source, temporary)
        except OSError:
            copy_verified_file(source, temporary)
        temporary.replace(target)

    def save_checkpoint(self):
        info = super().save_checkpoint()
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            current_weight = Path(info["weights_path"])
            current_state = Path(info["state_path"])
            last_weight = Path(self.weights_dir) / "last.pt"
            self._replace_with_link_or_copy(current_weight, last_weight)
            (Path(self.weights_dir) / "last.json").write_text(json.dumps({
                "schema": "train-wam-last-checkpoint/v1",
                "global_step": self.global_step,
                "weights_path": str(last_weight),
                "state_path": str(current_state),
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            candidate = self._action_l2_candidate
            if candidate is not None:
                action_l2 = float(candidate["action_l2"])
                if action_l2 < self._best_action_l2:
                    self._best_action_l2 = action_l2
                    best_weight = Path(self.weights_dir) / "best.pt"
                    self._replace_with_link_or_copy(current_weight, best_weight)
                    (Path(self.weights_dir) / "best.json").write_text(json.dumps({
                        "schema": "train-wam-validation-selected-checkpoint/v1",
                        "global_step": self.global_step,
                        "epoch": self.global_step / self.optimizer_steps_per_epoch,
                        "selection_metric": "action_l2",
                        "selection_scope": candidate.get("rollout_panel_scope", "fixed_validation_panel"),
                        "metric_value": action_l2,
                        "weights_path": str(best_weight),
                        "evaluation": candidate,
                    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            # Fixed aliases above retain the deployable best and last weights.
            # Remove numbered weight snapshots and all non-last resume states.
            for path in Path(self.weights_dir).glob("step_*.pt"):
                path.unlink()
            for path in Path(self.state_dir).iterdir():
                if path.is_dir() and path != current_state:
                    shutil.rmtree(path)
        self._action_l2_candidate = None
        self.accelerator.wait_for_everyone()
        return {
            "weights_path": str(Path(self.weights_dir) / "last.pt")
                if self.accelerator.is_main_process else None,
            "state_path": info["state_path"],
        }

    def _wandb_log(self, payload: dict):
        if bool(self.cfg.get("validation_action_panel", False)) and self.accelerator.is_main_process:
            # Persist mechanism evidence even when external logging is disabled.
            for name, value in payload.items():
                if name.startswith("train/") and not math.isfinite(float(value)):
                    raise FloatingPointError(f"task SFT metric {name} is non-finite")
            if any(str(key).startswith("train/") for key in payload):
                with (Path(self.output_dir) / "training_metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps({"global_step": self.global_step,
                                             "finite_training_metrics": True,
                                             **payload}, sort_keys=True, allow_nan=False) + "\n")
        if any(str(key).startswith("eval/") for key in payload):
            mapping = {
                "eval/val_loss": "eval/loss",
                "eval/psnr_rg": "eval/psnr_rollout_vs_gt",
                "eval/ssim_rg": "eval/ssim_rollout_vs_gt",
                "eval/psnr_rd": "eval/psnr_rollout_vs_decode",
                "eval/ssim_rd": "eval/ssim_rollout_vs_decode",
                "eval/psnr_dg": "eval/psnr_decode_vs_gt",
                "eval/ssim_dg": "eval/ssim_decode_vs_gt",
                "eval/action_l1": "eval/action_l1",
                "eval/action_l2": "eval/action_l2",
            }
            # Full-validation loss does not run rollout/VAE inference.  The
            # vendored trainer uses zero placeholders for those absent fields;
            # do not publish placeholders as measurements.
            payload = {
                target: payload[source]
                for source, target in mapping.items()
                if source in payload
            }
            metrics = self._last_validation_metrics or {}
            for category, endpoint in metrics.get('endpoint_metrics', {}).items():
                payload[f'eval/endpoint/{category}/sample_count'] = endpoint['sample_count']
                for tail in ('full_window', 'tail_4', 'tail_8'):
                    for key, value in endpoint[tail].items():
                        if isinstance(value, (int, float)):
                            payload[f'eval/endpoint/{category}/{tail}/{key}'] = value
            for source, target in (
                ("val_loss_action", "eval/loss_action"),
                ("val_loss_video", "eval/loss_video"),
                ("sample_count", "eval/sample_count"),
            ):
                if source in metrics:
                    payload[target] = metrics[source]
            payload.update({f"eval/{key[4:]}": value for key, value in metrics.items()
                            if key.startswith("val_physical_head") or key == "val_loss_physical_head"})
            if metrics.get("video_metrics_computed") is False:
                payload = {key: value for key, value in payload.items()
                           if not key.startswith(("eval/psnr", "eval/ssim"))}
                payload.update({f"eval/{name}": metrics[name]
                                for name in ("joint_l1", "joint_l2", "left_arm_l2",
                                             "right_arm_l2", "gripper_l1", "gripper_l2",
                                             "valid_action_rows") if name in metrics})
        return super()._wandb_log(payload)
