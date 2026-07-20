from __future__ import annotations

import csv
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch

from .augmentation import Augmentation
from .config import resolve_path
from .models import build_model, count_parameters, load_compatible_weights, model_state_dict
from .objective import sparse_metrics
from .problem import load_problem
from .sampler import RandomWalkMiddleSampler, SparseQBatch, make_generator


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _autocast(device: torch.device, mode: str):
    if mode in {"none", "fp32"}:
        return nullcontext()
    dtype = torch.bfloat16 if mode == "bf16" else torch.float16
    if device.type not in {"cuda", "cpu"} or (device.type == "cpu" and dtype == torch.float16):
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def _append_csv(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _atomic_json(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_torch(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    temporary.replace(path)


def _validation_set(sampler: RandomWalkMiddleSampler, size: int, batch_size: int) -> SparseQBatch:
    pieces = []
    for start in range(0, size, batch_size):
        pieces.append(sampler.sample(min(batch_size, size - start), debug=True).cpu())
    return SparseQBatch(*(torch.cat([getattr(piece, field) for piece in pieces])
                          for field in ("states", "pivots", "previous_actions", "next_actions")))


class Trainer:
    def __init__(self, config: dict[str, Any], config_path: Path):
        self.config = config
        self.config_path = config_path
        training = config["training"]
        self.device = resolve_device(str(training.get("device", "auto")))
        self.seed = int(training.get("seed", 42))
        random.seed(self.seed)
        torch.manual_seed(self.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            torch.backends.cuda.matmul.allow_tf32 = bool(training.get("allow_tf32", True))
        self.problem = load_problem(config["problem"], config_path, self.device)
        rng_device = str(config["sampler"].get("rng_device", "training_device"))
        self.train_generator = make_generator(self.device, self.seed, rng_device)
        self.val_generator = make_generator(self.device, self.seed + 1_000_000, rng_device)
        self.train_sampler = RandomWalkMiddleSampler(self.problem, config["sampler"], self.train_generator)
        self.val_sampler = RandomWalkMiddleSampler(self.problem, config["sampler"], self.val_generator)
        self.augmentation = Augmentation(config["augmentation"], self.problem, config["sampler"], config_path)
        self.model = build_model(config["model"], self.problem, config_path, self.device)
        if training.get("data_parallel") and self.device.type == "cuda":
            self.model = torch.nn.DataParallel(self.model)
        initial = config["model"].get("initial_weights")
        self.initialization = None
        if initial:
            self.initialization = load_compatible_weights(self.model, resolve_path(initial, config_path), self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=float(training["lr"]),
            weight_decay=float(training.get("weight_decay", 0.0)),
        )
        self.start_epoch = 1
        self.best_loss = math.inf
        self.best_epoch = 0
        self.amp = str(training.get("amp", "fp32"))
        self.scaler = torch.amp.GradScaler(
            "cuda" if self.device.type == "cuda" else "cpu",
            enabled=self.device.type == "cuda" and self.amp == "fp16",
        )
        artifacts = config["artifacts"]
        self.output = resolve_path(artifacts["output_dir"], config_path)
        self.output.mkdir(parents=True, exist_ok=True)
        self.run_id = str(artifacts.get("run_id") or int(time.time()))
        self.stem = f"{config['name']}_{self.run_id}"
        self.best_path = self.output / f"{self.stem}_best.pt"
        self.latest_path = self.output / f"{self.stem}_latest.pt"
        self.final_path = self.output / f"{self.stem}_final.pt"
        self.log_path = self.output / f"train_{self.stem}.csv"
        self.metadata_path = self.output / f"model_{self.stem}.json"
        self.export_legacy_weights = bool(artifacts.get("export_legacy_weights", False))
        self.best_weights_path = self.output / f"{self.stem}_best.pth"
        self.final_weights_path = self.output / f"{self.stem}_final.pth"
        resume = training.get("resume")
        if resume:
            self._resume(resolve_path(resume, config_path))

    def _checkpoint(self, epoch: int) -> dict[str, Any]:
        payload = {
            "schema_version": 1, "epoch": epoch, "best_val_loss": self.best_loss,
            "model_state_dict": model_state_dict(self.model), "optimizer_state_dict": self.optimizer.state_dict(),
            "train_generator_state": self.train_generator.get_state(), "torch_rng_state": torch.get_rng_state(),
            "config": self.config,
        }
        if torch.cuda.is_available():
            payload["cuda_rng_states"] = torch.cuda.get_rng_state_all()
        return payload

    def _resume(self, path: Path) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        target_model = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        target_model.load_state_dict(payload["model_state_dict"])
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.train_generator.set_state(payload["train_generator_state"].cpu())
        torch.set_rng_state(payload["torch_rng_state"].cpu())
        if self.device.type == "cuda" and "cuda_rng_states" in payload:
            torch.cuda.set_rng_state_all([state.cpu() for state in payload["cuda_rng_states"]])
        self.start_epoch = int(payload["epoch"]) + 1
        self.best_loss = float(payload["best_val_loss"])

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.config["name"], "device": str(self.device), "state_size": self.problem.state_size,
            "num_classes": self.problem.num_classes, "num_actions": self.problem.num_actions,
            "parameters": count_parameters(self.model), "sampler": self.config["sampler"],
            "augmentation": self.config["augmentation"], "model": self.config["model"],
        }

    def _batch_loss(self, batch: SparseQBatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        prepared = self.augmentation.prepare(batch)
        with _autocast(self.device, self.amp):
            predictions = self.model(prepared.states)
            sparse_loss = predictions.float().sub(prepared.targets).pow(2).masked_select(prepared.mask).mean()
            base_predictions = predictions.index_select(0, prepared.identity_rows)
            base_metrics = sparse_metrics(
                base_predictions, batch, margin=float(self.config["objective"].get("top1_margin", 1.0)),
                margin_weight=float(self.config["objective"].get("top1_margin_weight", 0.0)),
            )
            symmetry_loss = self.augmentation.equivariance_loss(
                self.model, batch, base_predictions, self.train_generator
            )
            loss = sparse_loss + float(self.config["augmentation"].get("equivariance_weight", 0.0)) * symmetry_loss
            loss = loss + float(self.config["objective"].get("top1_margin_weight", 0.0)) * base_metrics.metrics["margin_loss"]
        metrics = dict(base_metrics.metrics)
        metrics.update(loss=loss, sparse_mse=sparse_loss, symmetry_loss=symmetry_loss)
        return loss, metrics

    def evaluate(self, validation: SparseQBatch) -> dict[str, float]:
        self.model.eval()
        totals: dict[str, float] = {}
        items = 0
        batch_size = int(self.config["training"]["val_batch_size"])
        with torch.no_grad():
            for start in range(0, validation.states.size(0), batch_size):
                batch = SparseQBatch(*(value[start:start + batch_size].to(self.device)
                                       for value in (validation.states, validation.pivots,
                                                     validation.previous_actions, validation.next_actions)))
                _, metrics = self._batch_loss(batch)
                count = batch.states.size(0)
                for key, value in metrics.items():
                    totals[key] = totals.get(key, 0.0) + float(value.item()) * count
                items += count
        return {key: value / items for key, value in totals.items()}

    def train(self) -> dict[str, Any]:
        cfg = self.config["training"]
        validation = _validation_set(self.val_sampler, int(cfg["val_size"]), int(cfg["val_batch_size"]))
        metadata = {**self.describe(), "config": self.config, "run_id": self.run_id,
                    "initialization": self.initialization, "complete": False}
        _atomic_json(metadata, self.metadata_path)
        print(json.dumps({"event": "start", **self.describe()}, sort_keys=True), flush=True)
        last_validation = None
        for epoch in range(self.start_epoch, int(cfg["epochs"]) + 1):
            started = time.perf_counter()
            self.model.train()
            totals: dict[str, float] = {}
            items = 0
            for _ in range(int(cfg["steps_per_epoch"])):
                batch = self.train_sampler.sample(int(cfg["batch_size"]))
                loss, metrics = self._batch_loss(batch)
                self.optimizer.zero_grad(set_to_none=True)
                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    if float(cfg.get("grad_clip", 0)):
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(cfg["grad_clip"]))
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    if float(cfg.get("grad_clip", 0)):
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), float(cfg["grad_clip"]))
                    self.optimizer.step()
                count = batch.states.size(0)
                for key, value in metrics.items():
                    totals[key] = totals.get(key, 0.0) + float(value.detach().item()) * count
                items += count
            row: dict[str, Any] = {"epoch": epoch, **{f"train_{key}": value / items for key, value in totals.items()},
                                   "seconds": time.perf_counter() - started, "vertices_seen": items}
            if epoch == 1 or epoch % int(cfg["val_every"]) == 0 or epoch == int(cfg["epochs"]):
                last_validation = self.evaluate(validation)
                row.update({f"val_{key}": value for key, value in last_validation.items()})
                if last_validation["loss"] < self.best_loss:
                    self.best_loss, self.best_epoch = last_validation["loss"], epoch
                    _atomic_torch(self._checkpoint(epoch), self.best_path)
                    if self.export_legacy_weights:
                        _atomic_torch(model_state_dict(self.model), self.best_weights_path)
            _append_csv(self.log_path, row)
            if epoch % int(cfg["save_every"]) == 0 or epoch == int(cfg["epochs"]):
                _atomic_torch(self._checkpoint(epoch), self.latest_path)
            if epoch == 1 or epoch % int(cfg.get("log_every", 1)) == 0 or epoch == int(cfg["epochs"]):
                print(json.dumps({"event": "epoch", **row}, sort_keys=True), flush=True)
        _atomic_torch(self._checkpoint(int(cfg["epochs"])), self.final_path)
        if self.export_legacy_weights:
            _atomic_torch(model_state_dict(self.model), self.final_weights_path)
        metadata.update(complete=True, best_epoch=self.best_epoch, best_val_loss=self.best_loss,
                        last_validation=last_validation, best_checkpoint=str(self.best_path),
                        final_checkpoint=str(self.final_path),
                        best_weights=str(self.best_weights_path) if self.export_legacy_weights else None,
                        final_weights=str(self.final_weights_path) if self.export_legacy_weights else None)
        _atomic_json(metadata, self.metadata_path)
        return metadata
