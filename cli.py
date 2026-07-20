from __future__ import annotations

import argparse
import json

from .config import apply_overrides, load_config
from .trainer import Trainer


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Train permutation-puzzle models from a unified config.")
    result.add_argument("config")
    result.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
    result.add_argument("--dry-run", action="store_true")
    result.add_argument("--smoke", action="store_true")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    config, path = load_config(args.config)
    overrides = list(args.set)
    if args.smoke:
        overrides += [
            "training.device=\"cpu\"", "training.amp=\"fp32\"", "training.epochs=2",
            "training.steps_per_epoch=2", "training.batch_size=16", "training.val_size=32",
            "training.val_batch_size=16", "training.val_every=1", "training.save_every=1",
            "artifacts.output_dir=\"../artifacts/smoke\"",
            "artifacts.run_id=\"smoke\"",
        ]
    config = apply_overrides(config, overrides)
    trainer = Trainer(config, path)
    if args.dry_run:
        print(json.dumps(trainer.describe(), indent=2, sort_keys=True, default=str))
        return 0
    trainer.train()
    return 0
