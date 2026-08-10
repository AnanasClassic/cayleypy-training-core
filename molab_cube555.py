import marimo

__generated_with = "0.14.17"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    import marimo as mo
    import torch

    ROOT = Path(__file__).resolve().parent
    CONFIG_PATH = ROOT / "configs" / "cube555_molab_generic_transformer.json"
    return CONFIG_PATH, ROOT, Path, json, mo, os, subprocess, sys, torch


@app.cell
def _(ROOT, subprocess, sys):
    # Keep the notebook self-contained when opened directly from GitHub in molab.
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-e", str(ROOT)],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    _installed = True
    return (_installed,)


@app.cell
def _(_installed):
    from unified_training.config import load_config, resolve_path
    from unified_training.trainer import Trainer
    return Trainer, load_config, resolve_path


@app.cell
def _(mo, torch):
    if torch.cuda.is_available():
        _gpu = torch.cuda.get_device_name(0)
        _vram = torch.cuda.get_device_properties(0).total_memory / 2**30
        _device_text = f"**GPU:** {_gpu} — {_vram:.1f} GiB VRAM"
    else:
        _device_text = "**GPU:** CUDA is not available. Attach a GPU before production training."
    mo.md(
        f"""
        # 5×5×5 Cayleypy training on molab

        {_device_text}

        Runs are intentionally split into chunks. Every chunk resumes from the latest full
        checkpoint and ends by writing another checkpoint, so a molab restart does not mean
        starting training from zero.
        """
    )
    return


@app.cell
def _(mo):
    epochs_per_run = mo.ui.number(
        start=1, stop=512, step=1, value=32, label="Epochs in this interactive chunk"
    )
    batch_size = mo.ui.number(
        start=128, stop=8192, step=128, value=2048, label="Batch size"
    )
    start = mo.ui.run_button(label="Train / resume next chunk")
    mo.vstack([epochs_per_run, batch_size, start])
    return batch_size, epochs_per_run, start


@app.cell
def _(
    CONFIG_PATH,
    Trainer,
    batch_size,
    epochs_per_run,
    load_config,
    mo,
    os,
    resolve_path,
    start,
    torch,
):
    _status = "Press **Train / resume next chunk** to start."
    if start.value:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; attach a molab GPU first")

        _cfg, _ = load_config(CONFIG_PATH)
        _cfg["training"]["batch_size"] = int(batch_size.value)
        _output = resolve_path(_cfg["artifacts"]["output_dir"], CONFIG_PATH)
        _run_id = str(_cfg["artifacts"]["run_id"])
        _stem = f"{_cfg['name']}_{_run_id}"
        _latest = _output / f"{_stem}_latest.pt"

        _current_epoch = 0
        if _latest.exists():
            _payload = torch.load(_latest, map_location="cpu", weights_only=False)
            _current_epoch = int(_payload["epoch"])
            _cfg["training"]["resume"] = str(_latest)

        _target_epoch = _current_epoch + int(epochs_per_run.value)
        _cfg["training"]["epochs"] = _target_epoch
        _trainer = Trainer(_cfg, CONFIG_PATH)
        _metadata = _trainer.train()

        # Optional second copy outside molab. Set HF_REPO_ID and HF_TOKEN at runtime;
        # never commit a token into this public-but-undiscoverable notebook.
        _hf_repo = os.environ.get("HF_REPO_ID")
        _hf_token = os.environ.get("HF_TOKEN")
        _backup = "molab persistent storage only"
        if _hf_repo and _hf_token:
            try:
                from huggingface_hub import HfApi
            except ImportError:
                import subprocess as _subprocess
                import sys as _sys

                _subprocess.run(
                    [_sys.executable, "-m", "pip", "install", "huggingface_hub"],
                    check=True,
                    stdout=_subprocess.DEVNULL,
                )
                from huggingface_hub import HfApi

            _api = HfApi(token=_hf_token)
            _api.create_repo(repo_id=_hf_repo, repo_type="model", private=True, exist_ok=True)
            _paths = [
                _trainer.latest_path,
                _trainer.best_path,
                _trainer.best_weights_path,
                _trainer.log_path,
                _trainer.metadata_path,
            ]
            for _path in _paths:
                if _path.exists():
                    _api.upload_file(
                        path_or_fileobj=str(_path),
                        path_in_repo=_path.name,
                        repo_id=_hf_repo,
                        repo_type="model",
                    )
            _backup = f"also synced to Hugging Face model repo `{_hf_repo}`"

        _status = (
            f"Completed epochs {_current_epoch + 1}–{_target_epoch}. "
            f"Best validation loss: {_metadata['best_val_loss']:.6g}. Checkpoint {_backup}."
        )

    mo.md(_status)
    return


@app.cell
def _(CONFIG_PATH, json, load_config, mo, resolve_path):
    _cfg, _ = load_config(CONFIG_PATH)
    _output = resolve_path(_cfg["artifacts"]["output_dir"], CONFIG_PATH)
    _stem = f"{_cfg['name']}_{_cfg['artifacts']['run_id']}"
    _latest = _output / f"{_stem}_latest.pt"
    _best = _output / f"{_stem}_best.pt"
    mo.md(
        f"""
        ### Current recipe

        - `K_max = {_cfg['sampler']['k_max']}`
        - model: `{_cfg['model']['kwargs']['transformer_d_model']}d × {_cfg['model']['kwargs']['transformer_layers']} layers`
        - BF16: `{_cfg['training']['amp']}`
        - GPU RNG: `{_cfg['sampler']['rng_device']}`
        - checkpoint every epoch (`{_cfg['training']['steps_per_epoch']}` optimizer steps)
        - latest exists: `{_latest.exists()}`
        - best exists: `{_best.exists()}`

        Do not change model width/depth while resuming the same checkpoint. For an architecture
        experiment, use a new `artifacts.run_id`.
        """
    )
    return


if __name__ == "__main__":
    app.run()
