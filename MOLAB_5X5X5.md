# 5×5×5 training on molab

This branch adapts the unified sparse-Q random-walk trainer to the Kaggle 5×5×5 cube generators and to molab's interactive GPU environment.

## What is included

- Kaggle 5×5×5 solved target (`150` coordinates).
- The exact 30 Kaggle generators, split into six small reviewable shards and loaded through `assets/cube555/p555.json`.
- `K_max = 70`.
- GPU-resident RNG and inverse filtering (`training_device` + `skip_index`).
- BF16 training.
- A generic 150-facelet transformer layout.
- A conservative baseline transformer (`d_model=256`, 4 layers, FFN 1024, 8 heads; about 3.31M trainable parameters).
- Checkpoint after every epoch, with 64 optimizer steps per epoch.
- An interactive marimo notebook, `molab_cube555.py`, that trains in bounded chunks and automatically resumes from the latest checkpoint.
- Optional Hugging Face model-repository backup after every completed interactive chunk.

The default recipe is:

```text
configs/cube555_molab_generic_transformer.json
```

## Why the notebook uses chunks

Do not treat a free notebook GPU like a durable batch server. A chunked workflow gives three useful properties:

1. every completed chunk ends with a full checkpoint;
2. the next click automatically resumes from that checkpoint;
3. control returns to the marimo UI regularly instead of relying on one unattended process for the whole session.

The default chunk is 32 epochs. With 64 optimizer steps per epoch, a normal checkpoint is also written every 64 optimizer steps. If a kernel dies between checkpoints, the maximum training loss is one epoch rather than the entire session.

The full `.pt` checkpoint contains model weights, AdamW state, the training generator state, the PyTorch CPU RNG state, and CUDA RNG states. Resume therefore restores the training state, not just the neural-network weights.

## First molab run

1. Open `molab_cube555.py` in molab from this GitHub branch.
2. Attach the GPU from the notebook specs control.
3. Run the notebook.
4. Confirm that it reports a CUDA GPU.
5. Keep the first run small (for example, 1–2 epochs) to validate the environment.
6. Then use 32-epoch chunks initially.

The notebook installs this repository editable into its runtime and uses the production config. It automatically detects:

```text
artifacts/cube555/cube555-molab-rw-q_cube555-molab_latest.pt
```

and resumes when that file exists.

You can also run the core directly:

```bash
python -m pip install -e .
python -m unified_training configs/cube555_molab_generic_transformer.json --dry-run
python -m unified_training configs/cube555_molab_generic_transformer.json --smoke
python -m unified_training configs/cube555_molab_generic_transformer.json
```

Manual resume:

```bash
python -m unified_training configs/cube555_molab_generic_transformer.json \
  --set training.resume="../artifacts/cube555/cube555-molab-rw-q_cube555-molab_latest.pt"
```

## Checkpoint strategy

Use two layers for any run whose result would be painful to lose.

### Layer 1: molab notebook storage

Keep `artifacts/cube555/` in the notebook workspace. The trainer writes checkpoint files atomically (temporary file followed by rename), so a process dying during a write should not replace a valid checkpoint with a partially written file.

Important files:

```text
*_latest.pt   # full state; preferred resume source
*_best.pt     # full state at best validation loss
*_best.pth    # bare model weights for inference / legacy loaders
*_final.pt    # full state after a completed run/chunk
train_*.csv   # training history
model_*.json  # resolved run metadata
```

`latest.pt` is the important disaster-recovery file. `best.pth` is not sufficient for exact training resume because it does not contain optimizer and RNG state.

### Layer 2: external copy (recommended)

For expensive runs, set these at runtime (never commit a token):

```text
HF_REPO_ID=<your-private-model-repo>
HF_TOKEN=<write-token>
```

After each completed notebook chunk, `molab_cube555.py` uploads `latest.pt`, `best.pt`, `best.pth`, the log, and metadata to a private Hugging Face model repository. This is deliberately optional: the training core itself has no mandatory Hugging Face dependency.

If you do not want Hugging Face, use another object store (S3/R2/GCS/etc.) and copy the same files after chunks. Git itself is a poor checkpoint store: frequent binary checkpoint rewrites permanently bloat repository history.

## Performance tuning on RTX Pro 6000 Blackwell

Do not enlarge the transformer before measuring the baseline. The 96 GB VRAM is useful mainly because it lets us use a large batch; it does not make extra FLOPs free.

Start with:

```text
d_model = 256
layers  = 4
heads   = 8
ff_dim  = 1024
batch   = 2048
BF16
K_max   = 70
```

For the first meaningful benchmark record:

```text
optimizer steps / second
vertices / second
peak VRAM
GPU utilization
validation loss / top-1 metrics versus vertices seen
```

Then sweep batch size before model size. Reasonable first values are 1024, 2048, 3072, and 4096, stopping when throughput no longer improves or memory headroom becomes uncomfortable.

Only after that, try a wider model. The first candidate is:

```bash
--set model.kwargs.transformer_d_model=320 \
--set model.kwargs.transformer_heads=8 \
--set model.kwargs.transformer_ff_dim=1280
```

Use a different `artifacts.run_id` for every architecture experiment. A checkpoint from a 256-wide model cannot be exactly resumed into a 320-wide model.

## The main future speed improvement

The current baseline intentionally uses one transformer token per facelet: 150 tokens. This is the simplest representation that is guaranteed to match the Kaggle permutation encoding.

For a 5×5×5 cube, a cubie-aware representation can reduce this to roughly 98 tokens (8 corners, 36 edge pieces, 54 centers). Because self-attention has a quadratic sequence-length component, this is the most promising way to make the transformer wider/deeper without paying the full wall-clock penalty. It should be benchmarked against the generic facelet baseline before becoming the default.

## Validation

`tests/test_cube555.py` checks that:

- the reconstructed generator set has 30 moves over 150 coordinates;
- each generator is a true permutation;
- the set is closed under inverses and inverse composition gives identity;
- the recipe uses `K_max=70`, GPU-side RNG, skip-index inverse filtering, BF16, and per-epoch checkpoints;
- the 150-token transformer builds;
- the random-walk sampler emits a valid smoke batch.

The six generator shard blobs were also compared against hashes computed directly from the supplied Kaggle archive before this branch was prepared.

## Operational rules

- Keep training interactive inside molab; do not use SSH/background-server tricks.
- Do not put API tokens or private data into the notebook source. molab notebooks are shareable/public-by-link even when they are not discoverable.
- Prefer repeated bounded chunks over a single near-12-hour process.
- Before changing architecture, archive or change `run_id`; otherwise automatic resume will attempt to load incompatible weights.
- Keep at least one full `.pt` checkpoint outside the active compute runtime for any result you care about.
