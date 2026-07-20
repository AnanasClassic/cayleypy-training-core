# Unified permutation-puzzle training

This is a standalone implementation of the common random-walk sparse-Q training
pipeline. A recipe is a JSON config selecting a problem, sampler semantics,
augmentation, model, objective, and trainer policy. All model definitions and
training assets required by the included recipes are bundled here.

## Installation

From this directory:

```bash
python3 -m pip install -e .
```

This installs the `unified-train` command. PyTorch is the only runtime
dependency; for CUDA training, install the build appropriate for the target
driver before installing this package.

## Reproduced recipes

| Config | Legacy behavior preserved |
|---|---|
| `megaminx_p900_t000_piece_transformer.json` | GPU random walks, inverse filtering, full move-symmetry label coverage, p900 piece transformer |
| `megaminx_p900_t001_phase_piece_transformer.json` | collapsed phase target, ten phase-preserving symmetry rows, historical warm start |
| `ihes_p901_t000_piece_transformer.json` | CPU RNG and rejection sampling, identity labels, IHES piece layout |
| `phase_pair34_qmlp.json` | G5/G7 collapsed coordinate, same-face and quotient-self-loop rejection, publication QMLP |
| `phase_pair56_qmlp.json` | G7/G9 collapsed coordinate, same-face and quotient-self-loop rejection, publication QMLP |

The native Megaminx and IHES model definitions retain the exact legacy
state-dict parameter names. Exported `.pth` files can therefore be loaded by
the existing inference code. The phase QMLP has the publication state-dict
layout; parity tests pin its parameter counts.

## Commands

Inspect a resolved recipe without training:

```bash
python3 -m unified_training \
  unified_training/configs/megaminx_p900_t000_piece_transformer.json \
  --dry-run
```

Run a small CPU end-to-end check:

```bash
python3 -m unified_training \
  unified_training/configs/phase_pair56_qmlp.json \
  --smoke --set artifacts.run_id=\"pair56-smoke\"
```

Run a production recipe by omitting `--smoke`. Any field can be overridden:

```bash
python3 -m unified_training unified_training/configs/phase_pair34_qmlp.json \
  --set training.device=\"cuda:0\" \
  --set training.epochs=4096
```

Run parity tests:

```bash
python3 -m unittest discover -s unified_training/tests -v
```

After installation, the equivalent production entry point is:

```bash
unified-train configs/megaminx_p900_t000_piece_transformer.json
```

## Boundaries

The unified core currently covers the random-walk-middle sparse-Q family used
by the listed Megaminx, IHES, and phase-reduction models. It also supports
inverse, same-face, composite-reduction, and dynamic nontrivial-transition
filters, identity or move-group augmentation, optional equivariance and top-1
margin losses, exact resume checkpoints, and legacy bare-weight exports.

Value-model curricula, value-teacher Q training, BTM distillation, and frontier
imitation use different label providers. They should be added as new sampler /
objective providers while retaining this trainer and artifact layer; they must
not be approximated by changing scalar config fields on the sparse-Q recipe.

## Reproducibility contract

Parity means more than matching hyperparameters. Tests pin the seeded tensor
sequence for each sampler and the Megaminx symmetry-expanded labels. A full
checkpoint stores model, optimizer, training-generator, torch, and CUDA RNG
state. Megaminx/IHES configs additionally export bare `.pth` weights for old
inference loaders.

## License and provenance

Code and bundled training assets are released under Apache License 2.0. See
`LICENSE`, `NOTICE`, and `PROVENANCE.md`. The proof/certificate materials from
the separately licensed phase-reduction publication are intentionally not
included and are not runtime dependencies.
