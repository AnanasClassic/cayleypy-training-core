# Provenance and scope

The code in this directory was consolidated from training implementations
authored by Vlad Kuznetsov across the local Megaminx, IHES, and phase-reduction
experiments. It is published here as one standalone Apache-2.0 distribution.

The bundled assets have a deliberately narrow training-only scope:

- `assets/megaminx/` contains p900 move permutations, categorical targets, and
  state/action symmetry maps used by the Megaminx transformer recipes;
- `assets/ihes/` contains the p901 move permutations and solved categorical
  target used by the IHES transformer recipe;
- `assets/phases/` contains compact targets, actions, inverse-action maps, and
  face IDs for the G5/G7 and G7/G9 QMLP recipes.

The phase assets were exported from the author's p900-based training manifests.
They do not include subgroup proofs, physical-state conjugacy tables, hard-state
sets, reductions, solution certificates, verifier code, or material from the
separate phase-reduction proof publication. That publication is not a dependency
of this trainer. All files needed for the included recipes are bundled.
