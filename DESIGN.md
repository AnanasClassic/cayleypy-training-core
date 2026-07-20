# Design

The stable boundary is a Q model accepting categorical permutation states
`[batch, state_size]` and returning `[batch, actions]`.

```text
Problem
  target + actions + inverse actions + face ids + state classes
       |
RandomWalkMiddleSampler
  RNG placement + transition filter + self-loop policy
       |
SparseQBatch
  state + pivot + predecessor action + successor action
       |
Augmentation
  identity or state/action symmetry coverage
       |
Q model -> sparse objective -> optimizer -> validation -> artifacts
```

Puzzle identity is deliberately absent from the trainer. Domain semantics live
in `Problem`, transition behavior in the sampler config, representation and
architecture in the model provider, and label transformations in augmentation.

Historical RNG behavior is part of a recipe. IHES draws on CPU with rejection;
Megaminx draws on the training device and skips an inverse index; phase models
score every successor and choose uniformly among nontrivial eligible edges.
Collapsing those into one superficially equivalent random call would change the
seeded training stream and violate parity.

Problem construction and proof/certification remain outside this package. The
phase manifests are consumed only after their original builders certify the
quotient and subgroup stabilizer.
