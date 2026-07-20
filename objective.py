from __future__ import annotations

from dataclasses import dataclass

import torch

from .sampler import SparseQBatch


@dataclass(frozen=True)
class ObjectiveResult:
    loss: torch.Tensor
    metrics: dict[str, torch.Tensor]


def sparse_metrics(predictions: torch.Tensor, batch: SparseQBatch, margin: float = 1.0,
                   margin_weight: float = 0.0) -> ObjectiveResult:
    rows = torch.arange(predictions.size(0), device=predictions.device)
    scores = predictions.float()
    previous = scores[rows, batch.previous_actions]
    following = scores[rows, batch.next_actions]
    targets = torch.stack(((batch.pivots - 1).float(), (batch.pivots + 1).float()), dim=1)
    sparse_loss = (torch.stack((previous, following), dim=1) - targets).pow(2).mean()
    pair_accuracy = previous.lt(following).float().mean()
    valid_wrong = torch.ones_like(scores, dtype=torch.bool)
    valid_wrong[rows, batch.previous_actions] = False
    valid_wrong[rows, batch.next_actions] = False
    best_wrong = scores.masked_fill(~valid_wrong, float("inf")).min(dim=1).values
    top1_accuracy = previous.lt(best_wrong).float().mean()
    margin_loss = torch.relu(float(margin) - (best_wrong - previous)).pow(2).mean() if margin > 0 else scores.new_zeros(())
    loss = sparse_loss + float(margin_weight) * margin_loss
    return ObjectiveResult(loss, {"sparse_mse": sparse_loss, "pair_accuracy": pair_accuracy,
                                  "top1_accuracy": top1_accuracy, "margin_loss": margin_loss})
