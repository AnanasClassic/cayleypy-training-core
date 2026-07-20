from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .config import resolve_path
from .problem import Problem
from .sampler import SparseQBatch


@dataclass(frozen=True)
class PreparedBatch:
    states: torch.Tensor
    targets: torch.Tensor
    mask: torch.Tensor
    identity_rows: torch.Tensor


def _identity_prepared(batch: SparseQBatch, actions: int) -> PreparedBatch:
    rows = torch.arange(batch.states.size(0), device=batch.states.device)
    targets = torch.zeros((batch.states.size(0), actions), dtype=torch.float32, device=batch.states.device)
    mask = torch.zeros_like(targets, dtype=torch.bool)
    targets[rows, batch.previous_actions] = batch.pivots.float() - 1
    targets[rows, batch.next_actions] = batch.pivots.float() + 1
    mask[rows, batch.previous_actions] = True
    mask[rows, batch.next_actions] = True
    return PreparedBatch(batch.states, targets, mask, rows)


def _load_symmetries(path: Path, names: list[str], device: torch.device) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["move_names"] != names:
        raise ValueError("symmetry file move_names mismatch")
    perms = torch.tensor([row["position_perm"] for row in data["symmetries"]], device=device)
    move_maps = torch.tensor([row["move_map"] for row in data["symmetries"]], device=device)
    class_perms = None
    if data["symmetries"] and "class_perm" in data["symmetries"][0]:
        class_perms = torch.tensor([row["class_perm"] for row in data["symmetries"]], device=device)
    ids = torch.arange(perms.size(1), device=device).expand_as(perms)
    inverse = torch.empty_like(perms)
    inverse.scatter_(1, perms, ids)
    identity = torch.nonzero(move_maps.eq(torch.arange(move_maps.size(1), device=device)).all(dim=1)).flatten()
    if identity.numel() == 0:
        raise ValueError("symmetry file lacks identity")
    return {"perms": perms, "inverse": inverse, "move_maps": move_maps,
            "class_perms": class_perms, "identity": int(identity[0])}


def _transform(states: torch.Tensor, sources: torch.Tensor, sym_ids: torch.Tensor, sym: dict[str, Any]) -> torch.Tensor:
    source = states.index_select(0, sources).long()
    labels = torch.gather(source, 1, sym["inverse"].index_select(0, sym_ids))
    maps = sym["class_perms"] if sym["class_perms"] is not None else sym["perms"]
    return torch.gather(maps.index_select(0, sym_ids), 1, labels).to(states.dtype)


def _coverage(sym: dict[str, Any], actions: int, allowed: torch.Tensor | None) -> dict[str, torch.Tensor | int]:
    identity = sym["identity"]
    order = [identity] + [index for index in range(sym["move_maps"].size(0)) if index != identity]
    rows_by_pair: dict[tuple[int, int], list[tuple[int, list[int], list[int]]]] = {}
    maps = sym["move_maps"].cpu().tolist()
    for previous in range(actions):
        for following in range(actions):
            if previous == following or (allowed is not None and not bool(allowed[previous, following])):
                continue
            seen = [False] * actions
            rows = []
            for sym_id in order:
                columns, sides = [], []
                for column, side in ((maps[sym_id][previous], 0), (maps[sym_id][following], 1)):
                    if not seen[column]:
                        seen[column] = True
                        columns.append(column)
                        sides.append(side)
                if columns:
                    rows.append((sym_id, columns, sides))
                if all(seen):
                    break
            rows_by_pair[(previous, following)] = rows
    width = max(len(rows) for rows in rows_by_pair.values())
    sym_ids = torch.full((actions, actions, width), identity, dtype=torch.int64)
    active = torch.zeros((actions, actions, width), dtype=torch.bool)
    columns = torch.zeros((actions, actions, width, 2), dtype=torch.int64)
    sides = torch.zeros_like(columns)
    labels = torch.zeros_like(columns, dtype=torch.bool)
    for (previous, following), rows in rows_by_pair.items():
        for row_id, (sym_id, cols, side_values) in enumerate(rows):
            sym_ids[previous, following, row_id] = sym_id
            active[previous, following, row_id] = True
            for label_id, (column, side) in enumerate(zip(cols, side_values)):
                columns[previous, following, row_id, label_id] = column
                sides[previous, following, row_id, label_id] = side
                labels[previous, following, row_id, label_id] = True
    device = sym["move_maps"].device
    return {"sym_ids": sym_ids.to(device), "active": active.to(device), "columns": columns.to(device),
            "sides": sides.to(device), "labels": labels.to(device), "width": width}


class Augmentation:
    def __init__(self, spec: dict[str, Any], problem: Problem, sampler_spec: dict[str, Any], config_path: Path):
        self.spec = spec
        self.problem = problem
        self.kind = spec["kind"]
        self.sym = None
        self.tables = None
        if self.kind == "move_symmetry":
            self.sym = _load_symmetries(resolve_path(spec["symmetry_file"], config_path), problem.move_names, problem.target.device)
            allowed = None
            if sampler_spec.get("move_filter") == "same_face":
                allowed = problem.face_ids.view(-1, 1).ne(problem.face_ids.view(1, -1)).cpu()
            self.tables = _coverage(self.sym, problem.num_actions, allowed)

    def prepare(self, batch: SparseQBatch) -> PreparedBatch:
        if self.kind == "identity":
            return _identity_prepared(batch, self.problem.num_actions)
        tables, sym = self.tables, self.sym
        width = int(tables["width"])
        requested = int(self.spec.get("label_rows_per_sample", 0))
        if not requested and float(self.spec.get("label_fraction", 0)) > 0:
            requested = max(1, math.ceil(width * float(self.spec["label_fraction"])))
        used = min(requested, width) if requested else width
        previous, following = batch.previous_actions, batch.next_actions
        sym_ids = tables["sym_ids"][previous, following, :used]
        active = tables["active"][previous, following, :used]
        columns = tables["columns"][previous, following, :used]
        sides = tables["sides"][previous, following, :used]
        labels = tables["labels"][previous, following, :used] & active.unsqueeze(-1)
        sources = torch.arange(batch.states.size(0), device=batch.states.device).view(-1, 1).expand(-1, used).reshape(-1)
        states = _transform(batch.states, sources, sym_ids.reshape(-1), sym)
        total = states.size(0)
        targets = torch.zeros((total, self.problem.num_actions), device=states.device)
        mask = torch.zeros_like(targets, dtype=torch.bool)
        flat_labels = labels.reshape(total, 2)
        label_rows = torch.arange(total, device=states.device).view(-1, 1).expand(-1, 2)[flat_labels]
        label_columns = columns.reshape(total, 2)[flat_labels]
        label_sides = sides.reshape(total, 2)[flat_labels]
        label_sources = sources[label_rows]
        values = torch.where(label_sides == 0, batch.pivots.float()[label_sources] - 1,
                             batch.pivots.float()[label_sources] + 1)
        targets[label_rows, label_columns] = values
        mask[label_rows, label_columns] = True
        identity_rows = torch.arange(batch.states.size(0), device=states.device) * used
        return PreparedBatch(states, targets, mask, identity_rows)

    def equivariance_loss(self, model, batch: SparseQBatch, base_predictions: torch.Tensor,
                          generator: torch.Generator) -> torch.Tensor:
        count = int(self.spec.get("equivariance_symmetries_per_batch", 0))
        if self.kind != "move_symmetry" or count <= 0:
            return base_predictions.new_zeros(())
        candidates = [idx for idx in range(self.sym["move_maps"].size(0)) if idx != self.sym["identity"]]
        selected = torch.randint(len(candidates), (count,), generator=generator, device=batch.states.device)
        sym_ids = torch.tensor(candidates, device=batch.states.device).index_select(0, selected)
        sources = torch.arange(batch.states.size(0), device=batch.states.device).repeat(count)
        expanded = sym_ids.view(-1, 1).expand(-1, batch.states.size(0)).reshape(-1)
        predictions = model(_transform(batch.states, sources, expanded, self.sym)).float().view(count, batch.states.size(0), -1)
        aligned = torch.gather(predictions, 2, self.sym["move_maps"].index_select(0, sym_ids).view(count, 1, -1).expand_as(predictions))
        stacked = torch.cat((base_predictions.float().unsqueeze(0), aligned), dim=0)
        return (stacked - stacked.mean(dim=0, keepdim=True)).pow(2).mean()
