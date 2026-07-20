from __future__ import annotations

from dataclasses import dataclass

import torch

from .problem import Problem


@dataclass(frozen=True)
class SparseQBatch:
    states: torch.Tensor
    pivots: torch.Tensor
    previous_actions: torch.Tensor
    next_actions: torch.Tensor

    def cpu(self) -> "SparseQBatch":
        return SparseQBatch(*(value.cpu() for value in (self.states, self.pivots, self.previous_actions, self.next_actions)))

    def to(self, device: torch.device) -> "SparseQBatch":
        return SparseQBatch(*(value.to(device) for value in (self.states, self.pivots, self.previous_actions, self.next_actions)))


def make_generator(device: torch.device, seed: int, rng_device: str) -> torch.Generator:
    actual = torch.device("cpu") if rng_device == "cpu" else device
    generator = torch.Generator(device=actual)
    generator.manual_seed(int(seed))
    return generator


def build_reduction_table(actions: torch.Tensor) -> torch.Tensor:
    moves = actions.detach().cpu()
    identity = tuple(range(moves.size(1)))
    lookup = {tuple(row.tolist()) for row in moves}
    table = torch.zeros((moves.size(0), moves.size(0)), dtype=torch.bool)
    for previous in range(moves.size(0)):
        for following in range(moves.size(0)):
            composed = tuple(moves[previous].index_select(0, moves[following]).tolist())
            table[previous, following] = composed == identity or composed in lookup
    return table


class RandomWalkMiddleSampler:
    def __init__(self, problem: Problem, spec: dict, generator: torch.Generator):
        self.problem = problem
        self.spec = spec
        self.generator = generator
        self.k_min = int(spec["k_min"])
        self.k_max = int(spec["k_max"])
        self.rng_device = str(spec.get("rng_device", "training_device"))
        self.move_filter = str(spec.get("move_filter", "inverse"))
        self.selection = str(spec.get("selection", "skip_index"))
        self.reject_self_loops = bool(spec.get("reject_self_loops", False))
        if self.k_min < 2 or self.k_max < self.k_min:
            raise ValueError("rw-middle requires 2 <= k_min <= k_max")
        self._allowed = self._build_allowed()

    def _build_allowed(self) -> torch.Tensor | None:
        n = self.problem.num_actions
        if self.move_filter == "same_face":
            rows = [torch.nonzero(self.problem.face_ids.cpu() != face, as_tuple=False).flatten() for face in self.problem.face_ids.cpu()]
        elif self.move_filter == "reduction":
            table = build_reduction_table(self.problem.actions)
            rows = [torch.nonzero(~table[row], as_tuple=False).flatten() for row in range(n)]
        else:
            return None
        if len({row.numel() for row in rows}) != 1:
            raise ValueError("move filter must have a fixed continuation width")
        return torch.stack(rows).to(self.problem.target.device)

    def _draw_basic(self, last: torch.Tensor, batch_size: int) -> torch.Tensor:
        device = self.problem.target.device
        n = self.problem.num_actions
        rng_device = torch.device("cpu") if self.rng_device == "cpu" else device
        last_rng = last.cpu() if rng_device.type == "cpu" else last
        if self.move_filter == "none":
            return torch.randint(n, (batch_size,), generator=self.generator, device=rng_device).to(device)
        if self.move_filter == "inverse" and self.selection == "rejection":
            result = torch.randint(n, (batch_size,), generator=self.generator, device=rng_device)
            inverse = self.problem.inverse_actions.to(rng_device)
            valid = last_rng >= 0
            invalid = valid & result.eq(inverse[last_rng.clamp_min(0)])
            while invalid.any():
                result[invalid] = torch.randint(n, (int(invalid.sum()),), generator=self.generator, device=rng_device)
                invalid = valid & result.eq(inverse[last_rng.clamp_min(0)])
            return result.to(device)
        if self.move_filter == "inverse":
            if (last < 0).all():
                return torch.randint(n, (batch_size,), generator=self.generator, device=device)
            compact = torch.randint(n - 1, (batch_size,), generator=self.generator, device=device)
            forbidden = self.problem.inverse_actions[last.clamp_min(0)]
            return compact + compact.ge(forbidden)
        raw = torch.randint(n, (batch_size,), generator=self.generator, device=device)
        cols = torch.randint(self._allowed.size(1), (batch_size,), generator=self.generator, device=device)
        filtered = self._allowed[last.clamp_min(0), cols]
        return torch.where(last >= 0, filtered, raw)

    def _draw_nontrivial(self, states: torch.Tensor, last: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = self.problem.num_actions
        expanded = self.problem.actions.unsqueeze(0).expand(states.size(0), -1, -1)
        successors = torch.gather(states.unsqueeze(1).expand(-1, n, -1), 2, expanded)
        eligible = successors.ne(states.unsqueeze(1)).any(dim=2)
        if self.move_filter == "inverse":
            has_last = last >= 0
            eligible &= (~has_last).unsqueeze(1) | torch.arange(n, device=states.device).unsqueeze(0).ne(
                self.problem.inverse_actions[last.clamp_min(0)].unsqueeze(1)
            )
        elif self.move_filter == "same_face":
            has_last = last >= 0
            last_faces = self.problem.face_ids[last.clamp_min(0)]
            eligible &= (~has_last).unsqueeze(1) | self.problem.face_ids.unsqueeze(0).ne(last_faces.unsqueeze(1))
        if not bool(eligible.any(dim=1).all()):
            raise RuntimeError("a state has no eligible nontrivial continuation")
        scores = torch.rand((states.size(0), n), generator=self.generator, device=states.device).masked_fill(~eligible, -1)
        moves = scores.argmax(dim=1)
        rows = torch.arange(states.size(0), device=states.device)
        return moves, successors[rows, moves]

    def sample(self, batch_size: int, debug: bool = False) -> SparseQBatch:
        device = self.problem.target.device
        rng_device = torch.device("cpu") if self.rng_device == "cpu" else device
        lengths_rng = torch.randint(self.k_min, self.k_max + 1, (batch_size,), generator=self.generator, device=rng_device)
        pivot_random = torch.rand((batch_size,), generator=self.generator, device=rng_device)
        pivots_rng = (pivot_random * (lengths_rng - 1).float()).long() + 1
        lengths, pivots = lengths_rng.to(device), pivots_rng.to(device)
        states = self.problem.target.unsqueeze(0).expand(batch_size, -1).clone()
        pivot_states = torch.empty_like(states)
        last = torch.full((batch_size,), -1, dtype=torch.int64, device=device)
        previous = torch.full_like(last, -1)
        following = torch.full_like(last, -1)
        captured = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for step in range(self.k_max):
            active = lengths > step
            if self.reject_self_loops:
                moves, successors = self._draw_nontrivial(states, last)
            else:
                moves = self._draw_basic(last, batch_size)
                successors = torch.gather(states, 1, self.problem.actions[moves])
            at_pivot = pivots == step
            pivot_states = torch.where(at_pivot.unsqueeze(1), states, pivot_states)
            previous = torch.where(at_pivot, self.problem.inverse_actions[last.clamp_min(0)], previous)
            following = torch.where(at_pivot, moves, following)
            captured |= at_pivot
            states = torch.where(active.unsqueeze(1), successors, states)
            last = torch.where(active, moves, last)
        batch = SparseQBatch(pivot_states, pivots, previous, following)
        if debug:
            if not bool(captured.all()) or bool((previous == following).any()):
                raise RuntimeError("invalid sparse-Q batch")
            if self.reject_self_loops:
                replayed = torch.gather(pivot_states, 1, self.problem.actions[following])
                if bool(replayed.eq(pivot_states).all(dim=1).any()):
                    raise RuntimeError("sampler emitted a quotient self-loop")
        return batch
