"""Sequence-level Active Memory Feedback Loop (AMFL), paper Section 2."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .ltc import LTCCell


@dataclass(frozen=True)
class AMFLConfig:
    """Settings for the full-sequence refinement loop."""

    hidden_size: int = 32
    refinement_steps: int = 4
    memory_slots: int = 16
    beta_im: float = 8.0
    beta_stm: float = 0.25
    novelty_threshold: float = 0.0
    im_update_rate: float = 0.01
    normalize_im_slots: bool = False
    feedback_rate: float = 0.2
    gate_sharpness: float = 3.0
    gate_threshold: float = 0.0
    correction_scale: float = 1.0
    correction_clip: float = 1.0
    ltc_solver: str = "semi"
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if min(self.hidden_size, self.refinement_steps, self.memory_slots) < 1:
            raise ValueError("Hidden size, refinement depth, and slot count must be positive.")
        positive = (self.beta_im, self.beta_stm, self.gate_sharpness, self.correction_clip, self.eps)
        if any(not isfinite(value) or value <= 0 for value in positive):
            raise ValueError("Temperatures, gate sharpness, clip bound, and eps must be finite and positive.")
        if not 0.0 < self.feedback_rate <= 1.0:
            raise ValueError("Feedback rate must be in (0, 1].")
        nonnegative = (self.novelty_threshold, self.im_update_rate, self.gate_threshold, self.correction_scale)
        if any(not isfinite(value) or value < 0 for value in nonnegative):
            raise ValueError("Novelty thresholds, update rate, and correction scale must be finite and nonnegative.")


class _AMFL(nn.Module):
    def __init__(self, input_size: int, output_size: int, config: AMFLConfig | None) -> None:
        super().__init__()
        if input_size < 1 or output_size < 1:
            raise ValueError("Input and output sizes must be positive.")
        self.config = config or AMFLConfig()
        self.input_size = input_size
        hidden_size = self.config.hidden_size
        self.ltc = LTCCell(input_size + hidden_size, hidden_size, solver=self.config.ltc_solver)
        self.stm = nn.Parameter(torch.empty(self.config.memory_slots, hidden_size))
        nn.init.normal_(self.stm, std=hidden_size ** -0.5)
        self.correction_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(3 * hidden_size, output_size)

    def _unit(self, x: Tensor) -> Tensor:
        eps = max(self.config.eps, torch.finfo(x.dtype).tiny)
        return x / (x.norm(dim=-1, keepdim=True) + eps)

    def _retrieve(self, query: Tensor, slots: Tensor, beta: float) -> tuple[Tensor, Tensor]:
        # Eqs. (6) and (15) normalize addresses while retrieving from the slots themselves.
        similarities = (self._unit(query).unsqueeze(1) * self._unit(slots)).sum(dim=-1)
        weights = (beta * similarities).softmax(dim=-1)
        return (weights.unsqueeze(-1) * slots).sum(dim=1), weights

    @torch.no_grad()
    def _update_im(self, slots: Tensor, z: Tensor, weights: Tensor, novel: Tensor) -> Tensor:
        if self.config.im_update_rate == 0:
            return slots
        query = z.unsqueeze(1)
        projection = (query * slots).sum(dim=-1, keepdim=True)
        update = self.config.im_update_rate * weights.unsqueeze(-1) * (query - projection * slots)
        updated = slots + update
        if self.config.normalize_im_slots:
            updated = self._unit(updated)
        return torch.where(novel[:, None, None], updated, slots)

    def _novelty(self, z: Tensor, previous_z: Tensor) -> Tensor:
        raise NotImplementedError

    def _refine(self, x_tbf: Tensor) -> Tensor:
        if x_tbf.ndim != 3 or not x_tbf.shape[0] or not x_tbf.shape[1] or x_tbf.shape[-1] != self.input_size:
            raise ValueError(f"Expected a nonempty time-major input with shape (T, B, {self.input_size}).")

        cfg = self.config
        batch_size = x_tbf.shape[1]
        feedback = x_tbf.new_zeros(batch_size, cfg.hidden_size)
        previous_z = torch.zeros_like(feedback)
        iconic_memory = self.stm.detach().unsqueeze(0).expand(batch_size, -1, -1).clone()

        for _ in range(cfg.refinement_steps):
            # Eqs. (3) and (4) use the same feedback vector throughout a pass.
            z = torch.zeros_like(feedback)
            for x_bf in x_tbf.unbind(dim=0):
                z = self.ltc(torch.cat((x_bf, feedback), dim=-1), z)

            read, weights = self._retrieve(z, iconic_memory, cfg.beta_im)
            novelty = self._novelty(z, previous_z)
            novel = novelty >= cfg.novelty_threshold
            iconic_memory = self._update_im(iconic_memory, z, weights, novel)

            # Eqs. (11)–(14) produce the shared feedback vector for the next pass.
            correction = cfg.correction_scale * self.correction_norm(read - z)
            correction_norm = correction.norm(dim=-1, keepdim=True)
            correction = correction * (cfg.correction_clip / correction_norm.clamp_min(cfg.correction_clip))
            correction = torch.where(novel.unsqueeze(-1), correction, 0.0)
            gate = cfg.feedback_rate * torch.sigmoid(cfg.gate_sharpness * (novelty - cfg.gate_threshold))
            gate = gate.unsqueeze(-1)
            feedback = (1.0 - gate) * feedback + gate * correction
            previous_z = z

        return previous_z

    def _readout(self, z: Tensor) -> Tensor:
        stm = self.stm.unsqueeze(0).expand(z.shape[0], -1, -1)
        read, _ = self._retrieve(z, stm, self.config.beta_stm)
        return self.head(torch.cat((z, read, read - z), dim=-1))

    @torch.no_grad()
    def clamp_(self) -> None:
        """Enforce the LTC cell's parameter bounds after an optimizer step."""
        self.ltc.clamp_parameters_()


class AMFLClassifier(_AMFL):
    """Sequence classifier with the predictive-entropy novelty score in Eq. (8)."""

    def __init__(self, input_size: int, num_classes: int, config: AMFLConfig | None = None) -> None:
        if num_classes < 2:
            raise ValueError("Classification requires at least two classes.")
        super().__init__(input_size, num_classes, config)
        self.novelty_probe = nn.Linear(self.config.hidden_size, num_classes)

    def _novelty(self, z: Tensor, previous_z: Tensor) -> Tensor:
        log_probs = F.log_softmax(self.novelty_probe(z), dim=-1)
        return -(log_probs.exp() * log_probs).sum(dim=-1)

    def forward(self, x_tbf: Tensor, *, return_auxiliary: bool = False) -> Tensor | tuple[Tensor, Tensor]:
        """Return `(B, classes)` logits and optionally the final novelty probe logits."""
        z = self._refine(x_tbf)
        logits = self._readout(z)
        if return_auxiliary:
            return logits, self.novelty_probe(z)
        return logits


class AMFLForecaster(_AMFL):
    """Sequence forecaster with normalized representation-change novelty."""

    def __init__(
        self, input_size: int, horizon: int, target_size: int, config: AMFLConfig | None = None
    ) -> None:
        if horizon < 1 or target_size < 1:
            raise ValueError("Horizon and target size must be positive.")
        super().__init__(input_size, horizon * target_size, config)
        self.horizon = horizon
        self.target_size = target_size

    def _novelty(self, z: Tensor, previous_z: Tensor) -> Tensor:
        scale = z.norm(dim=-1) + previous_z.norm(dim=-1)
        eps = max(self.config.eps, torch.finfo(scale.dtype).tiny)
        return (z - previous_z).norm(dim=-1) / (scale + eps)

    def forward(self, x_tbf: Tensor) -> Tensor:
        """Return forecasts with shape `(B, horizon, targets)`."""
        z = self._refine(x_tbf)
        return self._readout(z).reshape(z.shape[0], self.horizon, self.target_size)
