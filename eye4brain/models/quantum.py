"""Exact batched 4-qubit parameterized quantum circuits and quantum cross-attention."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class FourQubitProjector(nn.Module):
    """Differentiable batched 4-qubit state-vector parameterized quantum circuit (PQC).

    Circuit architecture (per layer l = 1..depth, 4 qubits -> 16-dim complex state vector):
      1. Data re-uploading rotations: RY(x_q) followed by RZ(x_{q+4}) on wire q in {0, 1, 2, 3}.
      2. Variational rotations: trainable RY(theta[l, q, 0]) and RZ(theta[l, q, 1]) on wire q.
      3. Entangling ring: CNOT(0->1), CNOT(1->2), CNOT(2->3), CNOT(3->0).
      4. Measurement readout (8D): 4 single-qubit <Z_q> and 4 nearest-neighbor <Z_q Z_{(q+1)%4}>.

    All four single-qubit rotations per wire are analytically fused into a single exact 2x2
    unitary matrix per layer, enabling exact GPU/CPU batched simulation without PennyLane overhead.
    """

    backend_name = "torch_batched_statevector"

    def __init__(self, depth: int = 2) -> None:
        super().__init__()
        self.depth = int(depth)
        self.n_qubits = 4
        self.theta = nn.Parameter(0.05 * torch.randn(self.depth, self.n_qubits, 2))

        initial_state = torch.zeros(16, dtype=torch.complex64)
        initial_state[0] = 1.0
        self.register_buffer("initial_state", initial_state, persistent=False)

        basis = torch.arange(16)
        for q in range(4):
            bit = 1 << (3 - q)
            self.register_buffer(f"sign_{q}", 1.0 - 2.0 * ((basis & bit) != 0).float(), persistent=False)
            self.register_buffer(f"flip_{q}", basis ^ bit, persistent=False)

        permutation = basis
        for control in range(4):
            target = (control + 1) % 4
            cb = 1 << (3 - control)
            tb = 1 << (3 - target)
            cnot_perm = basis ^ (((basis & cb) != 0).long() * tb)
            permutation = permutation.index_select(0, cnot_perm)
        self.register_buffer("ring_permutation", permutation, persistent=False)

        readout = [getattr(self, f"sign_{q}") for q in range(4)]
        readout += [getattr(self, f"sign_{q}") * getattr(self, f"sign_{(q + 1) % 4}") for q in range(4)]
        self.register_buffer("readout", torch.stack(readout, dim=-1), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != 8:
            raise ValueError(f"FourQubitProjector expects last dim 8, got {tuple(x.shape)}.")
        orig_shape = x.shape[:-1]
        angles = x.reshape(-1, 8).float()
        state = self.initial_state.expand(angles.shape[0], -1)

        # Analytically fuse RZ(theta_z) @ RY(theta_y) @ RZ(x_z) @ RY(x_y) per wire
        c = torch.cos(angles[:, :4] / 2.0)[None]
        s = torch.sin(angles[:, :4] / 2.0)[None]
        phase = torch.polar(torch.ones_like(angles[:, 4:]), angles[:, 4:] / 2.0)[None]

        ct = torch.cos(self.theta[:, :, 0] / 2.0)[:, None]
        st = torch.sin(self.theta[:, :, 0] / 2.0)[:, None]
        pt = torch.polar(torch.ones_like(self.theta[:, :, 1]), self.theta[:, :, 1] / 2.0)[:, None]

        u00 = pt.conj() * (ct * phase.conj() * c - st * phase * s)
        u01 = pt.conj() * (-ct * phase.conj() * s - st * phase * c)
        u10 = pt * (st * phase.conj() * c + ct * phase * s)
        u11 = pt * (-st * phase.conj() * s + ct * phase * c)

        for layer in range(self.depth):
            for q in range(4):
                zero = getattr(self, f"sign_{q}") > 0
                diag = torch.where(zero, u00[layer, :, q, None], u11[layer, :, q, None])
                off_diag = torch.where(zero, u01[layer, :, q, None], u10[layer, :, q, None])
                state = diag * state + off_diag * state.index_select(1, getattr(self, f"flip_{q}"))
            state = state.index_select(1, self.ring_permutation)

        expectations = state.abs().square() @ self.readout
        return expectations.reshape(*orig_shape, 8)


class ModalityAngleAdapter(nn.Module):
    """Map normalized 8D tokens into bounded quantum rotation angles in (-pi, pi)."""

    def __init__(self, d_model: int = 8) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d_model))
        self.beta = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: Tensor) -> Tensor:
        return math.pi * torch.tanh(x * self.gamma + self.beta)


class QuantumCrossAttention(nn.Module):
    """Bidirectional EEG<->Eye cross-attention with 4-qubit Quantum Q/K projections."""

    def __init__(self, d_model: int = 8, q_depth: int = 2) -> None:
        super().__init__()
        if d_model != 8:
            raise ValueError("QuantumCrossAttention operates on 8D compressed tokens.")
        self.eeg_angle = ModalityAngleAdapter(d_model)
        self.eye_angle = ModalityAngleAdapter(d_model)
        self.q_proj = FourQubitProjector(q_depth)
        self.k_proj = FourQubitProjector(q_depth)
        self.norm_e = nn.LayerNorm(d_model)
        self.norm_o = nn.LayerNorm(d_model)
        self.alpha_e = nn.Parameter(torch.tensor(0.1))
        self.alpha_o = nn.Parameter(torch.tensor(0.1))
        self.raw_temperature = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        h_e: Tensor,
        h_o: Tensor,
        eye_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, dict[str, Tensor]]:
        e, o = self.norm_e(h_e), self.norm_o(h_o)
        angles = torch.cat((self.eeg_angle(e), self.eye_angle(o)), dim=1)
        n_eeg, n_eye = h_e.shape[1], h_o.shape[1]

        qe, qo = self.q_proj(angles).split((n_eeg, n_eye), dim=1)
        ke, ko = self.k_proj(angles).split((n_eeg, n_eye), dim=1)

        score = 0.5 * ((qe @ ko.transpose(-1, -2)) + (qo @ ke.transpose(-1, -2)).transpose(-1, -2))
        tau = F.softplus(self.raw_temperature) + 1e-4
        score = score / (math.sqrt(8.0) * tau)

        peo = score.softmax(dim=-1)
        poe = score.transpose(-1, -2).softmax(dim=-1)

        if eye_mask is not None:
            valid = eye_mask.bool()
            masked_s = score.masked_fill(~valid[:, None, :], torch.finfo(score.dtype).min)
            peo = masked_s.softmax(dim=-1) * valid[:, None, :]
            peo = peo / peo.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            poe = poe * valid[:, :, None]
            h_o = h_o.masked_fill(~valid[:, :, None], 0.0)

        out_e = h_e + self.alpha_e * (peo @ h_o)
        out_o = h_o + self.alpha_o * (poe @ h_e)
        aux = {
            "Q_E": qe,
            "K_E": ke,
            "Q_O": qo,
            "K_O": ko,
            "S": score,
            "P_eo": peo,
            "P_oe": poe,
            "temperature": tau,
        }
        return out_e, out_o, aux


class QuantumGate(nn.Module):
    """Adaptive scalar gate driven by classical predictive entropy and cross-modal disagreement."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(2, 1)

    def forward(self, entropy: Tensor, disagreement: Tensor) -> Tensor:
        return torch.sigmoid(self.fc(torch.stack((entropy, disagreement), dim=-1)))
