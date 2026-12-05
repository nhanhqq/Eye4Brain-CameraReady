"""Core Eye4Brain multimodal architecture for EEG and eye-movement emotion recognition."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .eeg_encoder import (
    DEFAULT_REGIONS,
    ConnectivityViewEncoder,
    DEViewEncoder,
    FixedRegionPool,
    SpatialGraphEncoder,
    TinySpectrogramEncoder,
    ViewReliabilityFusion,
)
from .eye_encoder import EyeMultiViewEncoder
from .fusion import (
    ChannelResidual,
    CompactCrossAttention,
    SeparateRawFeatureFusion,
    SharedPrivateDecomposition,
    StatisticalFusion,
)
from .quantum import FourQubitProjector, QuantumCrossAttention, QuantumGate
from .temporal import LagAwareCrossAttention, MaskedMeanTemporalPool, TinyTemporalMixer


class Eye4Brain(nn.Module):
    """Eye4Brain: Multi-view EEG-Eye architecture with quantum cross-attention and expert gating.

    Architecture stages:
      (a) Modality Encoding & Temporal Alignment:
          - 62-electrode EEG Spatial Graph Encoder -> 8 regional tokens (+ 3-view reliability fusion on SEED-IV).
          - 5-group semantic Eye Encoder (pupil, gaze, fixation, saccade, blink) with amplitude & raw residuals.
          - Bidirectional Lag-Aware Cross-Modal Attention across offsets (-1, 0, +1).
          - Shared Temporal Mixer with masked attention pooling -> 8xD EEG tokens & 5xD Eye tokens.
      (b) Joint Multimodal Expert:
          - 4-qubit Quantum Q/K Cross-Attention (D -> 8D -> PQC Q/K -> residual lift to D).
          - Bidirectional Classical Multi-Head Cross-Attention (D).
          - Shared-Private Decomposition -> 16D classical latent + token, raw, and EEG channel residuals.
          - Adaptive 4-qubit Quantum Interaction Residual gated by predictive entropy & modality disagreement.
          - Statistical mean/SD logit branch.
      (c) Unimodal Experts & Class-wise Reliability Gating:
          - Independent EEG-only and Eye-only token experts fused with the Joint Expert via a
            class-wise softmax gate conditioned on pooled tokens, eye validity, and expert entropies.
    """

    def __init__(
        self,
        num_classes: int,
        eye_dims: Mapping[str, int],
        eeg_views: Sequence[str] = ("de", "spec", "conn"),
        region_indices: Sequence[Sequence[int]] = DEFAULT_REGIONS,
        representation_dim: int = 24,
        quantum_depth: int = 2,
        dropout: float = 0.5,
        graph_eeg: bool = True,
        eye_group_encoder: bool = True,
        eye_amplitude_residual: bool = True,
        eye_raw_residual: bool = True,
        temporal_alignment: bool = True,
        temporal_pool: str = "mixer",
        no_quantum_cross: bool = False,
        no_classical_cross: bool = False,
        no_quantum_residual: bool = False,
        fusion_decomposition: str = "shared-private",
        fusion_hidden: int = 64,
        separate_feature_fusion: bool = True,
        feature_hidden: int = 64,
        channel_hidden: int = 16,
        channel_scale_init: float = 0.1,
        statistics_hidden: int = 128,
        expert_fusion: bool = True,
        independent_experts: bool = True,
        expert_gate_mode: str = "classwise",
    ) -> None:
        super().__init__()
        if fusion_decomposition not in ("shared-private", "concat"):
            raise ValueError(f"Invalid fusion_decomposition: {fusion_decomposition!r}")
        if expert_gate_mode not in ("classwise", "uniform"):
            raise ValueError(f"Invalid expert_gate_mode: {expert_gate_mode!r}")
        if temporal_pool not in ("mixer", "masked-mean"):
            raise ValueError(f"Invalid temporal_pool: {temporal_pool!r}")
        if representation_dim not in (8, 16, 24, 32):
            raise ValueError("representation_dim must be one of 8, 16, 24, or 32.")

        self.num_classes = int(num_classes)
        self.representation_dim = int(representation_dim)
        d_model = self.representation_dim
        self.eeg_views = tuple(eeg_views)
        if self.eeg_views not in (("de",), ("de", "spec", "conn")):
            raise ValueError("eeg_views must be ('de',) or ('de', 'spec', 'conn').")

        self.no_quantum_cross = bool(no_quantum_cross)
        self.no_classical_cross = bool(no_classical_cross)
        self.no_quantum_residual = bool(no_quantum_residual)
        self.fusion_decomposition = fusion_decomposition
        self.expert_fusion = bool(expert_fusion)
        self.independent_experts = bool(independent_experts)
        self.expert_gate_mode = expert_gate_mode
        if self.independent_experts and not self.expert_fusion:
            raise ValueError("independent_experts=True requires expert_fusion=True.")

        # --- (a) Modality Encoders & Temporal Alignment ---
        if graph_eeg:
            self.graph_eeg_encoder: SpatialGraphEncoder | None = SpatialGraphEncoder(
                region_indices, width=32, output_dim=d_model, dropout=dropout
            )
            self.region_pool: FixedRegionPool | None = None
            self.de_encoder: DEViewEncoder | None = None
        else:
            self.graph_eeg_encoder = None
            self.region_pool = FixedRegionPool(region_indices)
            self.de_encoder = DEViewEncoder(d_model=d_model)

        if self.eeg_views == ("de", "spec", "conn"):
            self.spec_encoder: TinySpectrogramEncoder | None = TinySpectrogramEncoder(d_model=d_model)
            self.conn_encoder: ConnectivityViewEncoder | None = ConnectivityViewEncoder(d_model=d_model)
            self.eeg_view_fusion: ViewReliabilityFusion | None = ViewReliabilityFusion(d_model=d_model)
        else:
            self.spec_encoder = None
            self.conn_encoder = None
            self.eeg_view_fusion = None

        self.eye_encoder = EyeMultiViewEncoder(
            eye_dims,
            d_model=d_model,
            amplitude_residual=eye_amplitude_residual,
            raw_residual=eye_raw_residual,
            group_encoder=eye_group_encoder,
        )

        self.temporal_alignment: LagAwareCrossAttention | None = (
            LagAwareCrossAttention(input_dim=d_model, hidden_dim=max(32, 2 * d_model), heads=4)
            if temporal_alignment
            else None
        )
        self.temporal_mixer: nn.Module = (
            MaskedMeanTemporalPool() if temporal_pool == "masked-mean" else TinyTemporalMixer(d_model=d_model)
        )

        # --- (b) Joint Multimodal Expert ---
        self.q_cross_attention: QuantumCrossAttention | None = (
            None if self.no_quantum_cross else QuantumCrossAttention(d_model=8, q_depth=quantum_depth)
        )
        if d_model > 8 and not self.no_quantum_cross:
            self.quantum_eeg_compress: nn.Linear | None = nn.Linear(d_model, 8, bias=False)
            self.quantum_eye_compress: nn.Linear | None = nn.Linear(d_model, 8, bias=False)
            self.quantum_eeg_expand: nn.Linear | None = nn.Linear(8, d_model, bias=False)
            self.quantum_eye_expand: nn.Linear | None = nn.Linear(8, d_model, bias=False)
            self.wide_quantum_scale: nn.Parameter | None = nn.Parameter(torch.tensor(0.1))
        else:
            self.quantum_eeg_compress = None
            self.quantum_eye_compress = None
            self.quantum_eeg_expand = None
            self.quantum_eye_expand = None
            self.register_parameter("wide_quantum_scale", None)

        self.classical_cross_attention: CompactCrossAttention | None = (
            CompactCrossAttention(d_model, heads=4, dropout=dropout)
            if d_model > 8 and not self.no_classical_cross
            else None
        )

        self.shared_private: SharedPrivateDecomposition | None = (
            SharedPrivateDecomposition(d_model) if fusion_decomposition == "shared-private" else None
        )
        fusion_in_dim = (4 if self.shared_private is not None else 2) * d_model
        self.classical_fusion = nn.Sequential(
            nn.LayerNorm(fusion_in_dim),
            nn.Linear(fusion_in_dim, 16, bias=False),
            nn.GELU(),
        )
        self.classical_head = nn.Linear(16, self.num_classes)

        if self.no_quantum_residual:
            self.interaction_proj: nn.Linear | None = None
            self.fusion_pqc: FourQubitProjector | None = None
            self.quantum_lift: nn.Linear | None = None
            self.quantum_gate: QuantumGate | None = None
            self.register_parameter("alpha_q", None)
        else:
            self.interaction_proj = nn.Linear(2 * d_model, 8, bias=False)
            self.fusion_pqc = FourQubitProjector(quantum_depth)
            self.quantum_lift = nn.Linear(8, 16, bias=False)
            self.quantum_gate = QuantumGate()
            self.alpha_q = nn.Parameter(torch.tensor(0.1))
        self.final_head = nn.Linear(16, self.num_classes)

        # Residual & statistical branches
        token_dim = 13 * d_model
        self.token_fusion: nn.Sequential | None = (
            nn.Sequential(
                nn.LayerNorm(token_dim),
                nn.Linear(token_dim, fusion_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(fusion_hidden, 16),
            )
            if fusion_hidden > 0
            else None
        )
        if self.token_fusion is not None:
            self.token_scale = nn.Parameter(torch.tensor(0.1))

        total_eye_dim = sum(int(v) for v in eye_dims.values())
        self.separate_feature_fusion: SeparateRawFeatureFusion | None = (
            SeparateRawFeatureFusion(310, total_eye_dim, dropout) if separate_feature_fusion else None
        )
        if self.separate_feature_fusion is not None:
            self.separate_feature_scale = nn.Parameter(torch.tensor(0.1))

        self.feature_fusion: nn.Sequential | None = (
            nn.Sequential(
                nn.LayerNorm(310 + total_eye_dim),
                nn.Linear(310 + total_eye_dim, feature_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(feature_hidden, 16),
            )
            if feature_hidden > 0 and not separate_feature_fusion
            else None
        )
        if self.feature_fusion is not None:
            self.feature_scale = nn.Parameter(torch.tensor(0.1))

        self.channel_fusion: ChannelResidual | None = (
            ChannelResidual(region_indices, width=channel_hidden, scale_init=channel_scale_init)
            if channel_hidden > 0
            else None
        )

        self.statistics_fusion: StatisticalFusion | None = (
            StatisticalFusion(eye_dims, self.num_classes, hidden=statistics_hidden, dropout=dropout)
            if statistics_hidden > 0
            else None
        )
        if self.statistics_fusion is not None:
            self.statistics_scale = nn.Parameter(torch.tensor(0.1))

        # --- (c) Unimodal Experts & Class-wise Reliability Gate ---
        if self.expert_fusion:
            eeg_expert_dim = 8 * d_model if self.independent_experts else d_model
            eye_expert_dim = 5 * d_model if self.independent_experts else d_model
            self.eeg_expert = nn.Sequential(
                nn.LayerNorm(eeg_expert_dim),
                nn.Linear(eeg_expert_dim, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, self.num_classes),
            )
            self.eye_expert = nn.Sequential(
                nn.LayerNorm(eye_expert_dim),
                nn.Linear(eye_expert_dim, 32),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(32, self.num_classes),
            )
            if self.expert_gate_mode == "classwise":
                self.expert_gate: nn.Sequential | None = nn.Sequential(
                    nn.Linear(2 * d_model + 4, 32),
                    nn.GELU(),
                    nn.Linear(32, self.num_classes * 3),
                )
                nn.init.zeros_(self.expert_gate[-1].weight)
                nn.init.zeros_(self.expert_gate[-1].bias)
                with torch.no_grad():
                    self.expert_gate[-1].bias.view(self.num_classes, 3)[:, 2].fill_(1.0)
            else:
                self.expert_gate = None

    def forward(
        self, batch: Mapping[str, Any], return_features: bool = False
    ) -> Tensor | tuple[Tensor, dict[str, Any]]:
        window_mask = batch.get("window_mask")

        # 1. EEG Spatial / Multi-View Encoding
        if self.graph_eeg_encoder is not None:
            h_de = self.graph_eeg_encoder(batch["eeg_de"], window_mask)
        else:
            assert self.region_pool is not None and self.de_encoder is not None
            h_de = self.de_encoder(self.region_pool(batch["eeg_de"]))

        if self.eeg_views == ("de",):
            he_t = h_de
            view_alpha = torch.ones((*h_de.shape[:-1], 1), device=h_de.device)
        else:
            assert (
                self.spec_encoder is not None
                and self.conn_encoder is not None
                and self.eeg_view_fusion is not None
            )
            h_spec = self.spec_encoder(batch["eeg_spec"])
            h_conn = self.conn_encoder(batch["eeg_conn"])
            he_t, view_alpha = self.eeg_view_fusion(torch.stack((h_de, h_spec, h_conn), dim=3))

        # 2. Eye Group Encoding
        eye_mask = batch.get("eye_mask")
        ho_t = self.eye_encoder(batch["eye"], eye_mask)

        # 3. Bidirectional Lag-Aware Temporal Alignment
        if self.temporal_alignment is not None:
            he_t, ho_t = self.temporal_alignment(he_t, ho_t, eye_mask, window_mask)

        # 4. Shared Temporal Mixing & Masked Attention Pooling -> [B, 8, D] & [B, 5, D]
        eeg_time_mask = (
            window_mask[:, None, :].expand(-1, he_t.shape[2], -1) if window_mask is not None else None
        )
        he, time_e = self.temporal_mixer(he_t.permute(0, 2, 1, 3), eeg_time_mask)

        eye_time_mask = eye_mask.permute(0, 2, 1).bool() if eye_mask is not None else None
        if window_mask is not None:
            win_eye = window_mask[:, None, :].bool()
            eye_time_mask = (
                win_eye.expand(-1, ho_t.shape[2], -1) if eye_time_mask is None else eye_time_mask & win_eye
            )
        ho, time_o = self.temporal_mixer(ho_t.permute(0, 2, 1, 3), eye_time_mask)

        eye_valid = eye_time_mask.any(dim=-1) if eye_time_mask is not None else None
        eeg_valid = (
            window_mask.any(dim=-1, keepdim=True).expand(-1, he.shape[1]) if window_mask is not None else None
        )

        # 5. Quantum Cross-Attention + Classical Cross-Attention
        qa: dict[str, Tensor] = {}
        if self.no_quantum_cross:
            ec, oc = he, ho
            if self.classical_cross_attention is not None:
                ec, oc = self.classical_cross_attention(he, ho, eye_valid, eeg_valid)
        elif self.representation_dim > 8:
            assert (
                self.q_cross_attention is not None
                and self.quantum_eeg_compress is not None
                and self.quantum_eye_compress is not None
                and self.quantum_eeg_expand is not None
                and self.quantum_eye_expand is not None
                and self.wide_quantum_scale is not None
            )
            qe = self.quantum_eeg_compress(he)
            qo = self.quantum_eye_compress(ho)
            ec_q, oc_q, qa = self.q_cross_attention(qe, qo, eye_valid)
            eeg_q = he + self.wide_quantum_scale * self.quantum_eeg_expand(ec_q - qe)
            eye_q = ho + self.wide_quantum_scale * self.quantum_eye_expand(oc_q - qo)
            if self.classical_cross_attention is not None:
                ec, oc = self.classical_cross_attention(eeg_q, eye_q, eye_valid, eeg_valid)
            else:
                ec, oc = eeg_q, eye_q
        else:
            assert self.q_cross_attention is not None
            ec, oc, qa = self.q_cross_attention(he, ho, eye_valid)

        # 6. Shared-Private Classical Fusion + Residual Pathways
        eeg_mean = ec.mean(dim=1)
        eye_mean = (
            oc.mean(dim=1)
            if eye_valid is None
            else oc.sum(dim=1) / eye_valid.sum(dim=-1, keepdim=True).clamp_min(1)
        )

        if self.shared_private is not None:
            ce, pe, co, po = self.shared_private(eeg_mean, eye_mean)
            zc = self.classical_fusion(torch.cat((ce, co, pe, po), dim=-1))
        else:
            ce, co = eeg_mean, eye_mean
            pe = po = None
            zc = self.classical_fusion(torch.cat((ce, co), dim=-1))

        if self.token_fusion is not None:
            zc = zc + self.token_scale * self.token_fusion(torch.cat((ec.flatten(1), oc.flatten(1)), dim=-1))

        if self.separate_feature_fusion is not None or self.feature_fusion is not None:
            if window_mask is None:
                raw_eeg = batch["eeg_de"].mean(dim=1)
            else:
                raw_eeg = (batch["eeg_de"] * window_mask[:, :, None, None]).sum(dim=1) / window_mask.sum(
                    dim=-1
                ).clamp_min(1)[:, None, None]
            raw_eeg = raw_eeg.flatten(1)

            raw_eye_parts = []
            for idx, name in enumerate(self.eye_encoder.names):
                val = batch["eye"][name]
                if eye_time_mask is not None:
                    valid = eye_time_mask[:, idx, :, None]
                    val = val.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
                else:
                    val = val.mean(dim=1)
                raw_eye_parts.append(val)
            raw_eye = torch.cat(raw_eye_parts, dim=-1)

            if self.separate_feature_fusion is not None:
                valid_ratio = (
                    eye_time_mask.float().mean(dim=(1, 2))
                    if eye_time_mask is not None
                    else torch.ones((len(raw_eeg),), device=raw_eeg.device, dtype=raw_eeg.dtype)
                )
                zc = zc + self.separate_feature_scale * self.separate_feature_fusion(
                    raw_eeg, raw_eye, valid_ratio
                )
            elif self.feature_fusion is not None:
                zc = zc + self.feature_scale * self.feature_fusion(
                    torch.cat((raw_eeg, raw_eye), dim=-1).clamp(-8.0, 8.0)
                )

        if self.channel_fusion is not None:
            zc = zc + self.channel_fusion(batch["eeg_de"], window_mask)

        # 7. Classical Head & Gated 4-Qubit Quantum Interaction Residual
        classical_logits = self.classical_head(zc)
        qi = dq = gate = entropy = disagreement = None
        if self.no_quantum_residual:
            zh = zc
        else:
            assert (
                self.interaction_proj is not None
                and self.fusion_pqc is not None
                and self.quantum_lift is not None
                and self.quantum_gate is not None
                and self.alpha_q is not None
            )
            interaction_input = torch.cat((ce * co, (ce - co).abs()), dim=-1)
            qi = self.fusion_pqc(math.pi * torch.tanh(self.interaction_proj(interaction_input)))
            dq = self.quantum_lift(qi)
            probs = classical_logits.softmax(dim=-1)
            entropy = -(probs * (probs + 1e-8).log()).sum(dim=-1) / math.log(self.num_classes)
            disagreement = (1.0 - F.cosine_similarity(ce, co, dim=-1)) / 2.0
            gate = self.quantum_gate(entropy, disagreement)
            zh = zc + self.alpha_q * gate * dq

        logits = self.final_head(zh)
        if self.statistics_fusion is not None:
            logits = logits + self.statistics_scale * self.statistics_fusion(batch)

        # 8. Unimodal Experts & Class-wise Softmax Reliability Gate
        expert_logits = None
        expert_gates = None
        if self.expert_fusion:
            eeg_summary = he.mean(dim=1)
            if self.independent_experts:
                eeg_expert_in = he.flatten(1)
                eye_expert_in = ho.flatten(1)
                eye_summary = (
                    (ho * eye_valid[:, :, None]).sum(dim=1) / eye_valid.sum(dim=-1, keepdim=True).clamp_min(1)
                    if eye_valid is not None
                    else ho.mean(dim=1)
                )
            else:
                eeg_expert_in = eeg_summary
                eye_expert_in = eye_mean
                eye_summary = eye_mean

            eeg_logits = self.eeg_expert(eeg_expert_in)
            eye_logits = self.eye_expert(eye_expert_in)
            valid_ratio = (
                eye_time_mask.float().mean(dim=(1, 2))
                if eye_time_mask is not None
                else torch.ones((len(eeg_summary),), device=eeg_summary.device, dtype=eeg_summary.dtype)
            )

            if self.expert_gate_mode == "uniform":
                valid_experts = torch.stack(
                    (
                        torch.ones_like(valid_ratio),
                        valid_ratio.gt(0).to(valid_ratio.dtype),
                        torch.ones_like(valid_ratio),
                    ),
                    dim=-1,
                )
                gates = (valid_experts / valid_experts.sum(dim=-1, keepdim=True))[:, None, :].expand(
                    -1, self.num_classes, -1
                )
            else:
                assert self.expert_gate is not None
                entropies = []
                for exp_logits in (eeg_logits, eye_logits, logits):
                    p = exp_logits.softmax(dim=-1)
                    entropies.append(-(p * (p + 1e-8).log()).sum(dim=-1, keepdim=True) / math.log(self.num_classes))
                gate_in = torch.cat((eeg_summary, eye_summary, valid_ratio[:, None], *entropies), dim=-1)
                gate_logits = self.expert_gate(gate_in).reshape(-1, self.num_classes, 3)

                eye_unavailable = valid_ratio.le(0).view(-1, 1, 1)
                eye_slot = (torch.arange(3, device=gate_logits.device) == 1).view(1, 1, -1)
                gate_logits = gate_logits.masked_fill(
                    eye_unavailable & eye_slot, torch.finfo(gate_logits.dtype).min
                )
                gates = gate_logits.softmax(dim=-1)

            expert_logits = torch.stack((eeg_logits, eye_logits, logits), dim=-1)
            expert_gates = gates
            logits = (gates * expert_logits).sum(dim=-1)

        if not return_features:
            return logits

        features: dict[str, Any] = {
            **qa,
            "H_E": he,
            "H_O": ho,
            "E_cross": ec,
            "O_cross": oc,
            "eeg_view_alpha": view_alpha,
            "eeg_time_alpha": time_e,
            "eye_time_alpha": time_o,
            "c_e": ce,
            "p_e": pe,
            "c_o": co,
            "p_o": po,
            "z_c": zc,
            "z_h": zh,
            "classical_logits": classical_logits,
            "q_interaction": qi,
            "delta_q": dq,
            "entropy": entropy,
            "disagreement": disagreement,
            "quantum_gate": gate,
        }
        if expert_logits is not None:
            features["expert_logits"] = {"eeg": expert_logits[:, :, 0], "eye": expert_logits[:, :, 1]}
            features["expert_gates"] = expert_gates
        return logits, features
