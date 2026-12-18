"""Deep Bidirectional Log-NCDE / SLiCE Continuous-Time Path Encoder.

Encodes exact depth-3 Lyndon log-signatures of the continuous Analog Object path
``X_tau = (tau, f*(tau), sigma_post(tau))`` over ``K`` contiguous sub-intervals
using stacked Bidirectional Structured Linear Controlled Differential Equation
(BiSLiCE) layers solved in ``O(log K)`` parallel steps via associative prefix scan.

Strictly continuous-time and geometry-native:
- Zero pixel grids or rasterization.
- Zero Conv1d layers.
- Zero Transformer self-attention across path chunks.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Depth-3 Lyndon log-signature structure for 3D path (tau, f*, sigma_post):
# 3 depth-1 increments + 3 depth-2 Levy areas + 8 depth-3 Hall brackets = 14.
LOGSIG_DIM: int = 14
BOUNDARY_DIM: int = 4


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (bf16-safe, float32 accumulation)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f32 * inv_rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    """Fused SwiGLU feed-forward network (Shazeer 2020)."""

    def __init__(
        self,
        d_model: int,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dim is None:
            raw = int(2 * (4 * d_model) / 3)
            hidden_dim = ((raw + 31) // 32) * 32
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class SignedLogNorm(nn.Module):
    """Learnable per-channel signed-log compression + RMSNorm for Lie coordinates.

    Computes ``sign(x) * log1p(|x| / scale)`` in float32 with a learnable
    per-channel log-scale so depth-1 increments, depth-2 Levy areas, and
    depth-3 Hall brackets are cleanly conditioned despite orders-of-magnitude
    scale differences.
    """

    def __init__(
        self,
        dim: int,
        init_scales: tuple[float, ...] | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if init_scales is not None:
            if len(init_scales) != dim:
                raise ValueError(f"Expected {dim} init_scales, got {len(init_scales)}.")
            init_t = torch.tensor(init_scales, dtype=torch.float32).clamp_min(1e-5).log()
        elif dim == LOGSIG_DIM:
            # Depth-aware default scale: depth-1 (3), depth-2 (3), depth-3 (8).
            scales = (0.05,) * 3 + (0.005,) * 3 + (0.0005,) * 8
            init_t = torch.tensor(scales, dtype=torch.float32).log()
        else:
            init_t = torch.zeros(dim, dtype=torch.float32)

        self.log_scale = nn.Parameter(init_t)
        self.norm = RMSNorm(dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        scale = torch.exp(self.log_scale.float().clamp(-10.0, 4.0))
        compressed = torch.sign(x_f32) * torch.log1p(x_f32.abs() / scale)
        return self.norm(compressed.to(x.dtype))


def _build_skew_basis(block_dim: int) -> torch.Tensor:
    """Build constant basis ``(n_skew, block_dim * block_dim)`` spanning ``so(b)``."""
    n_skew = block_dim * (block_dim - 1) // 2
    basis = torch.zeros(n_skew, block_dim, block_dim, dtype=torch.float32)
    idx = 0
    for r in range(block_dim):
        for c in range(r + 1, block_dim):
            basis[idx, r, c] = 1.0
            basis[idx, c, r] = -1.0
            idx += 1
    return basis.reshape(n_skew, block_dim * block_dim)


def _parallel_linear_scan(
    transitions: torch.Tensor,
    forcing: torch.Tensor,
) -> torch.Tensor:
    """Exact parallel prefix associative scan for ``h_k = T_k @ h_{k-1} + v_k``.

    Uses Hillis-Steele doubling over the chunk axis ``dim=1`` with associative
    composition ``(T_2, v_2) o (T_1, v_1) = (T_2 @ T_1, T_2 @ v_1 + v_2)``.
    Executes in ``ceil(log2(K))`` batched matmuls (5 steps for ``K = 32``) using
    pure out-of-place tensor operations (autograd- and ``torch.compile``-safe).

    Parameters
    ----------
    transitions:
        Transition matrices ``T`` of shape ``[N, K, n_blocks, b, b]``.
    forcing:
        Forcing vectors ``v`` of shape ``[N, K, n_blocks, b]``.

    Returns
    -------
    torch.Tensor
        Recurrence states ``h`` of shape ``[N, K, n_blocks, b]`` with ``h_{-1} = 0``.
    """
    k_len = transitions.shape[1]
    if k_len == 1:
        return forcing

    a = transitions
    b = forcing
    offset = 1
    while offset < k_len:
        a_hi = a[:, offset:]
        b_lo = b[:, :-offset]
        b_hi = b[:, offset:]
        b_upd = torch.matmul(a_hi, b_lo.unsqueeze(-1)).squeeze(-1) + b_hi
        b = torch.cat((b[:, :offset], b_upd), dim=1)

        next_offset = offset * 2
        if next_offset < k_len:
            a_lo = a[:, :-offset]
            a_upd = torch.matmul(a_hi, a_lo)
            a = torch.cat((a[:, :offset], a_upd), dim=1)
        offset = next_offset

    return b


def _matrix_exp_taylor4_sq(m_mat: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
    """Scaling-and-squaring 4th-order Taylor approximation of ``exp(M)``.

    Evaluates ``E = sum_{j=0}^4 (0.5 * M)^j / j!`` followed by one squaring
    ``T = E @ E``. For dissipative ``M = A_skew - diag(d)`` with ``||M||_2 <= 1.4``,
    error is ``< 1e-3``, strictly contractive (``||T||_2 <= 1``), inversion-free,
    and pure batched matmuls.
    """
    x = 0.5 * m_mat
    x2 = torch.matmul(x, x)
    x3 = torch.matmul(x2, x)
    x4 = torch.matmul(x2, x2)
    e_half = eye + x + 0.5 * x2 + (1.0 / 6.0) * x3 + (1.0 / 24.0) * x4
    return torch.matmul(e_half, e_half)


class BiSLiCELayer(nn.Module):
    """Bidirectional Structured Linear Controlled Differential Equation layer.

    Splits ``d_model = n_blocks * block_dim`` into independent ``block_dim x block_dim``
    dissipative linear ODE blocks driven by continuous-time path controls ``u_k``
    and layer state ``h_k``. Runs both a forward causal scan (``0 -> K-1``) and
    a backward costate scan (``K-1 -> 0``) in a single fused parallel associative
    prefix scan, followed by RMSNorm + residual + SwiGLU FFN.
    """

    def __init__(
        self,
        d_model: int,
        d_ctrl: int,
        block_dim: int = 8,
        ffn_hidden: int | None = None,
        dropout: float = 0.0,
        max_rot: float = 0.55,
        max_decay: float = 0.60,
    ) -> None:
        super().__init__()
        if d_model % block_dim != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by block_dim ({block_dim}).")

        self.d_model = d_model
        self.d_ctrl = d_ctrl
        self.block_dim = block_dim
        self.n_blocks = d_model // block_dim
        self.n_skew = block_dim * (block_dim - 1) // 2
        self.max_rot = max_rot
        self.max_decay = max_decay

        self.norm1 = RMSNorm(d_model)
        self.h_to_ctrl = nn.Linear(d_model, d_ctrl, bias=False)
        self.ctrl_norm = RMSNorm(d_ctrl)

        # Per direction (fwd & bwd) and per block: n_skew skew coords + block_dim decay coords.
        per_block_gen = self.n_skew + block_dim
        self.gen_proj = nn.Linear(d_ctrl, 2 * self.n_blocks * per_block_gen, bias=True)

        # Multi-scale decay bias spanning near-conservative memory to fast local damping.
        decay_grid = torch.linspace(-3.5, 0.8, self.n_blocks, dtype=torch.float32)
        decay_init = decay_grid[:, None].expand(self.n_blocks, block_dim).contiguous()
        self.decay_bias = nn.Parameter(
            torch.stack((decay_init, decay_init.clone()), dim=0)
        )  # [2, n_blocks, b]

        # Controlled forcing: multiplicative gate + additive drive from path control.
        self.v_base_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_ctrl_proj = nn.Linear(d_ctrl, 4 * d_model, bias=True)

        self.scan_norm = RMSNorm(2 * d_model)
        self.out_proj = nn.Linear(2 * d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, hidden_dim=ffn_hidden, dropout=dropout)

        # Constant skew-symmetric Lie algebra basis and identity matrix.
        self.register_buffer("skew_basis", _build_skew_basis(block_dim), persistent=False)
        self.register_buffer("eye_b", torch.eye(block_dim, dtype=torch.float32), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        # Start close to small rotations and gentle forcing for smooth deep gradient flow.
        nn.init.normal_(self.gen_proj.weight, std=0.02)
        nn.init.zeros_(self.gen_proj.bias)
        nn.init.normal_(self.v_ctrl_proj.weight, std=0.02)
        nn.init.zeros_(self.v_ctrl_proj.bias)

    def _build_transitions(self, gen_raw: torch.Tensor) -> torch.Tensor:
        """Build stable dissipative transitions ``[2*B, K, n_blocks, b, b]`` in float32."""
        # gen_raw: [2*B, K, n_blocks, n_skew + b]
        gen_f32 = gen_raw.float()
        skew_raw = gen_f32[..., : self.n_skew]
        decay_raw = gen_f32[..., self.n_skew :]

        # Smooth radial bounding: ||A_skew||_2 <= ||A_skew||_F <= sqrt(2) * max_rot.
        skew_norm = torch.linalg.vector_norm(skew_raw, dim=-1, keepdim=True).clamp_min(1e-6)
        skew_scale = (self.max_rot * torch.tanh(skew_norm / self.max_rot)) / skew_norm
        skew_bounded = skew_raw * skew_scale

        a_skew = torch.matmul(skew_bounded, self.skew_basis.float()).unflatten(
            -1, (self.block_dim, self.block_dim)
        )

        # Positive diagonal decay in (0, max_decay) with multi-scale bias.
        # Split bias across the stacked [fwd, bwd] batch halves.
        bsz = gen_f32.shape[0] // 2
        b_fwd = self.decay_bias[0].float().unsqueeze(0).unsqueeze(0).expand(bsz, -1, -1, -1)
        b_bwd = self.decay_bias[1].float().unsqueeze(0).unsqueeze(0).expand(bsz, -1, -1, -1)
        decay_bias = torch.cat((b_fwd, b_bwd), dim=0)
        decay = self.max_decay * torch.sigmoid(decay_raw + decay_bias)

        m_mat = a_skew - torch.diag_embed(decay)
        return _matrix_exp_taylor4_sq(m_mat, self.eye_b.float())

    def forward(
        self,
        h: torch.Tensor,
        u: torch.Tensor,
        h_init_fwd: torch.Tensor | None = None,
        h_init_bwd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply one bidirectional SLiCE continuous-time layer.

        Parameters
        ----------
        h:
            Path hidden states ``[B, K, d_model]``.
        u:
            Path log-signature control stream ``[B, K, d_ctrl]``.
        h_init_fwd, h_init_bwd:
            Optional boundary initial states ``[B, d_model]`` at ``tau=0`` and ``tau=1``.

        Returns
        -------
        tuple[Tensor, Tensor, Tensor]
            ``(h_out [B, K, d_model], h_fwd_last [B, d_model], h_bwd_first [B, d_model])``.
        """
        bsz, k_len, _ = h.shape
        orig_dtype = h.dtype

        h_norm = self.norm1(h)
        ctrl = self.ctrl_norm(u + self.h_to_ctrl(h_norm))

        # Generate forward and backward ODE generators simultaneously.
        gen = self.gen_proj(ctrl).view(bsz, k_len, 2, self.n_blocks, self.n_skew + self.block_dim)
        gen_fwd = gen[:, :, 0]
        gen_bwd = gen[:, :, 1].flip(1)
        gen_both = torch.cat((gen_fwd, gen_bwd), dim=0)  # [2*B, K, n_blocks, n_skew + b]

        # Generate controlled forcing vectors for both directions.
        v_base = self.v_base_proj(h_norm)
        g_fwd, g_bwd, b_fwd, b_bwd = self.v_ctrl_proj(ctrl).chunk(4, dim=-1)
        v_fwd = (v_base * F.silu(g_fwd) + b_fwd).view(bsz, k_len, self.n_blocks, self.block_dim)
        v_bwd = (
            (v_base * F.silu(g_bwd) + b_bwd)
            .view(bsz, k_len, self.n_blocks, self.block_dim)
            .flip(1)
        )
        v_both = torch.cat((v_fwd, v_bwd), dim=0).float()

        # Build matrix-exponential transitions and run fused O(log K) scan in float32.
        t_both = self._build_transitions(gen_both)

        if h_init_fwd is not None or h_init_bwd is not None:
            init_fwd = (
                h_init_fwd.float().view(bsz, self.n_blocks, self.block_dim)
                if h_init_fwd is not None
                else torch.zeros(
                    bsz, self.n_blocks, self.block_dim, device=h.device, dtype=torch.float32
                )
            )
            init_bwd = (
                h_init_bwd.float().view(bsz, self.n_blocks, self.block_dim)
                if h_init_bwd is not None
                else torch.zeros(
                    bsz, self.n_blocks, self.block_dim, device=h.device, dtype=torch.float32
                )
            )
            init_both = torch.cat((init_fwd, init_bwd), dim=0)
            v0 = v_both[:, 0] + torch.matmul(t_both[:, 0], init_both.unsqueeze(-1)).squeeze(-1)
            v_both = torch.cat((v0.unsqueeze(1), v_both[:, 1:]), dim=1)

        states_both = _parallel_linear_scan(t_both, v_both)
        h_fwd, h_bwd_rev = states_both.chunk(2, dim=0)
        h_bwd = h_bwd_rev.flip(1)

        h_fwd_flat = h_fwd.reshape(bsz, k_len, self.d_model).to(orig_dtype)
        h_bwd_flat = h_bwd.reshape(bsz, k_len, self.d_model).to(orig_dtype)

        merged = torch.cat((h_fwd_flat, h_bwd_flat), dim=-1)
        h = h + self.drop(self.out_proj(self.scan_norm(merged)))
        h = h + self.drop(self.ffn(self.norm2(h)))

        return h, h_fwd_flat[:, -1], h_bwd_flat[:, 0]


class MultiQueryPathPool(nn.Module):
    """Fixed-query attentive pooling over continuous path states (O(K * M), zero self-attn)."""

    def __init__(self, d_model: int, n_queries: int = 4) -> None:
        super().__init__()
        if d_model % n_queries != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by n_queries ({n_queries})."
            )
        self.d_model = d_model
        self.n_queries = n_queries
        self.val_dim = d_model // n_queries
        self.scale = 1.0 / math.sqrt(d_model)
        self.queries = nn.Parameter(torch.randn(n_queries, d_model) * (1.0 / math.sqrt(d_model)))
        self.norm = RMSNorm(d_model)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, self.val_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, path_states: torch.Tensor) -> torch.Tensor:
        x = self.norm(path_states)
        keys = self.k_proj(x)  # [B, K, D]
        vals = self.v_proj(x)  # [B, K, D // M]
        scores = torch.einsum("md,bkd->bmk", self.queries, keys) * self.scale
        weights = F.softmax(scores.float(), dim=-1).to(vals.dtype)
        pooled = torch.einsum("bmk,bkd->bmd", weights, vals)
        return self.out_proj(pooled.flatten(1))


class LogNCDEEncoder(nn.Module):
    """Deep Bidirectional Log-NCDE / SLiCE continuous-time path encoder.

    Parameters
    ----------
    d_model:
        Hidden dimension of continuous path states and global context.
    n_layers:
        Number of stacked :class:`BiSLiCELayer` blocks.
    block_dim:
        Size ``b`` of each independent ``b x b`` linear ODE block.
    d_ctrl:
        Dimension of the projected chunk log-signature control stream.
    ffn_hidden:
        Hidden width of each SwiGLU block.
    n_pool_queries:
        Number of learned fixed queries for global multi-query pooling.
    dropout:
        Residual dropout probability.
    chunk_logsig_dim:
        Dimension of per-chunk depth-3 Lyndon log-signatures (default 14).
    global_logsig_dim:
        Dimension of global depth-3 Lyndon log-signature (default 14).
    boundary_dim:
        Dimension of dimensionless G-invariant boundary features (default 4).
    """

    def __init__(
        self,
        d_model: int = 384,
        n_layers: int = 6,
        block_dim: int = 8,
        d_ctrl: int = 48,
        ffn_hidden: int | None = 256,
        n_pool_queries: int = 4,
        dropout: float = 0.05,
        chunk_logsig_dim: int = LOGSIG_DIM,
        global_logsig_dim: int = LOGSIG_DIM,
        boundary_dim: int = BOUNDARY_DIM,
    ) -> None:
        super().__init__()
        if d_model % block_dim != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by block_dim ({block_dim}).")

        self.d_model = d_model
        self.n_layers = n_layers
        self.block_dim = block_dim
        self.n_blocks = d_model // block_dim
        self.d_ctrl = d_ctrl

        # Depth-aware SignedLogNorm for chunk and global depth-3 Lyndon log-signatures.
        chunk_scales = (
            (0.05,) * 3 + (0.005,) * 3 + (0.0005,) * 8
            if chunk_logsig_dim == LOGSIG_DIM
            else None
        )
        global_scales = (
            (0.5,) * 3 + (0.1,) * 3 + (0.02,) * 8
            if global_logsig_dim == LOGSIG_DIM
            else None
        )
        self.chunk_norm = SignedLogNorm(chunk_logsig_dim, init_scales=chunk_scales)
        self.global_norm = SignedLogNorm(global_logsig_dim, init_scales=global_scales)
        self.boundary_norm = SignedLogNorm(boundary_dim, init_scales=(1.0,) * boundary_dim)

        # Control stream and continuous-time initial state embeddings.
        self.ctrl_proj = nn.Sequential(
            nn.Linear(chunk_logsig_dim, d_ctrl),
            nn.SiLU(),
            nn.Linear(d_ctrl, d_ctrl),
            RMSNorm(d_ctrl),
        )
        self.chunk_stem = nn.Sequential(
            nn.Linear(chunk_logsig_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.global_proj = nn.Sequential(
            nn.Linear(global_logsig_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            RMSNorm(d_model),
        )
        self.boundary_proj = nn.Sequential(
            nn.Linear(boundary_dim, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, d_model),
            RMSNorm(d_model),
        )

        # Boundary-conditioned forward (tau=0) and backward (tau=1) initial states for layer 0.
        self.init_fwd_proj = nn.Linear(boundary_dim, d_model)
        self.init_bwd_proj = nn.Linear(boundary_dim, d_model)

        self.layers = nn.ModuleList(
            [
                BiSLiCELayer(
                    d_model=d_model,
                    d_ctrl=d_ctrl,
                    block_dim=block_dim,
                    ffn_hidden=ffn_hidden,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )

        self.final_path_norm = RMSNorm(d_model)
        self.pool = MultiQueryPathPool(d_model, n_queries=n_pool_queries)

        # Fuse multi-query pool + h_fwd[:, -1] + h_bwd[:, 0] + global_logsig + boundary_feats.
        self.global_fuse = nn.Sequential(
            RMSNorm(5 * d_model),
            nn.Linear(5 * d_model, d_model, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity(),
            nn.Linear(d_model, d_model, bias=False),
            RMSNorm(d_model),
        )

    def forward(
        self,
        chunk_logsig: torch.Tensor,
        global_logsig: torch.Tensor,
        boundary_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode continuous path log-signatures into path states and global context.

        Parameters
        ----------
        chunk_logsig:
            Per-chunk depth-3 Lyndon log-signatures ``[B, K, 14]``.
        global_logsig:
            Global depth-3 Lyndon log-signature over ``[0, 1]``, ``[B, 14]``.
        boundary_feats:
            Dimensionless boundary features ``[B, 4]`` =
            ``[origin_anchored, f*(0), f*(1), noise_est]``.

        Returns
        -------
        tuple[Tensor, Tensor]
            ``(path_states [B, K, d_model], global_ctx [B, d_model])``.
        """
        c_norm = self.chunk_norm(chunk_logsig)
        g_norm = self.global_norm(global_logsig)
        b_norm = self.boundary_norm(boundary_feats)

        u = self.ctrl_proj(c_norm)  # [B, K, d_ctrl]
        h = self.chunk_stem(c_norm)  # [B, K, d_model]

        h_init_fwd = self.init_fwd_proj(b_norm)
        h_init_bwd = self.init_bwd_proj(b_norm)

        h_fwd_last = h[:, -1]
        h_bwd_first = h[:, 0]
        for idx, layer in enumerate(self.layers):
            h, h_fwd_last, h_bwd_first = layer(
                h,
                u,
                h_init_fwd=h_init_fwd if idx == 0 else None,
                h_init_bwd=h_init_bwd if idx == 0 else None,
            )

        path_states = self.final_path_norm(h)
        pooled = self.pool(path_states)
        g_emb = self.global_proj(g_norm)
        b_emb = self.boundary_proj(b_norm)

        fused_in = torch.cat((pooled, h_fwd_last, h_bwd_first, g_emb, b_emb), dim=-1)
        global_ctx = self.global_fuse(fused_in)
        return path_states, global_ctx
