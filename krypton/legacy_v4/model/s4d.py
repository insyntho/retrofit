"""Causal S4D (Diagonal Complex State-Space Model, Gu et al. 2022) with ZOH + FFT conv."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalS4DLayer(nn.Module):
    """Diagonal complex continuous-time SSM: h' = Lambda * h + B * x, y = Re(C * h) + D * x.

    Uses HiPPO-Lin complex eigenvalue initialization Lambda_k = -0.5 + i * pi * k,
    Zero-Order Hold (ZOH) discretization with learned log-step dt, and exact causal
    O(L log L) FFT convolution.
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        dt_min: float = 0.004,
        dt_max: float = 0.1,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_half = d_state // 2  # conjugate pairs -> real output via 2 * Re(...)

        # Learned log step size dt per channel
        log_dt = torch.rand(d_model) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        self.log_dt = nn.Parameter(log_dt)

        # HiPPO-Lin initialization: Re(Lambda) = -0.5, Im(Lambda) = pi * (0, 1, ..., n_half-1)
        log_a_real = torch.full((d_model, self.n_half), math.log(0.5))
        a_imag = math.pi * torch.arange(self.n_half, dtype=torch.float32).unsqueeze(0).repeat(d_model, 1)
        self.log_a_real = nn.Parameter(log_a_real)
        self.a_imag = nn.Parameter(a_imag)

        # Complex output projection C (absorbs B)
        c_init = torch.randn(d_model, self.n_half, 2) * (1.0 / math.sqrt(self.n_half))
        self.C = nn.Parameter(c_init)
        self.D = nn.Parameter(torch.ones(d_model))

        # Gated linear unit (GLU) channel mixing
        self.out_proj = nn.Linear(d_model, 2 * d_model)
        self.drop = nn.Dropout(dropout)

    def _kernel(self, length: int) -> torch.Tensor:
        """Compute causal ZOH convolution kernel K of shape (d_model, length)."""
        dt = torch.exp(self.log_dt).unsqueeze(-1)  # (H, 1)
        A = -torch.exp(self.log_a_real) + 1j * self.a_imag  # (H, N/2), Re(A) < 0 strictly stable
        C = torch.view_as_complex(self.C)  # (H, N/2)

        dtA = dt * A  # (H, N/2)
        # Exact pole-free & cancellation-free ZOH: (exp(dtA) - 1) / A = dt * phi1(dtA)
        # where phi1(z) = (exp(z) - 1) / z = 1 + z/2 + z^2/6 for |z| < 1e-3.
        small = dtA.abs() < 1e-3
        safe_z = torch.where(small, torch.ones_like(dtA), dtA)
        phi1_exact = (torch.exp(safe_z) - 1.0) / safe_z
        phi1_taylor = 1.0 + 0.5 * dtA + (dtA * dtA) / 6.0
        phi1 = torch.where(small, phi1_taylor, phi1_exact)
        C_tilde = C * (dt * phi1)  # (H, N/2)

        # Vandermonde powers exp(dtA * l) for l = 0..L-1
        steps = torch.arange(length, device=dt.device, dtype=dt.dtype)  # (L,)
        K_complex = torch.einsum("hn,hnl->hl", C_tilde, torch.exp(dtA.unsqueeze(-1) * steps))
        return 2.0 * K_complex.real  # (H, L)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Causal forward pass. Input x: (B, L, H) -> Output: (B, L, H)."""
        B, L, H = x.shape
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            u = x.float().transpose(1, 2)  # (B, H, L)
            k = self._kernel(L)  # (H, L)
            fft_len = 2 * L
            u_f = torch.fft.rfft(u, n=fft_len)
            k_f = torch.fft.rfft(k, n=fft_len)
            y = torch.fft.irfft(u_f * k_f.unsqueeze(0), n=fft_len)[..., :L]
            y = y + u * self.D.float().view(1, H, 1)
        y = F.gelu(y.to(orig_dtype).transpose(1, 2))  # (B, L, H)
        y = F.glu(self.out_proj(y), dim=-1)  # (B, L, H)
        return self.drop(y)
