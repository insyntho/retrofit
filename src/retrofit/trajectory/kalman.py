"""3-state continuous-time Kalman filter and Rauch-Tung-Striebel smoother."""

from dataclasses import dataclass

import numpy as np

from retrofit.types import FloatArray

_EYE3 = np.eye(3, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class FilterResult:
    """Outputs from the unit-noise forward Kalman pass."""

    innovations: FloatArray
    norm_innov_vars: FloatArray
    filtered_means: FloatArray
    filtered_covs: FloatArray


def transition_matrix(h: float) -> FloatArray:
    """Return state transition matrix Phi(h) for [u, u', u'']."""
    return np.array(
        [
            [1.0, h, 0.5 * h * h],
            [0.0, 1.0, h],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def unit_diffusion_cov(h: float) -> FloatArray:
    """Return integrated Wiener process covariance Q(h) for unit diffusion."""
    h2 = h * h
    h3 = h2 * h
    h4 = h3 * h
    h5 = h4 * h
    return np.array(
        [
            [h5 / 20.0, h4 / 8.0, h3 / 6.0],
            [h4 / 8.0, h3 / 3.0, h2 / 2.0],
            [h3 / 6.0, h2 / 2.0, h],
        ],
        dtype=np.float64,
    )


def kalman_filter_unit(
    tau: FloatArray,
    u_obs: FloatArray,
    obs_vars_norm: FloatArray,
    lam: float,
    m0: FloatArray,
    c0: FloatArray,
) -> FilterResult:
    """Run unit-noise-scaled forward Kalman filter over sorted grid tau."""
    n = tau.size
    means = np.empty((n, 3), dtype=np.float64)
    covs = np.empty((n, 3, 3), dtype=np.float64)
    innovations = np.zeros(n, dtype=np.float64)
    norm_vars = np.ones(n, dtype=np.float64)

    m = m0.astype(np.float64, copy=True)
    c = 0.5 * (c0 + c0.T)

    for i in range(n):
        if i > 0:
            h = float(tau[i] - tau[i - 1])
            if h > 0.0:
                phi = transition_matrix(h)
                m = phi @ m
                c = phi @ c @ phi.T + lam * unit_diffusion_cov(h)
                c = 0.5 * (c + c.T)

        r_i = float(obs_vars_norm[i])
        if np.isfinite(r_i):
            nu = float(u_obs[i] - m[0])
            s_norm = max(float(c[0, 0]) + r_i, 1e-15)
            gain = c[:, 0] / s_norm
            m = m + gain * nu
            i_kh = _EYE3.copy()
            i_kh[:, 0] -= gain
            c = i_kh @ c @ i_kh.T + np.outer(gain, gain) * r_i
            c = 0.5 * (c + c.T)
            innovations[i] = nu
            norm_vars[i] = s_norm

        means[i] = m
        covs[i] = c

    return FilterResult(
        innovations=innovations,
        norm_innov_vars=norm_vars,
        filtered_means=means,
        filtered_covs=covs,
    )


def kalman_rts_smooth(
    tau: FloatArray,
    u_obs: FloatArray,
    obs_vars_norm: FloatArray,
    lam: float,
    m0: FloatArray,
    c0: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Run forward Kalman filter and backward RTS smoother on sorted grid tau."""
    n = tau.size
    filt = kalman_filter_unit(tau, u_obs, obs_vars_norm, lam, m0, c0)
    smooth_means = filt.filtered_means.copy()
    smooth_covs = filt.filtered_covs.copy()

    for k in range(n - 2, -1, -1):
        h = float(tau[k + 1] - tau[k])
        if h <= 0.0:
            smooth_means[k] = smooth_means[k + 1]
            smooth_covs[k] = smooth_covs[k + 1]
            continue

        phi = transition_matrix(h)
        m_filt = filt.filtered_means[k]
        c_filt = filt.filtered_covs[k]
        m_pred = phi @ m_filt
        c_pred = phi @ c_filt @ phi.T + lam * unit_diffusion_cov(h)
        c_pred = 0.5 * (c_pred + c_pred.T)

        rhs = phi @ c_filt
        reg = max(float(np.trace(c_pred)) * 1e-12, 1e-15)
        try:
            gain_t = np.linalg.solve(c_pred + reg * _EYE3, rhs)
        except np.linalg.LinAlgError:
            gain_t = np.linalg.pinv(c_pred + reg * _EYE3) @ rhs
        gain = gain_t.T

        smooth_means[k] = m_filt + gain @ (smooth_means[k + 1] - m_pred)
        c_smooth = c_filt + gain @ (smooth_covs[k + 1] - c_pred) @ gain.T
        smooth_covs[k] = 0.5 * (c_smooth + c_smooth.T)

    return smooth_means, smooth_covs
