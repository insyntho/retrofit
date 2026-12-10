"""T2L mini physics: rigid trolley at steady speed on the string, a link (rod or tension-only rope), a load.

Screen frame: X = AX * t, Y = y(t) (same as the reader's features). Trolley speed v = 1 in arc length.
"""
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.signal import cont2discrete, lfilter

AX = 2.0


class Rail:
    def __init__(self, tp, yp, n_fine=40001):
        sp = make_interp_spline(np.asarray(tp, float), np.asarray(yp, float), k=3)
        t = np.linspace(tp[0], tp[-1], n_fine)
        y, y1, y2 = sp(t), sp(t, 1), sp(t, 2)
        sp_ = np.hypot(AX, y1)
        s = np.concatenate([[0], np.cumsum(0.5 * (sp_[1:] + sp_[:-1]) * np.diff(t))])
        self.t, self.s, self.L = t, s, s[-1]
        self.X, self.Y = AX * t, y
        self.Tx, self.Ty = AX / sp_, y1 / sp_
        self.k = AX * y2 / sp_**3  # signed curvature (moment)

    def on(self, s_grid):
        f = lambda a: np.interp(s_grid, self.s, a)
        return f(self.X), f(self.Y), f(self.Tx), f(self.Ty), f(self.k), f(self.t)


def ride(rail, L=0.15, g=0.0, zeta=0.157, gamma=None, rope=False, h=2e-4, flip=False):
    """Simulate the load. Returns dict of per-step channels on a uniform s grid (step h).

    g > 0: gravity pendulum (rest = straight down). g = 0: zero-g towed load in viscous drag
    (rest = trailing behind). gamma = world-frame viscous drag. rope=True: tension-only cable,
    goes slack when T < 0, snaps taut with an inelastic impact (impulse recorded).
    """
    n = int(rail.L / h)
    sg = np.arange(n) * h
    X, Y, Tx, Ty, K, tt = rail.on(sg)
    if flip:
        Y, Ty, K = -Y, -Ty, -K
    Nx, Ny = -Ty, Tx
    Ax, Ay = K * Nx, K * Ny  # trolley acceleration (v = 1)
    w0 = np.sqrt(g / L) if g > 0 else 1.0 / L
    if gamma is None:
        gamma = 2 * zeta * w0
    phi = -np.pi / 2 if g > 0 else np.arctan2(-Ty[0], -Tx[0])
    dphi = 0.0
    taut = True
    Q = U = None
    out_rel = np.zeros(n); out_T = np.zeros(n); out_J = np.zeros(n); out_slack = np.zeros(n, bool)
    out_rate = np.zeros(n)
    for i in range(n):
        px, py = X[i], Y[i]
        vx, vy = Tx[i], Ty[i]
        if taut:
            ex, ey = np.cos(phi), np.sin(phi)
            qx_, qy_ = vx - L * dphi * ey, vy + L * dphi * ex  # load velocity
            Fx, Fy = -gamma * qx_, -g - gamma * qy_
            T = (Fx * ex + Fy * ey) - (Ax[i] * ex + Ay[i] * ey) + L * dphi**2
            if rope and T < 0:
                taut = False
                Q = np.array([px + L * ex, py + L * ey]); U = np.array([qx_, qy_])
            else:
                ddphi = ((Fx - Ax[i]) * (-ey) + (Fy - Ay[i]) * ex) / L
                dphi += h * ddphi
                phi += h * dphi
                out_T[i] = T
        if not taut:
            out_slack[i] = True
            U = U + h * np.array([-gamma * U[0], -g - gamma * U[1]])
            Q = Q + h * U
            d = Q - np.array([px, py]); r = np.hypot(*d)
            if r >= L:
                e = d / r
                W = U - np.array([vx, vy])
                wr = W @ e
                J = max(wr, 0.0)
                W = W - J * e
                out_J[i] = J
                phi = np.arctan2(e[1], e[0]); dphi = (W @ np.array([-e[1], e[0]])) / L
                taut = True
        rest = -np.pi / 2 if g > 0 else np.arctan2(-Ty[i], -Tx[i])
        cur = phi if taut else np.arctan2(Q[1] - py, Q[0] - px)
        out_rel[i] = (cur - rest + np.pi) % (2 * np.pi) - np.pi
        out_rate[i] = dphi if taut else 0.0
    return dict(s=sg, t=tt, k=K, rel=out_rel, rate=out_rate, T=out_T, J=out_J, slack=out_slack)


def linear_cabin(k_u, ds, omega, zeta=0.157):
    """Repo cabin (steady speed): psi'' + 2 zeta w psi' + w^2 psi = -dk/ds, batched over rows.
    Returns (psi, psi_dot, energy). k_u: (B, N) curvature on a uniform arc-length grid."""
    num = [[-1.0, 0.0]]; den = [1.0, 2 * zeta * omega, omega**2]
    b, a, _ = cont2discrete((num, den), ds, method="bilinear")
    psi = lfilter(b.ravel(), a, k_u, axis=-1)
    numd = [[-1.0, 0.0, 0.0]]
    bd, ad, _ = cont2discrete((numd, den), ds, method="bilinear")
    rate = lfilter(bd.ravel(), ad, k_u, axis=-1)
    return psi, rate, rate**2 + omega**2 * psi**2


def towed_linear(k_u, ds, L):
    """Small-angle zero-g towed load, massless limit (tractrix): dphi/ds = -k - phi/L.
    = causal exponential moving average of curvature with memory length L, times -L."""
    a = np.exp(-ds / L)
    return lfilter([-(1 - a) * L], [1, -a], k_u, axis=-1)
