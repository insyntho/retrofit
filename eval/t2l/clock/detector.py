"""Clock-trolley T2L rack (hinged-arm seismographs) -> symbolic sum detector -> rune compressor. Rail only.

Rail: C2 interpolating cubic, box frame t in [0,1], y in [0,1].
Clock trolley: rigid, horizontal speed 1 box per unit time, so its acceleration is (0, y''(t)).
Each load: horizontal hinged arm, rigid link, rotational swing, zero-g (Edy 12-10). Exact nonlinear law simulated (P7),
flip-exact (P8), angle capped by arm length so the linear resonance law holds (P9).
"""
import numpy as np, sympy as sp
from scipy.interpolate import make_interp_spline
from scipy.optimize import least_squares

ZETA = 0.157                                  # Edy's "amortize": log decrement 1 per cycle
U_STAR = 1-2*ZETA**2                          # proofs.py P11a (exact, <z^2> readout)
F_STAR = (1+U_STAR)/((U_STAR-1)**2+4*ZETA**2*U_STAR)

class Rail:
    def __init__(self, tp, yp):
        yp = np.asarray(yp, float); lo, hi = yp.min(), yp.max()
        self.sp = make_interp_spline(np.asarray(tp, float), (yp-lo)/(hi-lo), k=3)
    def __call__(self, t, k=0): return self.sp(t, k)

H1 = 4.08750983097                            # proofs.py P9: ||h||_1 at zeta = 0.157
TH_MAX = 0.1                                  # arm angle cap (rad): cos(th) >= 0.995, linear law to 0.5% (P9)

def rack(rail, f_lo=0.5, f_hi=40.0, n_arms=160, h=2e-5, readout='z2'):
    """Dense rack of horizontal hinged arms (vertical seismographs) on the clock trolley, zero-g.
    Exact nonlinear arm law (P7): th'' + 2 zeta w0 th' + w0^2 th = -(y''/l) cos(th). Each arm's length l is set
    from P9 so |th| <= TH_MAX on this rail. Energy read in tip units (l*th), where P1-P6 hold."""
    w0 = 2*np.pi*np.exp(np.linspace(np.log(f_lo), np.log(f_hi), n_arms))
    n = int(round(1/h)); tt = np.arange(n+1)*h
    acc = rail(tt, 2)
    l = H1*np.abs(acc).max()/(w0**2*TH_MAX)
    th = np.zeros_like(w0); v = np.zeros_like(w0); Esum = np.zeros_like(w0); thmax = np.zeros_like(w0)
    stride = 20; Zs = []
    F = lambda th, v, a: -2*ZETA*w0*v - w0**2*th - (a/l)*np.cos(th)
    for i in range(n):
        a0, a1, am = acc[i], acc[i+1], 0.5*(acc[i]+acc[i+1])
        k1t, k1v = v, F(th, v, a0)
        k2t, k2v = v+.5*h*k1v, F(th+.5*h*k1t, v+.5*h*k1v, am)
        k3t, k3v = v+.5*h*k2v, F(th+.5*h*k2t, v+.5*h*k2v, am)
        k4t, k4v = v+h*k3v, F(th+h*k3t, v+h*k3v, a1)
        th = th+h/6*(k1t+2*k2t+2*k3t+k4t); v = v+h/6*(k1v+2*k2v+2*k3v+k4v)
        Esum += l*l*(v*v + w0**2*th*th); thmax = np.maximum(thmax, np.abs(th))
        if (i+1) % stride == 0: Zs.append(l*th)
    if readout == 'z2':
        # <z^2> after removing the arm's start-up transient: the transient lies exactly in the arm's homogeneous span
        # {e^{-zeta w0 t} cos(wd t), e^{-zeta w0 t} sin(wd t)} (proofs P1b), so project it out per arm.
        Z = np.array(Zs); ts = (np.arange(len(Zs))+1)*stride*h; wd = w0*np.sqrt(1-ZETA**2); out = np.empty_like(w0)
        for j in range(w0.size):
            env = np.exp(-ZETA*w0[j]*ts); B = np.column_stack([env*np.cos(wd[j]*ts), env*np.sin(wd[j]*ts)])
            r = Z[:, j] - B @ np.linalg.lstsq(B, Z[:, j], rcond=None)[0]; out[j] = np.mean(r*r)
        return w0/(2*np.pi), out, thmax
    return w0/(2*np.pi), Esum/n, thmax

def peaks(f, E):
    """Strict interior local maxima of the energy curve, mapped through the exact inverse (P4): tone = cable / sqrt(u*)."""
    i = np.flatnonzero((E[1:-1] > E[:-2]) & (E[1:-1] > E[2:])) + 1
    out = []
    for j in i:   # parabolic vertex in log f (sub-cable resolution), then exact inverse
        y0, y1, y2 = np.log(E[j-1:j+2]); d = 0.5*(y0-y2)/(y0-2*y1+y2)
        lf = np.log(f[j]) + d*(np.log(f[1])-np.log(f[0]))
        out.append(np.exp(lf)/np.sqrt(U_STAR))
    return out

# ---------------- rune word + compressor (same reading as gallery/flow-poc/symbolic.py read_word/compress_word) ----------------
def read_word(fn, floor, n=40001, margin=0.0):
    q = np.linspace(margin, 1-margin, n); y1, y2 = fn(q, 1), fn(q, 2)
    m = np.abs(y2) > floor
    if not m.any(): return ''                    # straight at any slope = epsilon
    lab = np.where(y1 > 0, np.where(y2 > 0, 'A', 'B'), np.where(y2 < 0, 'C', 'D'))[m]
    keep = np.r_[True, lab[1:] != lab[:-1]]
    return ''.join(lab[keep])

def compress_word(word):
    for u in ('ABCD', 'BCDA', 'CDAB', 'DABC'):
        if len(word) >= 4 and all(word[i] == u[i % 4] for i in range(len(word))):
            return f'({u})^{len(word)/4:g}', 1 + 1          # cycle + exponent: 2 symbols
    return word or 'ε', max(len(word), 1)

def tone_fn(f, c, s):
    W = 2*np.pi*f
    return lambda q, k=0: np.real((1j*W)**k * (c - 1j*s) * np.exp(1j*W*q))   # c cos + s sin, k-th derivative

def split(rail, tones, n=4001):
    """VALUES stage: amplitudes/phases (linear) + frequency polish (variable projection) on the rail; returns tones."""
    q = np.linspace(0, 1, n); y = rail(q)
    P = np.polynomial.legendre.legvander(2*q-1, 3)   # smooth cubic trend, only to unbias tone values
    def design(fs): return np.column_stack([P] + [g(2*np.pi*f*q) for f in fs for g in (np.cos, np.sin)])
    def resid(fs): M = design(fs); return y - M @ np.linalg.lstsq(M, y, rcond=None)[0]
    fs = least_squares(resid, np.array(tones), x_scale=np.array(tones)).x
    coef = np.linalg.lstsq(design(fs), y, rcond=None)[0]
    return [(f, coef[4+2*i], coef[5+2*i]) for i, f in enumerate(fs)]

def has_cycle(w): return any(len(set(w[i:i+4])) == 4 for i in range(len(w)-3))

def read(rail, verbose=True, trend_floor=1e-2):
    """1) full literal word (always exists)
    2) rack peaks = evidence of tones (P4: one steady tone -> exactly one peak; >=2 peaks -> >=2 components)
    3) VALUES: fit line + a subset of peak-tones on the rail (smallest subsets first)
    4) CHECK (counts only): trend = rail - tones must be cycle-free and have a shorter word than the literal.
       Letters where |trend''| < trend_floor * max|rail''| read as straight (the one knob)."""
    floor = 1e-6*np.abs(rail(np.linspace(0, 1, 40001), 2)).max()
    literal = read_word(rail, floor)
    f, E, slack = rack(rail)
    cand = peaks(f, E)
    rep = dict(literal=literal, literal_compressed=compress_word(literal)[0], rack_peaks_cycles=[round(float(c), 3) for c in cand],
               max_arm_angle_rad=float(slack.max()), sum_split=None)
    from itertools import combinations
    tf = trend_floor*np.abs(rail(np.linspace(0, 1, 40001), 2)).max()
    for r in range(1, len(cand)+1):
        best = None
        for sub in combinations(cand, r):
            try: tt = split(rail, list(sub))
            except Exception: continue
            comps = [tone_fn(*x_) for x_ in tt]
            trend = lambda Q, k=0, comps=comps: rail(Q, k) - sum(c(Q, k) for c in comps)
            tw = read_word(trend, tf, margin=0.02)   # cubic end conditions are a choice, not data
            if has_cycle(tw) or len(tw) >= len(literal): continue
            if best is None or len(tw) < len(best[1]): best = (tt, tw, comps)
        # no cycle-free trend at this size -> try more tones
        if best:
            tt, tw, comps = best
            waves = [compress_word(read_word(c, floor))[0] for c in comps]
            twc = compress_word(tw)[0] if tw else 'ε'
            rep.update(sum_split=' + '.join(([] if twc == 'ε' else [twc]) + waves), trend_word=twc,
                       tones=[dict(cycles=round(float(x_[0]), 4), amp=round(float(np.hypot(x_[1], x_[2])), 4)) for x_ in tt])
            break
    if verbose: print(rep)
    return rep
