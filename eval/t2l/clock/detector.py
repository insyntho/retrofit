"""Clock-trolley T2L rack -> symbolic sum detector -> rune compressor.  Runs on the rail only.

Rail: C2 interpolating cubic, box frame t in [0,1], y in [0,1].
Clock trolley: rigid, horizontal speed 1 box per unit time, so its acceleration is (0, y''(t)).
Each load: tension-only steel cable, stretch mode. Taut: z'' + 2 zeta w0 z' + w0^2 z = y''(t) (proofs.py P1-P7).
Slack (stretch e = e_s + z < 0): load in free fall, no cable force. Simulated as such, never linearised silently.
"""
import numpy as np, sympy as sp
from scipy.interpolate import make_interp_spline
from scipy.optimize import least_squares

ZETA = 0.157                                  # Edy's "amortize": log decrement 1 per cycle
U_STAR = 2*np.sqrt(1-ZETA**2)-1               # proofs.py P4 (exact)
F_STAR = (1+U_STAR)/((U_STAR-1)**2+4*ZETA**2*U_STAR)

class Rail:
    def __init__(self, tp, yp):
        yp = np.asarray(yp, float); lo, hi = yp.min(), yp.max()
        self.sp = make_interp_spline(np.asarray(tp, float), (yp-lo)/(hi-lo), k=3)
    def __call__(self, t, k=0): return self.sp(t, k)

H1 = 4.08750983097                            # proofs.py P8: ||h||_1 at zeta = 0.157

def rack(rail, f_lo=0.5, f_hi=40.0, n_cables=160, g=None, h=2e-5):
    """Dense rack of loads on tension-only cables. Returns cable freqs (cycles/box), mean energy, slack fraction."""
    w0 = 2*np.pi*np.exp(np.linspace(np.log(f_lo), np.log(f_hi), n_cables))
    n = int(round(1/h)); tt = np.arange(n+1)*h
    acc = rail(tt, 2)                            # trolley vertical acceleration (rail is C2: y'' continuous)
    if g is None: g = 1.001*H1*np.abs(acc).max()  # P8: provably never slack on this rail
    e_s = g/w0**2                                # static stretch
    z = np.zeros_like(w0); v = np.zeros_like(w0)  # start at rest, hanging (taut, static stretch)
    Esum = np.zeros_like(w0); slack = np.zeros_like(w0)
    def accel(z, v, a):
        taut = (e_s + z) > 0
        # taut: cable force + internal damping ; slack: no cable force, load falls freely relative to the trolley
        return np.where(taut, a - 2*ZETA*w0*v - w0**2*z, a - g + 0*v)   # relative frame: e'' = y'' - Yload''
    for i in range(n):
        a0, a1, am = acc[i], acc[i+1], 0.5*(acc[i]+acc[i+1])
        k1z, k1v = v, accel(z, v, a0)
        k2z, k2v = v+.5*h*k1v, accel(z+.5*h*k1z, v+.5*h*k1v, am)
        k3z, k3v = v+.5*h*k2v, accel(z+.5*h*k2z, v+.5*h*k2v, am)
        k4z, k4v = v+h*k3v, accel(z+h*k3z, v+h*k3v, a1)
        z = z+h/6*(k1z+2*k2z+2*k3z+k4z); v = v+h/6*(k1v+2*k2v+2*k3v+k4v)
        Esum += v*v + w0**2*z*z; slack += (e_s+z) <= 0
    return w0/(2*np.pi), Esum/n, slack/n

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
               rail_slack_fraction=float(slack.max()), sum_split=None)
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
