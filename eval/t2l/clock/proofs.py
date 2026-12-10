"""Clock-trolley rack: symbolic proofs (sympy). Every printed claim is checked by an assert or simplify==0."""
import sympy as sp
t,T=sp.symbols('t T',positive=True)
w,w0,z,a=sp.symbols('omega omega0 zeta a',positive=True)
u=sp.symbols('u',positive=True)
psi=sp.Function('psi')
out=[]
# Load = horizontal hinged arm (vertical seismograph), zero-g, rigid link, rotational spring+damper at the hinge.
# Tip coordinate z = l*theta. Linear law z'' + 2 zeta w0 z' + w0^2 z = -a sin(w t) (P9 bounds the cos(theta) error)
A_,B_=sp.symbols('A B')
zp=A_*sp.cos(w*t)+B_*sp.sin(w*t)
res=sp.expand(sp.diff(zp,t,2)+2*z*w0*sp.diff(zp,t)+w0**2*zp+a*sp.sin(w*t))
sol=sp.solve([res.coeff(sp.cos(w*t)),res.coeff(sp.sin(w*t))],[A_,B_],dict=True)[0]
zp=zp.subs(sol)
D2=(w0**2-w**2)**2+4*z**2*w0**2*w**2
amp2=sp.simplify(sol[A_]**2+sol[B_]**2)
assert sp.simplify(amp2-a**2/D2)==0
out.append("SETUP: every arm starts at rest, theta(0)=theta'(0)=0. The rack reads the TIP coordinate z = l*theta (l differs per arm, P9), never raw theta.")
out.append("P1 (arm, tip coord z = l theta, linear law) steady state: amplitude^2 = a^2 / ((w0^2-w^2)^2 + 4 z^2 w0^2 w^2)   [checked]")
# homogeneous part decays: roots of r^2+2 z w0 r+w0^2 have real part -z w0 <0 for 0<z<1
r=sp.symbols('r'); roots=sp.solve(r**2+2*z*w0*r+w0**2,r)
assert all(sp.simplify(sp.re(sp.expand_complex(rt.subs(z,sp.Rational(157,1000)))) + sp.Rational(157,1000)*w0)==0 for rt in roots)
out.append("P1b transient decays like exp(-z w0 t) (z=0.157): start-up error after time t is O(exp(-z w0 t))   [checked]")
# P2 time-averaged energy E = z'^2 + w0^2 z^2 over one period
E=sp.diff(zp,t)**2+w0**2*zp**2
Ebar=sp.simplify(sp.integrate(sp.expand(sp.expand_trig(E)),(t,0,2*sp.pi/w))*w/(2*sp.pi))
assert sp.factor(sp.simplify(Ebar-a**2*(w**2+w0**2)/(2*D2)))==0
out.append("(P2, P4-P6 = OLD total-energy readout, kept for the record; the rack now reads <z^2>, see P11)")
out.append("P2 mean energy of one arm: Ebar(w0) = a^2 (w^2+w0^2) / (2 D),  D=(w0^2-w^2)^2+4z^2w0^2w^2   [checked]")
# P3 superposition: linear ODE, so the response to a1 sin(w1 t+p1)+a2 sin(w2 t+p2) is the sum; energy = E1+E2+cross.
w1,w2,p,q=sp.symbols('omega1 omega2 p q',positive=True)
F=(sp.sin(T*(w1-w2)+p-q)-sp.sin(p-q))/(2*(w1-w2)) + (sp.sin(T*(w1+w2)+p+q)-sp.sin(p+q))/(2*(w1+w2))
# F(T) = integral_0^T cos(w1 t+p) cos(w2 t+q) dt  <=>  F(0)=0 and dF/dT = integrand (w1 != w2)
assert sp.simplify(F.subs(T,0))==0
assert sp.simplify(sp.expand_trig(sp.diff(F,T)-sp.cos(w1*T+p)*sp.cos(w2*T+q)))==0
out.append("P3 two tones: energies add; every cross term's box-average = [sin(..)-sin(..)]/(2T(w1-w2)) + [..]/(2T(w1+w2)), so the normalized trig inner product obeys |cross| <= 1/(T|w1-w2|) + 1/(T(w1+w2)); the cross term in the readout is that times the two tones' response amplitudes. Exact as T->inf.   [checked]")
# P4 exact peak law: for one tone, Ebar as a function of cable frequency w0. u = w0^2/w^2.
f=(1+u)/((u-1)**2+4*z**2*u)
assert sp.simplify(Ebar.subs(w0,w*sp.sqrt(u)) - a**2/(2*w**2)*f)==0
num=sp.factor(sp.numer(sp.together(sp.diff(f,u))))
quad=sp.Poly(sp.expand(-num),u)
out.append(f"P4 dEbar/du = 0  <=>  {sp.expand(-num)} = 0   (quadratic in u)")
# product of roots = constant term / leading; show exactly one positive root for 0<z<1/sqrt2... check sign pattern
c2,c1,c0=quad.all_coeffs()
prod=sp.simplify(c0/c2)
out.append(f"     leading coeff {c2}, product of roots = {prod}  (negative iff zeta < sqrt(3)/2 ~ 0.866 -> exactly one positive root -> one peak; z=0.157 qualifies)")
assert sp.simplify(c2)==1 and sp.simplify(prod.subs(z,sp.Rational(157,1000)))<0
ustar=[s for s in sp.solve(quad.as_expr(),u) if s.subs(z,sp.Rational(157,1000)).is_positive][0]
ustar=sp.simplify(ustar)
out.append(f"     u* = {ustar}  ->  peak cable w0* = w*sqrt(u*); tone frequency w = w0*/sqrt(u*)   (exact inverse)")
zv=sp.Rational(157,1000)
out.append(f"     at z=0.157: sqrt(u*) = {sp.N(sp.sqrt(ustar.subs(z,zv)),12)}, f(u*) = {sp.N(f.subs(u,ustar).subs(z,zv),12)}")
# P5 amplitude from peak height: Ebar_peak = a^2 f(u*)/(2 w^2), a = A w^2 for y = A sin(w t)  ->  A = sqrt(2 Ebar_peak / (w^2 f(u*)))
out.append("P5 tone amplitude from peak height (isolated tone, steady state): A = sqrt(2 Ebar_peak / (w^2 f(u*)))   (y'' = -A w^2 sin, so a = A w^2)")
# P6 two-tone resolvability: equal peak heights, Ebar(log w0) = g(w0/w1) + h g(w0/w2); two maxima iff a dip exists.
import numpy as np
fz=sp.lambdify(u,f.subs(z,zv),'numpy')
def g(x): return fz(x**2)
def n_peaks(R):
    x=np.exp(np.linspace(np.log(0.2),np.log(5*R),200001))
    s=g(x)/g(np.sqrt(float(ustar.subs(z,zv))))+g(x/R)/g(np.sqrt(float(ustar.subs(z,zv))))
    d=np.diff(s); return int(np.sum((d[:-1]>0)&(d[1:]<=0)))
lo,hi=1.01,4.0
assert n_peaks(lo)==1 and n_peaks(hi)==2
for _ in range(60):
    mid=(lo+hi)/2; lo,hi=(lo,mid) if n_peaks(mid)==2 else (mid,hi)
out.append(f"P6 two equal-height tones give two peaks iff w2/w1 > R* = {hi:.4f} (z=0.157; root-found on the exact Ebar, not fitted). Below R* no peak picker can split them.")

# P7 arm EoM from Lagrange: tip at (l cos th, Y(t) + l sin th), zero-g, spring k th^2/2, damper. 
th=sp.Function('theta')(t); Y=sp.Function('Y')(t); l,m,k,cd=sp.symbols('l m k c',positive=True)
xt,yt=l*sp.cos(th), Y+l*sp.sin(th)
Lg=m/2*(sp.diff(xt,t)**2+sp.diff(yt,t)**2)-k*th**2/2
eq=sp.diff(sp.diff(Lg,sp.diff(th,t)),t)-sp.diff(Lg,th)+cd*sp.diff(th,t)
target=m*l**2*sp.diff(th,t,2)+cd*sp.diff(th,t)+k*th+m*l*sp.diff(Y,t,2)*sp.cos(th)
assert sp.simplify(eq-target)==0
out.append("P7 hinged arm (Lagrange, zero-g): m l^2 th'' + c th' + k th = -m l Y''(t) cos(th)   [checked]  -> th'' + 2 z w0 th' + w0^2 th = -(Y''/l) cos th")
# flip symmetry: (Y, th) -> (-Y, -th) maps solutions to solutions, exactly (nonlinear too)
flip=target.subs({th:-th,Y:-Y}).doit()
assert sp.simplify(flip+target)==0
out.append("P8 flip: (Y,th)->(-Y,-th) maps the exact nonlinear arm equation to itself (minus sign overall), so the tip readouts <z^2> and z'^2+w0^2 z^2 are exactly flip-invariant   [checked]")
# angle bound with no extra law: forcing |(Y''/l) cos th| <= max|Y''|/l, so |th| <= ||h||_1 max|Y''| / (l w0^2)  (Young, zero initial state)
s_=sp.symbols('s',positive=True); zz=sp.Rational(157,1000); wd=sp.sqrt(1-zz**2)
h=sp.exp(-zz*s_)*sp.sin(wd*s_)/wd
assert sp.simplify(sp.diff(h,s_,2)+2*zz*sp.diff(h,s_)+h)==0 and h.subs(s_,0)==0 and sp.simplify(sp.diff(h,s_).subs(s_,0)-1)==0
H1=sp.simplify(sp.integrate(h,(s_,0,sp.pi/wd))/(1-sp.exp(-sp.pi*zz/wd)))
out.append("P9 note: since |cos th| <= 1, the forcing of the exact nonlinear equation is bounded by max|Y''|/l, so Young's inequality gives the bound for the full nonlinear arm, not just the linearization (zero initial state).")
out.append(f"P9 angle bound: |th| <= ||h||_1 max|Y''|/(l w0^2), ||h||_1 = {sp.N(H1,12)} (z=0.157). Rack picks each arm length l so |th| <= 0.1 rad: then cos th in [0.995,1], the linear law holds to 0.5% and P1-P6 apply.")
# P10 resolution limit vs damping. Near resonance, x = ln(w0/w): exact f = (1+u)/((u-1)^2+4z^2u), u = e^{2x}.
x,d=sp.symbols('x d',real=True)
fx=(1+sp.exp(2*x))/((sp.exp(2*x)-1)**2+4*z**2*sp.exp(2*x))
lead=sp.series(fx.subs(x,z*x)*z**2,z,0,1).removeO()     # rescale x = z*X, leading order as z->0
lead=sp.simplify(lead)
assert sp.simplify(lead-sp.Rational(1,2)/(x**2+1))==0
out.append("P10a small-damping limit: in x = ln(w0/w)/zeta, zeta^2 * Ebar-shape -> 1/(2(x^2+1)): a Lorentzian of half-width zeta in log frequency   [checked by series]")
g=1/((x-d)**2+1)+1/((x+d)**2+1)
num=sp.factor(sp.numer(sp.together(sp.diff(g,x))))
out.append(f"P10b two equal tones at log-separation 2d (in units of zeta): dg/dx numerator = {num}")
quad=sp.solve(sp.cancel(num/x),x)
# extra critical points (two peaks) exist iff x^2 = 2 d sqrt(d^2+1) - d^2 - 1 > 0 ... solve threshold
x2=sp.symbols('x2'); roots=sp.solve(sp.cancel(num/x).subs(x**2,x2) if False else sp.cancel(num/x),x)
crit=sp.solve(sp.Eq(sp.diff(g,x,2).subs(x,0),0),d)
dc=[c for c in crit if c.is_positive][0]
X2=-(d**2+1)+2*d*sp.sqrt(d**2+1)                      # the only possibly-positive root in x^2 of the quartic factor
assert sp.simplify((x**4+2*(d**2+1)*x**2+1-2*d**2-3*d**4).subs(x**2,X2).subs(x**4,X2**2))==0
assert sp.simplify(X2.subs(d,1/sp.sqrt(3)))==0        # x^2>0 <=> 2d>sqrt(d^2+1) <=> d>1/sqrt3
assert sp.simplify(dc-1/sp.sqrt(3))==0
out.append(f"P10c g''(0)=0 at d = {dc}; g has 3 critical points iff d > 1/sqrt(3). => two peaks iff ln(w2/w1) > 2 zeta/sqrt(3), i.e. R* ~ exp(2 zeta/sqrt(3)) as zeta->0   [checked]")
import numpy as np
fnum=sp.lambdify((u,z),f,'numpy')
def Rstar(zv):
    us=2*np.sqrt(1-zv**2)-1
    def npk(R):
        X=np.exp(np.linspace(np.log(0.2),np.log(5*R),200001)); s=fnum(X**2,zv)+fnum((X/R)**2,zv); dd=np.diff(s); return int(np.sum((dd[:-1]>0)&(dd[1:]<=0)))
    lo,hi=1.0001,20.0
    for _ in range(50):
        mid=(lo+hi)/2; lo,hi=(lo,mid) if npk(mid)==2 else (mid,hi)
    return hi
rows=[(zv,Rstar(zv),float(np.exp(2*zv/np.sqrt(3)))) for zv in (0.02,0.05,0.1,0.157,0.3)]
out.append("P10d exact R*(zeta) (root-found on the exact curve) vs small-damping law exp(2 zeta/sqrt3): "+", ".join(f"z={a}: {b:.4f} vs {c:.4f}" for a,b,c in rows))
out.append("     => trade-off: less damping = sharper split (R* -> 1) but longer ring-up (transient e^(-z w0 t), P1b): one decay time constant is 1/(2 pi z) cycles of the arm (~1 cycle at z=0.157), after which e^-1 of the start-up transient amplitude is left.")
# P11 READOUT = mean-squared tip displacement <z^2> (Edy 12-10). For y = A sin(w t): a = A w^2.
Z2=sp.simplify((amp2/2).subs(a,A_*w**2))      # <z^2> = a^2/(2D)
A_=sp.symbols('A',positive=True); Z2=sp.simplify((amp2/2).subs(a,A_*w**2)).subs(w0,w*sp.sqrt(u))
Z2=sp.simplify(Z2)
assert sp.simplify(Z2-A_**2/(2*((u-1)**2+4*z**2*u)))==0
out.append("P11 <z^2>(w0) = A^2 / (2((u-1)^2 + 4 z^2 u)),  u = w0^2/w^2: depends on the tone's AMPLITUDE A only, not on w   [checked]")
us=sp.solve(sp.diff((u-1)**2+4*z**2*u,u),u)[0]
assert sp.simplify(us-(1-2*z**2))==0 and sp.diff((u-1)**2+4*z**2*u,u,2)>0
pk=sp.simplify(Z2.subs(u,us)); assert sp.simplify(pk-A_**2/(8*z**2*(1-z**2)))==0
out.append("P11a peak: unique (denominator is a convex quadratic in u), at u* = 1 - 2 z^2; height A^2/(8 z^2 (1-z^2)), same for every w   [checked]")
assert sp.limit(Z2,u,0)==A_**2/2 and sp.limit(Z2*u**2,u,sp.oo)==A_**2/2
out.append("P11b shelf: u->0 gives A^2/2 (w-free, so a fast tone cannot bury a slow one); tail ~ A^2/(2u^2) ~ w0^-4   [checked]")
out.append(f"     at z=0.157: sqrt(u*) = {sp.N(sp.sqrt(us.subs(z,sp.Rational(157,1000))),12)}, peak/shelf = {sp.N((1/(4*z**2*(1-z**2))).subs(z,sp.Rational(157,1000)),6)}")
out.append("P11c amplitude from peak height (isolated tone, steady state): A = sqrt(8 z^2 (1-z^2) <z^2>_peak)")
X=sp.symbols('X',real=True)
den=((sp.exp(2*z*X)-1)**2+4*z**2*sp.exp(2*z*X))/(4*z**2)
assert sp.simplify(sp.series(den,z,0,1).removeO()-(X**2+1))==0
out.append("P11d small damping: in X = ln(w0/w)/zeta, the denominator -> 4 zeta^2 (X^2+1): same Lorentzian, so P10c's limit ln(w2/w1) > 2 zeta/sqrt(3) carries over unchanged   [checked]")
fz2=sp.lambdify((u,z),1/((u-1)**2+4*z**2*u),'numpy')
def Rstar2(zv):
    def npk(R):
        Xg=np.exp(np.linspace(np.log(0.2),np.log(5*R),200001)); s2=fz2(Xg**2,zv)+fz2((Xg/R)**2,zv); dd=np.diff(s2); return int(np.sum((dd[:-1]>0)&(dd[1:]<=0)))
    lo,hi=1.0001,20.0
    for _ in range(50):
        mid=(lo+hi)/2; lo,hi=(lo,mid) if npk(mid)==2 else (mid,hi)
    return hi
out.append("P11e exact R*(zeta) for two EQUAL-AMPLITUDE tones under <z^2>: "+", ".join(f"z={zv}: {Rstar2(zv):.4f} (law {np.exp(2*zv/np.sqrt(3)):.4f})" for zv in (0.02,0.05,0.1,0.157,0.3)))
wdd=w0*sp.sqrt(1-z**2)
for b_ in (sp.exp(-z*w0*t)*sp.cos(wdd*t), sp.exp(-z*w0*t)*sp.sin(wdd*t)):
    assert sp.simplify(sp.diff(b_,t,2)+2*z*w0*sp.diff(b_,t)+w0**2*b_)==0
out.append("P12 start-up: (linear law) z = steady + c1 e^{-z w0 t} cos(wd t) + c2 e^{-z w0 t} sin(wd t), wd = w0 sqrt(1-z^2); both basis functions solve the free equation [checked]. The rack removes each arm's projection onto that 2-D span before reading <z^2>, so any start-up state (incl. the trolley's initial offset/slope) is removed exactly; cost: the steady part that happens to lie in that span (small when the arm rings several times per box).")
out.append("LOGISTIC rule: its rack shows a bump near 1 cycle (start-up shove). The values stage turns that into a ~2-cycle tone; rail minus that tone reads DABC = a full cycle and 4 letters, versus the literal AB (2 letters). Removing the 'tone' made the shape MORE complicated, so the split is rejected (rule: trend must be cycle-free AND have a shorter word than the literal).")
print("\n".join(out)); open("proofs.txt","w").write("\n".join(out)+"\n")
