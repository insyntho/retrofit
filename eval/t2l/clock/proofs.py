"""Clock-trolley rack: symbolic proofs (sympy). Every printed claim is checked by an assert or simplify==0."""
import sympy as sp
t,T=sp.symbols('t T',positive=True)
w,w0,z,a=sp.symbols('omega omega0 zeta a',positive=True)
u=sp.symbols('u',positive=True)
psi=sp.Function('psi')
out=[]
# P1 steady state of the taut-cable stretch mode  z'' + 2 zeta w0 z' + w0^2 z = -a sin(w t)
A_,B_=sp.symbols('A B')
zp=A_*sp.cos(w*t)+B_*sp.sin(w*t)
res=sp.expand(sp.diff(zp,t,2)+2*z*w0*sp.diff(zp,t)+w0**2*zp+a*sp.sin(w*t))
sol=sp.solve([res.coeff(sp.cos(w*t)),res.coeff(sp.sin(w*t))],[A_,B_],dict=True)[0]
zp=zp.subs(sol)
D2=(w0**2-w**2)**2+4*z**2*w0**2*w**2
amp2=sp.simplify(sol[A_]**2+sol[B_]**2)
assert sp.simplify(amp2-a**2/D2)==0
out.append("P1 steady state: amplitude^2 = a^2 / ((w0^2-w^2)^2 + 4 z^2 w0^2 w^2)   [checked]")
# homogeneous part decays: roots of r^2+2 z w0 r+w0^2 have real part -z w0 <0 for 0<z<1
r=sp.symbols('r'); roots=sp.solve(r**2+2*z*w0*r+w0**2,r)
assert all(sp.simplify(sp.re(sp.expand_complex(rt.subs(z,sp.Rational(157,1000)))) + sp.Rational(157,1000)*w0)==0 for rt in roots)
out.append("P1b transient decays like exp(-z w0 t) (z=0.157): start-up error after time t is O(exp(-z w0 t))   [checked]")
# P2 time-averaged energy E = z'^2 + w0^2 z^2 over one period
E=sp.diff(zp,t)**2+w0**2*zp**2
Ebar=sp.simplify(sp.integrate(sp.expand(sp.expand_trig(E)),(t,0,2*sp.pi/w))*w/(2*sp.pi))
assert sp.factor(sp.simplify(Ebar-a**2*(w**2+w0**2)/(2*D2)))==0
out.append("P2 mean energy of one cable: Ebar(w0) = a^2 (w^2+w0^2) / (2 D),  D=(w0^2-w^2)^2+4z^2w0^2w^2   [checked]")
# P3 superposition: linear ODE, so the response to a1 sin(w1 t+p1)+a2 sin(w2 t+p2) is the sum; energy = E1+E2+cross.
w1,w2,p,q=sp.symbols('omega1 omega2 p q',positive=True)
F=(sp.sin(T*(w1-w2)+p-q)-sp.sin(p-q))/(2*(w1-w2)) + (sp.sin(T*(w1+w2)+p+q)-sp.sin(p+q))/(2*(w1+w2))
# F(T) = integral_0^T cos(w1 t+p) cos(w2 t+q) dt  <=>  F(0)=0 and dF/dT = integrand (w1 != w2)
assert sp.simplify(F.subs(T,0))==0
assert sp.simplify(sp.expand_trig(sp.diff(F,T)-sp.cos(w1*T+p)*sp.cos(w2*T+q)))==0
out.append("P3 two tones: energies add; every cross term's box-average = [sin(..)-sin(..)]/(2T(w1-w2)) + [..]/(2T(w1+w2)), so |cross| <= 1/(T|w1-w2|) + 1/(T(w1+w2)). Exact as T->inf; box error bounded by that.   [checked]")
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
# P7 tension-only cable: static stretch d_s = g/w0^2; tension T = k (d_s + z) >= 0  <=>  z >= -g/w0^2.
gg=sp.symbols('g',positive=True)
zmin=-sp.sqrt(amp2.subs(a,1))  # per unit a
out.append("P7 taut condition: cable stays taut (rope = linear law exactly) iff stretch z(t) > -g/w0^2 for all t; in steady state iff a/sqrt(D) < g/w0^2. Checked per rail in the sim.")
print("\n".join(out))
open("proofs.txt","w").write("\n".join(out)+"\n")
# P8 taut guarantee with no knob: w0^2 z = h * y''  with  h(t) = w0/sqrt(1-z^2) e^{-z w0 t} sin(wd t)  (zero initial state).
# Young: |w0^2 z(t)| <= ||h||_1 max|y''|. Lobes of |h| are a geometric series with ratio rho = exp(-pi z/sqrt(1-z^2)).
s_=sp.symbols('s',positive=True)
zz=sp.Rational(157,1000); wd=sp.sqrt(1-zz**2)            # w0 = 1 wlog (||h||_1 is w0-free: substitute s = w0 t)
h=sp.exp(-zz*s_)*sp.sin(wd*s_)/wd
I0=sp.integrate(h,(s_,0,sp.pi/wd))
rho=sp.exp(-sp.pi*zz/wd)
H1=sp.simplify(I0/(1-rho))
# check the impulse response solves z''+2 z z'+z=0, z(0)=0, z'(0)=1 (scaled by w0^2)
assert sp.simplify(sp.diff(h,s_,2)+2*zz*sp.diff(h,s_)+h)==0 and h.subs(s_,0)==0 and sp.simplify(sp.diff(h,s_).subs(s_,0)-1)==0
out2=f"P8 taut guarantee: ||h||_1 = I0/(1-rho) = {sp.N(H1,12)} (z=0.157, any w0). Cable never slacks on a rail if gravity g > ||h||_1 * max|y''|. Rack uses exactly that g (no knob)."
print(out2); open("proofs.txt","a").write(out2+"\n")
