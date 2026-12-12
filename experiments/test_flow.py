from sympy import *

t, r, zeta = symbols('t r zeta', positive=True)
x, eps     = symbols('x epsilon')
z          = symbols('z')                       # coordinate at time r

mu = Function('mu_theta'); sg = Function('sigma_theta')

zt = t*eps + (1-t)*x
m, s   = mu(zt,t,r), sg(zt,t,r)
m_r, s_r = diff(m,r), diff(s,r)

# derivatives w.r.t. z_t via chain rule d/dz_t = (1/t) d/deps
m_z  = diff(m, eps)/t
s_z  = diff(s, eps)/t
m_rz = diff(m_z, r)
s_rz = diff(s_z, r)

S  = (t-r)/t*s
M  = r/t*zt + (t-r)/t*m
Sr, Mr = diff(S,r), diff(M,r)

u  = (zt - m - zeta*s)/t
Vr = u - (t-r)*diff(u,r)

# log-density as function of the coordinate z at time r
logp_z = -log(sqrt(2*pi)*S) - (z-M)**2/(2*S**2)

A = (-diff(logp_z, r)
     - Vr*diff(logp_z, z)
     - diff(Vr, eps) - diff(Vr, x))             # divergence
A = A.subs(z, r*eps + (1-r)*x).expand()

# compact meaningful form
w  = (x - m)/s
c  = s_r/s - 1/(t-r)
k0 = (1 - m_z + (t-r)*m_rz)/t
k1 = (s_z - (t-r)*s_rz)/t

A_compact = c*(1 - w**2) - k0 + zeta*(c*w + k1)

print(simplify(A - A_compact) == 0)              # True
