# Analytic spherical transfer tests

These are manufactured continuum references for the local LES and increment
transfer diagnostics. They are distinct diagnostics: the increment expressions
below are not obtained by assuming equality with LES. Positive or negative
transfer follows the sign convention in the tests.

Let latitude and longitude be \(\phi,\lambda\), \(R\) the sphere radius,
\(\mu=z=\sin\phi\), \(x=\cos\phi\cos\lambda\) and
\(y=\cos\phi\sin\lambda\). Write \(h_\ell\) for the normalized spherical
harmonic response of the LES filter \(H\), and \(g_\ell\) for that of the
increment filter \(G\). For \(G=H*H\), \(g_\ell=h_\ell^2\); for \(G=H\),
\(g_\ell=h_\ell\). The expressions are algebraic in these responses. The
tests evaluate the compact-mollifier responses by independent one-dimensional
numerical quadrature, not by a closed-form integral.

## Horizontal flows

The [horizontal tests](../tests/test_spherical_analytic_transfer.py) use
deep spherical geometry, Boussinesq density, no radial velocity, and the
same horizontal velocity on each level of the stencil.

### Degree-two toroidal flow

For amplitude \(A\), the east, north and radial velocities are
\[
u_E=-A\cos(2\phi)\cos\lambda,\qquad
u_N=-A\sin\phi\sin\lambda,\qquad w=0.
\]
With \(F=y(x^2-z^2)\), the exact transfers are
\[
\Pi_{\rm inc}=\frac{A^3}{2R}F
\left(\frac{5g_2+2g_4}{7}-g_3\right),\qquad
\Pi_{\rm LES}=-\frac{A^3h_2}{R}F
\left(\frac{3h_2+4h_4}{7}-h_2^2\right).
\]
The increment isotropic and deviatoric horizontal components each equal
half the total; the vertical-normal and mixed components vanish.

### Degree-one poloidal flow

For \(\boldsymbol u_h=A\nabla_S\mu\), where \(\nabla_S\) is the
unit-sphere gradient,
\[
u_E=0,\qquad u_N=A\cos\phi,\qquad w=0.
\]
With \(P_2(\mu)=(3\mu^2-1)/2\),
\[
\Pi_{\rm inc}=\frac{A^3\mu}{R}
\left[\frac75g_1-2g_2+\frac35g_3
+\mu^2(-g_1+2g_2-g_3)\right],
\]
\[
\Pi_{\rm LES}=\frac{A^3h_1\mu}{R}
\left[\frac23(1-h_2P_2(\mu))-h_1^2(1-\mu^2)\right].
\]
The vertical-normal and mixed components vanish for both diagnostics.

## Continuity-compatible vertical flow

Let \(r\) be radius, \(R_0\) the lower boundary and \(\rho(r)>0\) the
reference density. A horizontally irrotational poloidal flow and its
continuity-compatible radial velocity are
\[
\boldsymbol u_h=a(r)\nabla_S\mu,\qquad
w=b(r)\mu,\qquad
b(r)=\frac{2}{r^2\rho(r)}
\int_{R_0}^{r}s\rho(s)a(s)\,ds.
\]
They satisfy \(\nabla\cdot(\rho\boldsymbol u)=0\) in deep spherical
geometry and \(w(R_0)=0\). The
[anelastic tests](../tests/test_spherical_anelastic_analytic.py) use a
sinusoidal horizontal amplitude, constant, positive linear and exponential
density profiles, a fixed angular filter width, and numerical quadrature for
the radial integral. The implied \(b(r)\) differs for each density profile.
Horizontal irrotationality does not imply full three-dimensional
irrotationality.

The continuum increment total can be written using
\[
c=a'+(b-a)/r,\qquad
b'=2a/r-(2/r+\rho'/\rho)b,
\]
\[
M_1=g_1\mu,\quad M_2=(1+2g_2P_2(\mu))/3,\quad
M_3=(3g_1\mu+2g_3P_3(\mu))/5,\quad
C=\mu(1+2g_2)/3,
\]
where \(P_3(\mu)=(5\mu^3-3\mu)/2\), and
\[
\begin{aligned}
E_1&=(2-\mu^2)M_1-2C-M_3+2\mu M_2,\\
E_2&=M_3-2\mu M_2+\mu^2M_1,\\
E_3&=M_1-\mu-M_3+2\mu M_2-C+\mu g_1-\mu^2M_1.
\end{aligned}
\]
Then
\[
\Pi_{\rm inc}=-\frac12
\left[\frac{a^2(b-a)}rE_1+b^2b'E_2+abcE_3\right].
\]
For the separately tested vertical-normal and mixed increment components,
define
\[
\begin{aligned}
S_2&=M_2-2\mu M_1+\mu^2,\\
S_3&=M_3-3\mu M_2+3\mu^2M_1-\mu^3,\\
Q&=2-2g_1-S_2,\qquad F=E_1-\mu Q,\\
X&=C-\mu g_1-\mu(M_2-\mu M_1)-(1-\mu^2)(M_1-\mu).
\end{aligned}
\]
The vertical-normal and mixed terms are
\[
\Pi_{\rm inc,normal}=-\frac{b^2}{4}
\left[\left(3b'+(2/r+\rho'/\rho)b\right)S_3
+(3b'+(\rho'/\rho)b)\mu S_2\right],
\]
\[
\begin{aligned}
\Pi_{\rm inc,mixed}=-\frac14[&
-2ab^2E_2/r+2b^3\mu S_2/r-2a^2bX/r+2ab^2E_3/r\\
&+(b'a^2+2baa')F+b'\mu a^2Q+2aba'X
+2ba^2F/r+(\rho'/\rho)ba^2(F+\mu Q)].
\end{aligned}
\]
The LES total, with \(\alpha=(1-h_2)/3\) and
\(\beta=h_2-h_1^2\), is
\[
\Pi_{\rm LES}=-h_1\mu
\left[\frac{a^2(b-a)}r(2\alpha+\beta(1-\mu^2))
+ab\beta(1-\mu^2)c+b^2(\alpha+\beta\mu^2)b'\right].
\]
Its final two terms are the mixed and vertical-normal components,
respectively, including the common \(-h_1\mu\) factor.

The [older pure radial test](../tests/test_harmonic_manufactured_transfer.py)
is retained as a separate manufactured operator check; its prescribed
radial flow alone generally does not satisfy anelastic continuity.

## Full combined flow and its cross terms

Take two orthogonal unit vectors \(\boldsymbol e,\boldsymbol p\), let
\(B=\boldsymbol e\boldsymbol p^T+\boldsymbol p\boldsymbol e^T\),
\(\mu=\boldsymbol e\cdot\boldsymbol n\), and set
\[
\boldsymbol u=\underbrace{t(r)\,\boldsymbol n\times B\boldsymbol n}_{\boldsymbol T}
+\underbrace{a(r)(I-\boldsymbol n\boldsymbol n^T)\boldsymbol e
+b(r)\mu\boldsymbol n}_{\boldsymbol P}.
\]
Here \(b\) is the continuity-compatible radial amplitude above; \(t\) is
arbitrary. For \(\boldsymbol e=\boldsymbol e_z\) and
\(\boldsymbol p=\boldsymbol e_x\), the toroidal components are exactly
those in the horizontal section. In particular, adding this toroidal field
does not change reference-mass continuity. The radial function \(b\) here
is **not** the independently prescribed old radial-only test.

The following finite polynomial formula is an exact analytic expression for
the **full** continuum transfer, including every cross term. It avoids an
impractically long coordinate expansion and holds at any origin. For a
rotation \(Q\), write \(B_Q=QBQ^T\), \(\boldsymbol e_Q=Q\boldsymbol e\),
and evaluate \(\boldsymbol T_Q,\boldsymbol P_Q\) at the origin with those
rotated parameters. Let \(D_n\) denote differentiation in the Cartesian
components of \(\boldsymbol n\), holding \(r\) fixed, and put
\[
E_{T,Q}=\operatorname{sym}\!\left[
 \frac{D_n\boldsymbol T_Q}{r}(I-\boldsymbol n\boldsymbol n^T)
 +(\partial_r\boldsymbol T_Q)\boldsymbol n^T\right],
\quad
E_{P,Q}=\operatorname{sym}\!\left[
 \frac{D_n\boldsymbol P_Q}{r}(I-\boldsymbol n\boldsymbol n^T)
 +(\partial_r\boldsymbol P_Q)\boldsymbol n^T\right].
\]
The radial derivatives use \(t',a'\) and
\(b'=2a/r-(2/r+\rho'/\rho)b\). Let
\(\delta T=\boldsymbol T_Q-\boldsymbol T_I\) and
\(\delta P=\boldsymbol P_Q-\boldsymbol P_I\). Then
\[
\boxed{\Pi_{\rm inc}=-\frac12\mathcal F_G\!\left[
(\delta T+\delta P)^T(E_{T,Q}+E_{P,Q})(\delta T+\delta P)\right].}
\]
The increment cross term, i.e. full minus each separate-flow transfer, is
\[
\boxed{\Pi_{{\rm inc},\times}=-\frac12\mathcal F_G\!\left[
\delta T^TE_{P,Q}\delta T+2\delta T^TE_{T,Q}\delta P
+\delta P^TE_{T,Q}\delta P+2\delta T^TE_{P,Q}\delta P\right].}
\]
For LES put \(\bar T=\mathcal F_H(\boldsymbol T_Q)\),
\(\bar P=\mathcal F_H(\boldsymbol P_Q)\),
\(\bar E_T=\mathcal F_H(E_{T,Q})\) and similarly for \(P\), and define
\[
\begin{aligned}
\tau_T&=\mathcal F_H(T_QT_Q^T)-\bar T\bar T^T,\\
\tau_P&=\mathcal F_H(P_QP_Q^T)-\bar P\bar P^T,\\
\tau_\times&=\mathcal F_H(T_QP_Q^T+P_QT_Q^T)
              -\bar T\bar P^T-\bar P\bar T^T.
\end{aligned}
\]
With \(A:B=\operatorname{tr}(A^TB)\), the full and cross transfers are
\[
\boxed{\Pi_{\rm LES}=-(\tau_T+\tau_P+\tau_\times):
(\bar E_T+\bar E_P),\qquad
\Pi_{{\rm LES},\times}=-(\tau_T:\bar E_P+\tau_P:\bar E_T+
\tau_\times:(\bar E_T+\bar E_P)).}
\]
These are not merely formal filter integrals: for these polynomial fields
\(\mathcal F_K\) is the following **finite exact sum**. Represent \(Q\) by
a unit quaternion \(q=(q_0,q_1,q_2,q_3)\), and let
\(P(q)=\sum_{\alpha}p_\alpha q_0^{\alpha_0}\cdots q_3^{\alpha_3}\).
For \(k_\ell\) equal to \(h_\ell\) or \(g_\ell\), respectively,
\[
\mathcal F_K(P)=\sum_{\ell=0}^{6}(2\ell+1)k_\ell
\sum_\alpha p_\alpha\sum_{j=0}^{\ell}
(-1)^j\binom{2\ell-j}{j}2^{2\ell-2j}
M(\alpha_0+2\ell-2j,\alpha_1,\alpha_2,\alpha_3),
\]
where \(M(\gamma)=0\) if any exponent is odd, and otherwise
\[
M(\gamma)=\frac{\prod_{i=0}^3(1/2)_{\gamma_i/2}}
{(2)_{\sum_i\gamma_i/2}}.
\]
\((x)_n\) denotes the rising factorial. The character polynomial in the
sum is \(U_{2\ell}(q_0)\), and the degree-six limit covers all cubic
products of the degree-one and degree-two input fields. Thus the formulas
specify the coefficients algebraically in the normalized filter responses;
only the responses and the density-dependent radial amplitude need numerical
quadrature for the test kernel and profiles.

### Increment components of the combined flow

The following finite-moment formulas also specify each increment component,
including all toroidal--poloidal/radial cross terms. At an origin
\(\boldsymbol n\), write \(P=I-\boldsymbol n\boldsymbol n^T\),
\(\boldsymbol U=\boldsymbol T_Q+\boldsymbol P_Q\),
\(\boldsymbol U_0=\boldsymbol T_I+\boldsymbol P_I\),
\(w=\boldsymbol n\cdot\boldsymbol U\),
\(w_0=\boldsymbol n\cdot\boldsymbol U_0\),
\(d=w-w_0\), \(\boldsymbol h=P(\boldsymbol U-\boldsymbol U_0)\),
\(q=\boldsymbol h\cdot\boldsymbol h\), and
\(A=D_{\boldsymbol n}\boldsymbol U\,P/r+
(\partial_r\boldsymbol U)\boldsymbol n^T\).
Define \(w_r=\boldsymbol n^TA\boldsymbol n\),
\(L=\rho'/\rho\),
\(D=-Lw-w_r-2d/r\), and
\(J=\boldsymbol n^TA\boldsymbol h+
\boldsymbol h\cdot P\boldsymbol U/r\).
The expression for \(D\) uses the anelastic continuity of the rotated
field. The component integrands are
\[
\begin{aligned}
I&=-\tfrac14(Dq/2+\boldsymbol h^TA\boldsymbol h-dq/r),\\
N&=-\tfrac14d^2(3w_r+2d/r+Lw),\\
M&=-\tfrac14\{Dd^2+2dJ-2d\,\boldsymbol h\cdot P\boldsymbol U_0/r
 +w_rq+2d\,\boldsymbol h^TA\boldsymbol n+(2d/r+Lw)q\}.
\end{aligned}
\]
The increment isotropic and deviatoric horizontal components are each
\(\mathcal F_G(I)\); the vertical-normal and mixed components are
\(\mathcal F_G(N)\) and \(\mathcal F_G(M)\).
The finite quaternion-moment sum above evaluates each expression exactly in
terms of the filter responses. Its component cross term is the full
expression minus its values with \(T=0\) and \(P=0\).
SymPy verifies the integrand identity
\(2I+N+M=-\delta\boldsymbol U^TA\delta\boldsymbol U/2\) for a general
anelastic local gradient. This is a symbolic identity check, not a fully
expanded symbolic evaluation of every component cross term.

[spherical_combined_reference.py](../tests/spherical_combined_reference.py)
implements these exact quaternion moments in SymPy, independently of the
filter backends. [test_spherical_combined_analytic.py](../tests/test_spherical_combined_analytic.py)
checks the pure-flow limits, nonzero cross terms and full totals against
harmonic calculations with vertical refinement for all three densities,
including each LES component and its cross term at a selected point.
FFT and pairwise totals and both diagnostics' components also refine toward the reference
at a selected point for each density; a second non-axisymmetric point is
checked with the harmonic backend.

The independent [SO(3) cubature reference](../tests/spherical_combined_group_quadrature.py)
evaluates the continuum increment and LES totals and all their components globally.
Its finite quaternion cubature exactly integrates the required polynomial
moments in exact arithmetic; kernel responses and radial amplitudes still use
numerical one-dimensional quadrature.
It agrees with the symbolic reference at two non-axisymmetric origins
(the second for exponential density).
[Global tests](../tests/test_spherical_combined_global.py) demonstrate
harmonic vertical-stencil refinement and FFT angular-grid refinement at
common nodes for all three densities. The increment components also recover
the separate poloidal closed expressions and their cross terms converge
under harmonic refinement at a selected origin.
Pairwise validation remains pointwise.

## What is checked

The horizontal harmonic tests use calculation degrees 8, 12 and 16, two
filter widths and both \(G=H\) and \(G=H*H\). These degrees are selected
numerical settings, not analytically derived physical degrees: the input
flows have degrees two and one, respectively. All selected settings are
compared with the same continuum formulas; this is not a measurement of
monotonic harmonic convergence.

The 3D harmonic tests use those three degrees and demonstrate
second-order convergence under vertical-stencil halving for total,
vertical-normal and mixed transfer. For the pure vertical flow FFT and pairwise tests demonstrate
refinement at a selected point per case, not global convergence. The
[spherical SymPy checks](../tests/test_symbolic_spherical_analytic.py)
independently verify angular projections, moments, older radial and
tensor-divergence references and continuity identities; the
[Cartesian checks](../tests/test_symbolic_cartesian_analytic.py) cover affine
and sinusoidal anelastic fields. These manufactured checks do not establish convergence
for arbitrary real fields, vertical sampling, kernels or boundaries.

## Matched shell-budget reference

The [analytic budget checks](../tests/test_spherical_analytic_budget.py)
apply the experimental matched identity to the continuity-compatible
poloidal/radial field above. The continuous pressure is defined independently
by \(dp/dr=-\rho\) with unit gravity; each vertical stencil samples the
continuous velocity, density and pressure at genuinely different heights.
The identity is \(D_G-\Pi_H=\operatorname{div}_\rho\boldsymbol B+
\mathrm{endpoint}+\mathrm{continuity}\); the continuum continuity term
vanishes for this field.

An independent [symbolic reference](../tests/spherical_analytic_budget_reference.py)
constructs the matched transport flux \(\boldsymbol B=f(r,\mu)\boldsymbol e+
g(r,\mu)\boldsymbol n\) using first-, second- and third-degree moments of the
rotated poloidal axis. It evaluates its horizontal and radial divergences as
\[
\operatorname{div}_h\boldsymbol B=
\frac{(1-\mu^2)f_\mu-2\mu f}{r},\qquad
\operatorname{div}_{\rho,r}\boldsymbol B=
\mu f_r+g_r+\left(\frac2r+\frac{\rho'}{\rho}\right)(\mu f+g).
\]
The endpoint is derived from the continuum advective acceleration. SymPy
verifies that these expressions and the independent analytic increment and
LES transfers satisfy the matched identity for general amplitudes and
density gradients, subject to anelastic continuity and \(g_\ell=h_\ell^2\).
In the numerical checks the continuum continuity correction is zero; the
nonzero discrete correction and defect converge toward zero.

For constant, linear and exponential density, the full-map transfer,
radial-divergence, endpoint, continuity-correction and residual errors
decrease approximately quadratically as the height step is halved. The
horizontal-divergence error is already at the angular-quadrature floor.
For the combined toroidal/poloidal/radial field, an independent
[finite SO(3) cubature reference](../tests/spherical_combined_budget_reference.py)
evaluates each continuum budget term globally. It differentiates the
manufactured velocity and the following flux by the product rule before
group integration, without using the harmonic budget implementation:
\[
\boldsymbol B=H(\boldsymbol u\boldsymbol u^T)\,H\boldsymbol u
-\frac12|H\boldsymbol u|^2H\boldsymbol u
-\frac12\left[G(e\boldsymbol u)+e\boldsymbol u\right]
+\frac14\boldsymbol u\,G(|\delta\boldsymbol u|^2),
\qquad e=|\boldsymbol u|^2/2.
\]
With \(J_B=\nabla\boldsymbol B\), its horizontal and radial divergences are
\[
\operatorname{div}_h\boldsymbol B=
\operatorname{tr}(J_B)-\boldsymbol n^TJ_B\boldsymbol n
-2\boldsymbol B\cdot\boldsymbol n/r,\quad
\operatorname{div}_{\rho,r}\boldsymbol B=
\boldsymbol n^TJ_B\boldsymbol n+(2/r+\rho'/\rho)\boldsymbol B\cdot\boldsymbol n.
\]
The endpoint is evaluated independently from filtered continuum advective
acceleration; the continuity correction vanishes analytically.
The same polynomial-exact quaternion cubature and numerical
one-dimensional response/amplitude quadrature described above are used.
The reference recovers the separately derived poloidal terms for all three
density profiles and satisfies the continuum identity at two origins.
Full-map horizontal and radial divergence, endpoint, continuity correction
and transfer comparisons converge under vertical refinement; horizontal
divergence is already at an angular-quadrature floor. At one origin the
individual nonzero cross terms in both divergences and the endpoint also
converge under refinement.
These are floating-point cubature references, not expanded symbolic
combined-budget formulas, and they do not establish convergence on real
atmospheric levels.
