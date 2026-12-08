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

A toroidal field \(a_T(r)\boldsymbol n\times B\boldsymbol n\) can be added
without changing continuity, but its transfer cross terms with the
poloidal/radial field have **not** yet been derived or tested. Transfers of
the combined flow are not generally the sum of those of the separate flows.
The [older pure radial test](../tests/test_harmonic_manufactured_transfer.py)
is retained as a separate manufactured operator check; its prescribed
radial flow alone generally does not satisfy anelastic continuity.

## What is checked

The horizontal harmonic tests use calculation degrees 8, 12 and 16, two
filter widths and both \(G=H\) and \(G=H*H\). These degrees are selected
numerical settings, not analytically derived physical degrees: the input
flows have degrees two and one, respectively. All selected settings are
compared with the same continuum formulas; this is not a measurement of
monotonic harmonic convergence.

The 3D harmonic tests use those three degrees and demonstrate
second-order convergence under vertical-stencil halving for total,
vertical-normal and mixed transfer. FFT and pairwise tests demonstrate
refinement at a selected point per case, not global convergence. The
[spherical SymPy checks](../tests/test_symbolic_spherical_analytic.py)
independently verify the relevant angular projections, moments and
continuity identities; the [Cartesian checks](../tests/test_symbolic_cartesian_analytic.py)
cover existing affine fields. Not every older analytic test has yet been
covered symbolically. These manufactured checks do not establish convergence
for arbitrary real fields, vertical sampling, kernels or boundaries.
