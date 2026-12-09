# Option B: exponential fitting for the 1D continuous knock-in march

Date 2026-12-09. Code: main `12cc0f64`. The prototype was run by the main session on that code (see Provenance).

## Summary

Exponential fitting, in each of the forms tried, does not reduce the error that matters on the low-vol,
high-carry cells.

- **Interface row only (`A_row`).** The price barely moves. 2Y down σ 2 % q 30 %, standard profile: −0.383 →
  −0.378. On the σ 1 % cell it is slightly worse. This is because there is no barrier layer for it to capture
  (section 1).
- **Interface row plus 4 neighbour rows (`A_band`).** It cuts the σ 2 % q 30 % error by about a third at every
  profile (standard −0.383 → −0.251). It makes the three other hard cells worse at every profile, and the σ 1 % cell
  worse at standard and high. That pattern looks like one error cancelling another, not a cure.
- **Every row with Péclet number above 1 (`B_pe`), or every row (`C_all`).** Wherever rows are fitted, the error
  becomes 5 to 80 times larger, and over 1000 times larger in one case where `main` is tiny (2Y down σ 1 % q 30 %,
  high: +2.60 vs −4.3e-4). In the down cells it also changes sign. Standard: +4.18 vs −0.383. High: +1.72 vs −0.114.
  - `B_pe` is bitwise equal to `main` wherever it fits no row, which includes every ordinary-market control.
  - `C_all` moves the controls by up to 4e-3.

**Recommendation.** Do not adopt B. If the barrier-row form is ever kept as a later option, keep it on paper only,
for the regime where the drift points away from the barrier, which none of the cells here tested. The measured
error is dispersion of transported features across the whole domain. Neither fitting nor barrier-local refinement
(option A) targets that (section 7).

---

## 1. What kind of error this is

**The main session's measurements** (main `12cc0f64`, per 100 notional vs QUAD V2; scripts
`where_error.py` and `space_time_split.py` here). Cell: 2Y down σ 2 % q 30 %.

- **Refining near the barrier** (standard profile, base error −0.383):

  | window refined | step h | error |
  |---|---|---|
  | 0..5δ | δ/2 | −0.375 |
  | 0..0.02 | δ/2 | −0.363 |
  | 0..0.2 | 1e-3 | −0.214 |
  | 0.2..1.0 (far from the barrier) | 1e-3 | −0.171 |

  Resolving the barrier layer moves about 2 % of the error.
- **Space against time.**
  - At 400 points: −0.383 / −0.383 / −0.382 at 4 / 16 / 64 steps per day.
  - At 1600 points: −0.028 at all three.

  The error is spatial, domain-wide and second order.

**The physics agrees.** In every hard cell the drift points *toward* the barrier:

- down KI at 60 with q = +30 %: μ = r − q − σ²/2 ≈ −0.28;
- reverse KI at 140 with q = −26 %: μ ≈ +0.28.

The backward equation is V_τ = D V_xx + μ V_x − r V, and it carries values along the drift. A barrier the drift
points at is therefore the side information flows in from, and an inflow Dirichlet boundary has no exponential
layer. The steady solutions 1 and exp(|μ|(x − b)/D) grow away from b, so a bounded solution that vanishes at b is
smooth there. A layer of width D/|μ| = σ²/(2|μ|) exists only when the drift points *away* from the barrier.

**What the cells really have is transport that dominates diffusion.** Over the 2Y note the payoff's kinks and jumps
travel |μ|T ≈ 0.56 in log space, about 190 standard cells. They spread by only σ√T ≈ 0.028, about 9 cells. The
cell Péclet number Pe = |μ|h/(2D) is 2–20 on the standard and fast meshes (measured; section 6).

## 2. The method

**The general row.** At a node with spacings h₋, h₊:

    L_h V_i = l (V_{i−1} − V_i) + u (V_{i+1} − V_i) − r V_i,    c = −(l + u) − r

**Today's row is central** (`core/components.py::scalar_stencil`):

- l = (2D − μh₊)/(h₋(h₋+h₊))
- u = (2D + μh₋)/(h₊(h₋+h₊))

It is an M-matrix only while Pe ≤ 1. Zero-diffusion sets (σ_step = 0 exactly) are switched to first-order upwind;
no other rows are.

**The fitted row.** It is exact on the null space {1, e^{−kx}} of D V'' + μ V', with k = μ/D, and exact on x:

    l (e^{k h₋} − 1) + u (e^{−k h₊} − 1) = 0,    u h₊ − l h₋ = μ
    l = μ B / (A h₊ − B h₋),   u = μ A / (A h₊ − B h₋),   A = e^{k h₋} − 1,  B = 1 − e^{−k h₊}

On a uniform mesh this is exactly the classical fitting factor. D is replaced by ρ = (μh/2) coth(μh/(2D)), so
l = ρ/h² − μ/(2h) and u = ρ/h² + μ/(2h). The non-uniform form is the Il'in–Allen–Southwell scheme on unequal
spacing. Scharfetter–Gummel is the same construction in flux form.

**How the prototype evaluates it.**

- For |kh| ≤ 1 it uses forms without cancellation, with φ(z) = (e^z−1−z)/z² and ψ(z) = (e^z−1)/z:

      l = D ψ(−kh₊) / (h₋ (h₋φ(kh₋) + h₊φ(−kh₊))),   u = D ψ(kh₋) / (h₊ (…))

- For |kh| > 1 it uses a ratio form that cannot overflow.
- Its self-test passed in the run. It checks:
  - the uniform-mesh coth identity, to 1e-11;
  - on 2000 random non-uniform cases: exactness on x and on e^{−kx}, and l, u ≥ 0;
  - that the row tends to the central row as Pe → 0.

**Properties.**

- **Monotone at any Pe.** Both l and u are positive at every Pe, so the operator is an M-matrix with no spurious
  oscillations. It tends to first-order upwind as Pe → ∞ and to the central row as Pe → 0.
- **Uniform first order, second order only once resolved.**
  - The nodal error is O(h) uniformly in the perturbation parameter, for the steady 1D two-point problem
    (Il'in 1969; Kellogg & Tsan 1978).
  - For fixed D, ρ = D(1 + Pe²/3 + …), so the scheme is second order only once h ≪ D/|μ|.
  - In the unresolved regime it is upwinding with extra diffusion ρ − D.
- **Exact for a steady layer, not for a moving front.** It is exact only for the steady homogeneous problem. A
  moving sharp feature gets smeared by ρ − D, which is what the measurements in section 6 show.
- **Uniform meshes fail for parabolic layers.** No fitted-operator scheme on a uniform mesh converges uniformly
  for problems with parabolic layers. Layer-adapted (Shishkin) meshes are the standard answer, and they are the
  literature's analogue of option A (Shishkin; Miller, O'Riordan & Shishkin 1996; *not re-checked against the
  book*).

**Time stepping.** Fitting makes the spatial operator an M-matrix. Crank–Nicolson still needs
1 + (1−θ)Δt c_ii ≥ 0 for positivity, that is Δt ≤ 2/|c_ii|.

- **Interior fitted rows** at large Pe: |c_ii| ≈ |μ|/h. The bound is Δt ≤ 2h/|μ| ≈ 0.02, which holds at 4 steps
  per day.
- **The interface row:** |c₂| ≈ |μ|/a. Positivity is lost once a < |μ|Δt/2 (≈ 1.4e-4 at 4 steps per day).
  - This is true of today's central row too, and fitting does not change it.
  - The local remedies are θ = 1 on that row, or Rannacher-type implicit sub-steps. The march already takes
    implicit full steps: 1 at the terminal and 2 per event for continuous-KI products.
  - The measured error does not move with Δt (section 1), so this is not today's error.
- **Duffy's argument.** CN's lack of monotonicity causes oscillations in pricing, and exponentially fitted, fully
  implicit schemes cure them (Duffy 2004, 2006).
- **The standard alternative** keeps CN with an implicit start (Rannacher 1984). Giles & Carter (2006) analyse why
  this restores second-order convergence of the Greeks. See also Pooley, Vetzal & Forsyth (2003).

**Sources.**

Checked (bibliographic details confirmed by search, abstracts only):

- Il'in, A. M. (1969). Differencing scheme for a differential equation with a small parameter affecting the highest
  derivative. *Mat. Zametki* 6(2), 237–248; *Math. Notes* 6, 596–602.
- Kellogg, R. B. & Tsan, A. (1978). Analysis of some difference approximations for a singular perturbation problem
  without turning points. *Math. Comp.* 32(144), 1025–1039.
- Duffy, D. J. (2004). A critique of the Crank Nicolson scheme: strengths and weaknesses for financial instrument
  pricing. *Wilmott Magazine*. Only a hosted copy was found; the issue and pages are unconfirmed.
- Giles, M. B. & Carter, R. (2006). Convergence analysis of Crank-Nicolson and Rannacher time-marching. *J. Comput.
  Finance* 9(4), 89–112.
- Wang, J. & Forsyth, P. A. (2008). Maximal use of central differencing for Hamilton–Jacobi–Bellman PDEs in
  finance. *SIAM J. Numer. Anal.* 46(3), 1580–1601.
- Zvan, R., Forsyth, P. A. & Vetzal, K. R. (1998). Robust numerical methods for PDE models of Asian options.
  *J. Comput. Finance* 1(2), 39–78.

From memory, not checked:

- Allen, D. N. de G. & Southwell, R. V. (1955). *Q. J. Mech. Appl. Math.* 8, 129–145.
- Scharfetter, D. L. & Gummel, H. K. (1969). *IEEE Trans. Electron Devices* 16, 64–77.
- Rannacher, R. (1984). *Numer. Math.* 43, 309–327.
- Pooley, D. M., Vetzal, K. R. & Forsyth, P. A. (2003). *J. Comput. Finance* 6(4).
- Miller, J. J. H., O'Riordan, E. & Shishkin, G. I. (1996). *Fitted Numerical Methods for Singular Perturbation
  Problems.* World Scientific.
- Roos, H.-G., Stynes, M. & Tobiska, L. (2008). *Robust Numerical Methods for Singularly Perturbed Differential
  Equations*, 2nd ed. Springer.
- Duffy, D. J. (2006). *Finite Difference Methods in Financial Engineering.* Wiley.
- Douglas, J. & Russell, T. F. (1982). *SIAM J. Numer. Anal.* 19, 871–885.

## 3. The fitted Shortley–Weller interface row

`KnockInInterface.row` builds the row at the first live node g. On the barrier side the neighbour is the barrier
itself, at log distance a, carrying V₁(b). On the far side the neighbour is the node at distance h. The row takes
μ, D and r from the node's own central stencil. Write k = μ/D and Δ for the shared denominator.

**Down barrier** (h₋ = a, h₊ = h):

    Δ  = h (e^{ka} − 1) − a (1 − e^{−kh})
    l₂ = μ (1 − e^{−kh}) / Δ         ← multiplies V₁(b)
    u₂ = μ (e^{ka} − 1) / Δ          ← multiplies V₀(x_{g+1})
    c₂ = −(l₂ + u₂) − r

**Reverse barrier** (h₋ = h, h₊ = a):

    Δ  = a (e^{kh} − 1) − h (1 − e^{−ka})
    l₂ = μ (1 − e^{−ka}) / Δ         ← multiplies V₀(x_{g−1})
    u₂ = μ (e^{kh} − 1) / Δ          ← multiplies V₁(b)
    c₂ = −(l₂ + u₂) − r

**Limits:**

- As |k| max(a, h) → 0 the row tends to today's central Shortley–Weller row.
- Drift toward the barrier with |k|h ≫ 1, as in all the hard cells here: the barrier coefficient tends to |μ|/a
  and the far one to 0. The row is upwind from the inflow side.
- Drift away from the barrier: the barrier coefficient behaves like e^{−|k|a}. The row reproduces the exact layer
  profile inside the first cell. That is the only regime where this row has something to capture, and it was not
  tested here.

## 4. The three variants and what each touches

| | (a) interface row (± live neighbours) | (b) rows with Pe > 1 | (c) every row |
|---|---|---|---|
| what changes | `KnockInInterface.row`. Neighbours: a few live-side rows of the shared stencil | the step stencil (l, c, u) where Pe > 1, and the interface row on the same rule | the whole stencil and the interface row |
| tridiagonal / backward induction | unchanged | unchanged | unchanged |
| backing D out of the stencil in `row()` | valid | **breaks**: on a fitted row `2D = l h₋(h₋+h₊) + μh₊` returns ρ, not D. The true (μ, D, r) must be passed in explicitly. The prototype does this with a side table | **breaks**, as in (b) |
| adjoint / event statistics (`interface_step_transpose`; `ki_step`, `ki_step_late`) | automatic: it calls `interface.system()` → `row()`, and plain rows use the step's own `main1/lower1/upper1` | automatic: the transposed fitted operator comes from the same `s.l/s.c/s.u` | automatic |
| numba segment kernel | no kernel change: `segment/plan.py::interface_arrays` passes `face.row(s)` as data (`ki_row`) | no kernel change: `coef_l/coef_c/coef_u` are passed as arrays | no kernel change |
| custom-operator guard (`adapters/base.py::knock_in_interface`) | not affected | fitting must live inside `CentralDifference`; a new operator factory is refused under continuous KI | same as (b) |
| ordinary markets (measured, section 6) | not bitwise; moves ≤ 2e-6 | **bitwise** in every control at every profile | not bitwise; moves up to 4e-3 |
| extra cost | a few exponentials per stencil set | one vectorised exponential pass per set | same |

The adjoint and kernel rows are from reading the code. The prototype prices only, on the default Python march.

**The prototype** (`fitting_prototype.py`) edits nothing in the repository. It replaces two class attributes in the
running process:

- **`FamilyAdapter.coefficients`** returns fitted stencil copies. A set with no fitted row keeps the very same
  arrays.
- **`KnockInInterface.row`** returns the fitted row, taking the true μ and D from the central source arrays.

The five variants:

- **`main`**: unpatched.
- **`A_row`**: the interface row only.
- **`A_band`**: the interface row plus 4 live-side neighbour rows, which also enter V₁'s solve.
- **`B_pe`**: rows with |μ| max(h₋,h₊)/(2D) > 1, and the interface row on the same rule.
- **`C_all`**: every row.

## 5. Predictions made before the run, and what the run showed

| prediction (written before the numbers) | outcome |
|---|---|
| `A_row` moves hard-cell errors by a few percent at most | **Confirmed.** −0.383 → −0.378 (1.4 %) at standard. Every other hard cell moves ≤ 7 %, except σ 1 % at standard (−0.073 → −0.090) and high (−4e-4 → −6e-4, where `main` is itself very small) |
| `B_pe`/`C_all` swap the second-order dispersive error for a first-order smearing error and lose to `main` at high and 1600 points | **Confirmed, and much worse than expected.** They lose at *every* profile where rows are fitted: +9.63 / +4.18 / +1.72 / +0.462 (`C_all`) against −1.61 / −0.383 / −0.114 / −0.028. The sign flips; prices come out too high |
| σ 5 % cell barely moves under `B_pe` | **Confirmed** at standard (+0.0308, unchanged) and high. At fast, 68 rows are fitted and the error is +1.11 against +0.209 |
| `B_pe` bitwise on the controls; `A_row`/`C_all` move the controls far below their own errors | `B_pe` **bitwise everywhere**. `A_row`: ≤ 2e-6, confirmed. `C_all`: **not** negligible; it raises the 2Y σ 20 % q 10 % error at fast from −1.0e-3 to −4.9e-3 |
| (not predicted) `A_band` | It improves the 2Y σ 2 % q 30 % cell at every profile (−0.383 → −0.251 at standard). It worsens both reverse cells and the σ 5 % cell at every profile, and σ 1 % at standard and high (−0.073 → −0.197). An inconsistent sign like this points to error cancellation, not accuracy |

**Not measured: the effective-vol reading.** An earlier draft of this report estimated that fitting at Pe ≈ 2
prices the transported region at σ_eff = σ√(ρ/D) ≈ 2.9 % instead of 2 %. That remains an unmeasured
interpretation. The run shows the *size* and *sign* of the fitting error, not that this mechanism is its cause.

## 6. Measured results

Error = PDE price − QUAD V2 (order 10, 3 cells per standard deviation), per 100 notional; r = 2 %.

- fast / standard / high are the accuracy profiles; `1600` is the standard profile with `GridConfig(points=1600)`.
- QUAD self-gap (3 vs 6 cells per sd) is ≤ 5e-12 in every cell.
- For every cell and profile, `main` re-run after all the patched runs was **bitwise identical** to the first run.
- Full tables, including Pe max and median, the interface a / h_far, and the number of rows `B_pe` fitted, are in
  `results_tables.md`. Raw values are in `results_fitting.json`; the console output is in `run.log`.

### Hard cells

| cell | profile | Pe median | main | A_row | A_band | B_pe | C_all |
|---|---|---|---|---|---|---|---|
| 2Y down σ 2 % q 30 % | fast | 3.53 | −1.61 | −1.61 | −1.42 | +9.63 | +9.63 |
| | standard | 2.14 | −0.383 | −0.378 | −0.251 | +4.18 | +4.18 |
| | high | 1.18 | −0.114 | −0.115 | −0.0889 | +1.72 | +1.72 |
| | 1600 | 0.59 | −0.0282 | −0.0281 | −0.0249 | −0.0282 ⁽¹⁾ | +0.462 |
| 2Y down σ 1 % q 30 % | fast | 13.1 | −8.09 | −8.09 | −7.45 | +11.6 | +11.6 |
| | standard | 8.21 | −0.0726 | −0.0895 | −0.197 | +5.92 | +5.92 |
| | high | 4.32 | −0.000426 | −0.000637 | −0.00821 | +2.60 | +2.60 |
| | 1600 | 2.16 | −0.0102 | −0.0102 | −0.00972 | +0.510 | +0.510 |
| 1Y reverse σ 3 % q −26 % | fast | 1.08 | −0.277 | −0.283 | −0.316 | −1.57 | −1.84 |
| | standard | 0.62 | −0.0864 | −0.0854 | −0.0957 | −0.0864 ⁽¹⁾ | −0.549 |
| | high | 0.31 | −0.0219 | −0.0220 | −0.0232 | −0.0219 ⁽¹⁾ | −0.140 |
| | 1600 | 0.16 | −0.0136 | −0.0136 | −0.0137 | −0.0136 ⁽¹⁾ | −0.0433 |
| 1Y reverse σ 2 % q −26 % | fast | 2.29 | −0.218 | −0.217 | −0.248 | −2.11 | −2.11 |
| | standard | 1.26 | −0.0632 | −0.0630 | −0.0695 | −0.524 | −0.524 |
| | high | 0.63 | −0.0157 | −0.0157 | −0.0164 | −0.0157 ⁽¹⁾ | −0.106 |
| | 1600 | 0.31 | −0.00754 | −0.00753 | −0.00762 | −0.00754 ⁽¹⁾ | −0.0279 |
| 2Y down σ 5 % q 30 % | fast | 0.66 | +0.209 | +0.208 | +0.212 | +1.11 | +1.40 |
| | standard | 0.40 | +0.0308 | +0.0308 | +0.0351 | +0.0308 | +0.281 |
| | high | 0.22 | +0.00939 | +0.00937 | +0.0105 | +0.00939 ⁽¹⁾ | +0.0859 |
| | 1600 | 0.12 | +0.00361 | +0.00358 | +0.00370 | +0.00361 ⁽¹⁾ | +0.0290 |

⁽¹⁾ `B_pe` fitted no row on this mesh (every Pe ≤ 1), so it is `main`. Exception: σ 5 % at standard fitted 25
far-field rows and still matches `main` to four digits.

`main` reproduces the coordinator's earlier figures (−1.61 / −0.383 / −0.114, −0.277 / −0.0864 / −0.0219, …).

### Ordinary controls

| cell | profile | main | A_row | A_band | B_pe | C_all |
|---|---|---|---|---|---|---|
| 2Y down σ 20 % q 0 | fast | −2.00e-3 | −2.00e-3 | −2.00e-3 | −2.00e-3 | −2.00e-3 |
| | standard | −4.59e-4 | −4.59e-4 | −4.59e-4 | −4.59e-4 | −4.59e-4 |
| | high | −1.13e-4 | −1.13e-4 | −1.13e-4 | −1.13e-4 | −1.13e-4 |
| 2Y down σ 20 % q 10 % | fast | −1.007e-3 | −1.005e-3 | −1.002e-3 | −1.007e-3 | −4.87e-3 |
| | standard | −2.492e-4 | −2.475e-4 | −2.476e-4 | −2.492e-4 | −8.97e-4 |
| | high | −6.22e-5 | −6.19e-5 | −6.20e-5 | −6.22e-5 | −2.17e-4 |
| 1Y down σ 30 % q 0 | fast | −5.751e-4 | −5.750e-4 | −5.749e-4 | −5.751e-4 | −6.96e-4 |
| | standard | −9.29e-5 | −9.28e-5 | −9.28e-5 | −9.29e-5 | −1.10e-4 |
| | high | −1.60e-5 | −1.60e-5 | −1.60e-5 | −1.60e-5 | −1.96e-5 |

Bitwise equality to `main` on the controls, at fast / standard / high / 1600:

- **`B_pe`**: True in every control, every profile.
- **`A_row`**: False everywhere, except 2Y σ 20 % q 0 at fast and 1600, where μ = 0 exactly. Largest move 1.7e-6.
- **`A_band`**: False except 2Y σ 20 % q 0 at 1600.
- **`C_all`**: False everywhere. In the μ = 0 cell the values are equal to the digits shown.

Timing was recorded in the JSON (`sec` per run) but not analysed here, so nothing is claimed about speed.

## 7. What the literature does about convection-dominated pricing PDEs, beyond fitting

The measured error is sharp features carried far across a mesh at Pe ≈ 1–10. Six approaches address that:

1. **Remove the drift.**
   - Solve in log-forward coordinates y = x + ∫μ dτ: the classical change of variables to the heat equation. There
     is then no convection term and no Péclet constraint.
   - The cost is that features fixed in spot move through the mesh: the KI barrier at b + μτ (it sweeps 0.56 over
     the 2Y note), the KO levels and the strike.
   - Two pieces already exist: the Shortley–Weller interface accepts any a, and the cell-average event projection
     accepts any level. But a would change every step, and the mesh must cover the barrier's whole path.
   - The scheme stays linear, so the adjoint statistics stay exact.
   - **Not prototyped.** This is the candidate most directly aimed at the measured mechanism.
2. **Characteristics / semi-Lagrangian** (Douglas & Russell 1982). The same idea applied per step by interpolation.
   It is linear, but adds an interpolation error.
3. **Central where positive, upwind elsewhere** (Wang & Forsyth 2008). It is monotone. In the Pe > 1 rows it behaves
   like `B_pe` at large Pe, so the measurement above argues against it here (an inference, not separately measured).
4. **Flux limiters / TVD** (Zvan, Forsyth & Vetzal 1998). Second order where the solution is smooth, with no
   oscillations. But the scheme is nonlinear: price stops being linear in the payoff, and the exact-adjoint event
   statistics would become the adjoint of a linearisation.
5. **Higher-order or compact central differences.** These cut the dispersion constant but stay non-monotone at
   Pe > 1.
6. **More points.** The error is second order: 400 → 1600 points cuts it about 14×, at about 4× the cost per solve.
   The global Péclet floor tried earlier failed, by hitting the 2000-point cap.

## 8. Option B compared with option A, and the recommendation

| | A: refinement near the barrier sized to the layer | B: exponential fitting |
|---|---|---|
| accuracy on the measured error | about 2 % (−0.383 → −0.375, main session). Wider windows (0..0.2: −0.214) are close to global refinement | `A_row`: 1.4 %. `A_band`: −34 % on one cell, worse on four. `B_pe`/`C_all`: 5–80× worse wherever rows are fitted; sign flipped on the down cells |
| ordinary markets | a different mesh, so not bitwise unless gated | `B_pe` bitwise (measured). `A_row` moves ≤ 2e-6. `C_all` moves up to 4e-3 |
| implementation | in the mesh builder; interface, adjoint and kernel untouched | `A_row`: `row()` only, everything downstream automatic. (b)/(c): inside `CentralDifference`, plus explicit (μ, D, r) for the interface |
| numba bitwise contract | untouched | untouched: rows travel as data |
| order | second order kept | first order uniformly; measured far worse than central in the transport regime |
| Greek smoothness (not measured) | a mesh that depends on the market moves nodes under σ and q bumps unless the layout is frozen | a Pe gate switches rows on and off under bumps, making kinks; `A_row` itself is analytic in μ, D, a |

**Recommendation.**

- **Do not implement B** in the (b) or (c) form. The measured errors rule it out.
- **Do not adopt `A_band`.** Its gain is confined to one cell, and its sign pattern looks like error cancellation.
- **`A_row` is cheap and harmless** (≤ 2e-6 on the controls) but buys nothing in these cells. Keep it as a
  documented later option, and revisit it only with evidence that:
  1. a cell whose drift points *away* from the barrier, with the knock-in value material at the spot, shows a
     barrier-layer error;
  2. `A_row` reduces that error at a fixed point count;
  3. `A_row` gated on Pe leaves ordinary markets bitwise.
- **Option A as specified (sized to the layer)** also does not target the measured error. The main session measured
  that it moves about 2 %.
- **For the measured error**, the next standalone demos worth running are drift removal (7.1) and a point count
  tied to the transport region, |μ|T and Pe.

## 9. What this does not show

- **No drift-away cell.** The one regime where barrier-row fitting could help was not run.
- **Flat r, q and σ only.** The prototype fits term-structure sets the same way, but no such cell was run.
- **Prices only.** No Greeks, no event statistics, no numba backend; the default Python march only, with
  `QUANTARK_PDE_MARCH_BACKEND` unset. The adjoint and kernel statements in section 4 come from reading the code.
- **No Phoenix or KO-reset products.**
- **No local θ = 1 on the interface row, and no drift-removal prototype.**
- **`A_band` was run with one band width (4 rows).** Other widths were not tried.
- **The effective-vol explanation of the `B_pe`/`C_all` error is an interpretation, not a measurement.**
- **Literature claims** come from abstracts and memory, marked as such in section 2.

## Provenance

- Code: main `12cc0f64`. Run by the main session on 2026-12-09, with
  `PYTHONPATH=.:test` from a checkout at the same code as main `12cc0f64`, Python 3.11.8 (arm64), default march
  backend. Exit 0.
- Script: `fitting_prototype.py` (runtime patches only; nothing in the repository edited).
- Outputs:
  - `results_fitting.json`: raw values, per-run Pe statistics, interface geometry, timings;
  - `results_tables.md`: full tables;
  - `run.log`: console output.
- Files read:
  - `core/knock_in_interface.py`
  - `core/backends.py`
  - `core/coefficients.py`
  - `core/components.py`
  - `core/adapters/base.py`
  - `core/statistics/adjoint.py` (`interface_step_transpose`)
  - `core/segment/plan.py` (`build_inputs`, `interface_arrays`)
  - `grid/space.py`, `grid/config.py`
- Main-session measurements cited in section 1: `where_error.py`, `space_time_split.py` (this folder; their
  output is quoted in section 1).
