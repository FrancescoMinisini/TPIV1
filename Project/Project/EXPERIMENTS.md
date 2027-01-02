# Experiment log: improving the wavefunction

For the report, and for whoever (person or agent) continues this work. Add new entries at the
end, with date, settings, numbers with error bars, and failures too.
Units: hbar = m = omega_r = 1. C(p,-p) is quoted in units of 1e-2 l_r^4.

## State before these experiments (2026-12-28)

- **Estimator.** `MCCorrelationEstimator` has infinite variance; use `PairIntegratedEstimator`
  (`correlations.py`). Checked on 1+1, eps_b=1.97, against a deterministic quadrature of the same
  wavefunction (converged to 3e-9): rms error 0.0017, old estimator 0.0120. All 21 `corr_*` files in
  `out/` were recomputed with the new one, without retraining.
- **Comparison with Laird et al. (`papers/2023.pdf`), Figs. 4 and 5.** 1+1 agrees to 0.01-0.02.
  2+2 and 3+3 differ by 0.04-0.14 rms, many times the error bars. For 3+3, C is too high at p=0, too low at
  the paper's peak (p about 0.4 p_F), and too low near and above p_F.
- **Current ansatz** (`AGPJastrow` in `core.py`): det[phi_up G phi_down^T] * Gaussian * exp(J), with G on
  6 oscillator orbitals and J = sum over up-down pairs of 12 Gaussians of r_ij. J has no same-spin,
  one-body or many-body term.
- **Warning sign.** Local-energy variance at eps_b=1.97, r2D=-0.1: 0.006 (1+1), 4.8 (2+2), 31 (3+3). It is zero
  for an exact eigenstate.

## Experiment 1: generalising the Jastrow (started 2026-12-28)

**Hypothesis.** The AGP matrix uses only smooth orbitals, so all short-range pairing sits in J, and exp(J)
enhances *every* up-down pair. When one particle has two opposite-spin neighbours, the enhancements
multiply. This should favour clusters too much and raise the variance.

**Method.** The code is kept outside the repo on purpose for now. Each term below is added to the
current ansatz with zero coefficients, starting from the saved r2D=-0.1 parameters, so every trial starts from the same
wavefunction (checked: identical energy and variance). A control trains the unchanged ansatz equally long.
`g_k(r) = exp(-r^2/(2 w_k^2))`; coefficients and widths are both trained.

| Name | Term added | Extra parameters |
|---|---|---|
| ss | same-spin pairs: sum_{i<j} sum_k a_k g_k(r_ij), 6 widths from 0.2 to 2.5 | 12 |
| ob | one-body: sum_i [sum_k b_k g_k(r_i) - q r_i^2], 5 widths from 0.5 to 3 | 11 |
| com | up-down pair term that depends on the pair centre R_ij: sum c_kl g_k(r_ij) h_l(R_ij), 6 x 3 widths | 27 |
| tb | three-body: sum_i sum_{j != j'} sum_kl c_kl g_k(r_ij) g_l(r_ij'), j and j' of opposite spin to i, 5 widths from 0.12 to 2 | 30 |
| gem | not a Jastrow: A_ij += sum_k c_k g_k(r_ij) inside the determinant, 8 widths from 0.08 to 2 | 16 |

**Optimiser.** SR (Cholesky), diag_shift 0.01, lr 0.02, natural gradient clipped to norm 1. Without the clipping,
training all the terms at once diverged (2+2: E = 5.5 instead of 1.4; 3+3: NaN).

### Results

**1a. One term at a time** (eps_b=1.97, r2D=-0.1; 300 iterations of 10k samples, then 200k fresh samples). Lower E is
better (variational bound). Errors are one standard error; one seed per trial.

| Term | E 2+2 | var 2+2 | E 3+3 | var 3+3 |
|---|---|---|---|---|
| control | 1.432(7) | 5.9 | 4.150(16) | 33.6 |
| ob | 1.378(6) | 5.7 | 4.075(17) | 31.9 |
| com | 1.368(6) | 6.0 | 3.863(15) | 29.0 |
| ss | 1.290(5) | 4.4 | 3.636(13) | 24.0 |
| tb | 1.280(5) | 3.8 | 3.374(9) | 12.2 |
| ss+ob+com+tb | 1.246(4) | 3.3 | 3.245(8) | 10.8 |
| gem (determinant) | 1.326(6) | 7.2 | 3.278(9), still falling | 11.7 |

- Longer training of the current ansatz gains nothing: the limit is the ansatz, not the optimisation.
- The three-body term is the best single Jastrow term, as the hypothesis predicts. Same-spin is second.
- The variance is still about 11 for 3+3, so the wavefunction is still far from exact.

**1b. Combinations and C(p,-p)** (same system, warm-started from 1a, 150-400 more iterations). "J" is ss+ob+com+tb.
rms is the difference from the paper's C(p,-p) in Fig. 5 over its momentum range.

| Ansatz | E 2+2 | var | rms C | E 3+3 | var | rms C |
|---|---|---|---|---|---|---|
| saved AGP (production in `out/`) | 1.434(9) | 4.8 | 0.107 | 4.127(21) | 30.8 | 0.130 |
| gem only | 1.319(5) | 4.5 | 0.077 | 3.261(8) | 9.4 | 0.194 |
| J | 1.242(4) | 2.8 | 0.062 | 3.240(8) | 10.2 | 0.054 |
| J+gem | 1.242(5) | 4.1 | 0.065 | 3.064(6) | 5.3 | 0.063 |

- 3+3: J and gem fix partly different defects, and together gain another 0.18 in energy. 2+2: gem adds nothing to J.
- Both J and J+gem fix the momentum tail above p_F. J+gem has the peak in the right place but too high (1.96 against 1.79);
  J alone has almost no peak.
- **Energy does not rank C(p,-p):** gem alone has a good energy and the worst correlations. Always check both.
- 2+2 is still too high at p=0 (1.7 against 1.5).

**1c. Paper energies, second seed, weaker coupling.** Each run: saved AGP -> J, 300 iterations -> J+gem, 400 iterations.
Every row uses 200k fresh samples, including the saved AGP (hence small differences from `out/`).

| System | saved AGP | J | J+gem | paper |
|---|---|---|---|---|
| 2+2, eps_b=2, r2D=-0.001 | 1.299(8) | 1.136(5) | 1.118(6) | 1.091 |
| 3+3, eps_b=2, r2D=-0.001 | 3.585(20) | 2.949(10) | 2.788(10) | 2.675 |
| 2+2, eps_b=0.79, r2D=-0.1 | 3.950(4) | 3.890(3) | 3.885(3) | not given |
| 3+3, eps_b=0.79, r2D=-0.1 | 7.063(7) | 6.912(5) | 6.885(5) | not given |
| 3+3, eps_b=1.97, r2D=-0.1, seed 2 | 4.188(16) | 3.251(8) | 3.068(6) | not given |

- J+gem removes about 87% of the energy error against the paper, for both 2+2 and 3+3.
- Energies repeat with the second seed (J 3.240 -> 3.251, J+gem 3.064 -> 3.068). Both seeds start from the same saved AGP
  parameters, so they are not fully independent.
- rms C(p,-p) error at eps_b=0.79: 3+3 0.075 -> 0.025, 2+2 0.048 -> 0.018.
- **Correction to 1b:** the rms C error of 3+3 J+gem at eps_b=1.97 did NOT repeat: 0.063 with seed 1, 0.126 with seed 2
  (saved AGP: 0.130). The tail above p_F is right in both; the low-p peak is too high (1.96 and 2.12 against 1.79).

**1d. Larger-sample measurement of C** (3+3, eps_b=1.97, r2D=-0.1; 60k configurations, 13 momenta, so the rms is not
exactly comparable with 1b and 1c). Paper: 1.66 at p=0, peak 1.79.

| Ansatz | rms C error | C(p=0) | C at 0.4 p_F |
|---|---|---|---|
| saved AGP | 0.119 | 1.70(5) | 1.58(3) |
| J, seed 1 | 0.084 | 1.61(8) | 1.57(6) |
| J, seed 2 | 0.081 | 1.62(7) | 1.57(5) |
| J+gem, seed 1 | 0.067 | 1.54(7) | 1.96(7) |
| J+gem, seed 2 | 0.077 | 1.59(5) | 2.01(5) |

- The 0.126 of seed 2 in 1c was largely measurement noise at low p, and so was the 0.054 of J in 1b: single rms values
  from 20k configurations are not reliable at this coupling. Neighbouring momenta have correlated errors.
- What is robust: both J and J+gem fix the tail above p_F. J has no low-p peak; J+gem has one, but about 10% too high.

## Experiment 2: trainable orbitals (started 2026-12-28)

**Question.** So far the 6 oscillator orbitals are fixed; only their mixing G is trained. (Trainable linear mixing of the
same orbitals would be redundant with G.) Does making the orbital functions trainable help? Still one-particle orbitals, NOT backflow.
**Method.** 3+3, eps_b=2, r2D=-0.001 (paper: 2.675), starting from the J+gem parameters of 1c, 300 iterations, same optimiser.
All variants start at the identical wavefunction (checked).

| Variant | Orbitals | Parameters |
|---|---|---|
| control | unchanged | 156 |
| rad | phi_a(s_a r) [1 + sum_k c_ka g_k(r)]: own scale and radial shape for each orbital | 204 |
| shells | 10 oscillator orbitals (extra_shells=2), 10x10 G | 220 |
| nn | phi_a(r) + MLP_a(x,y), two tanh layers of 16, zero-initialised output | 572 |

### Results

| Variant | E 3+3 | var |
|---|---|---|
| control | 2.767(8) | 13.6 |
| rad | 2.767(8) | 13.4 |
| shells | 2.767(9) | 13.5 |
| nn | 2.770(9) | 13.2 |

- **Null result.** Trainable one-particle orbitals do not lower the energy; a gain above about 0.025 (two standard errors
  of a difference) is unlikely within 300 iterations. Tested with one seed, one system, and only on top of J+gem, not on the bare AGP.
- The control went from 2.788(10) to 2.767(8) with longer training: J+gem was not fully converged in 1c. About 90% of the
  saved AGP's error against the paper is now removed; 0.092 remains.

## Where things stand (2026-12-28)

- Suggested ansatz to build on: J+gem. "J only" is the strict answer to "generalise the Jastrow".
- The remaining 3+3 error is probably not in the one-particle orbitals. Untested candidates: many-body dependence inside the
  determinant (backflow), several determinants, spin-dependent or four-body Jastrow terms.
- Suggested next step: coordinate backflow x_i = r_i + sum_j eta(r_ij)(r_i - r_j), eta a sum of Gaussians, separate for
  same and opposite spin; then neural orbital backflow, then FermiNet. Give each a control trained equally long, two seeds,
  and check both E (against the paper at r2D=-0.001) and C(p,-p) with at least 60k configurations at eps_b near 2.
- Open: J and J+gem are only run at eps_b = 0.79, 1.97 (r2D=-0.1) and 2 (r2D=-0.001).

## Experiment 3: Fig. 2b energies with the new terms, in core.py (2026-12-29)

**Code.** `AGPGeneralJastrow` in `core.py`: `ansatz="agp_jastrow"` (J above), `"agp_pair"` (gem), `"agp_jastrow_pair"` (J+gem). It agrees
with the experiment code to 5e-15. The scripts of Experiments 1-2 are outside the repo, in `/home/elena_gilardi/TPIV1_experiments`.
**Run.** `out/fig2b_agp_extensions`: r2D=-0.001, from the AGP of `2026-12-22_001724`, 700 more iterations, lr 0.02, diag_shift 0.01,
natural gradient clipped to norm 1. Plot: `python fig2b_compare.py 2026-12-22_001724 fig2b_agp_extensions`.

VMC - paper, statistical errors 0.003-0.03:

| | eps_b | Slater | AGP | + pairs | + Jastrow | + both |
|---|---|---|---|---|---|---|
| 2+2 | 0.5 | 0.170 | 0.042 | 0.045 | 0.011 | -0.002 |
| 2+2 | 1.0 | 0.391 | 0.103 | 0.081 | 0.039 | 0.038 |
| 2+2 | 1.5 | 0.571 | 0.153 | 0.102 | 0.044 | 0.027 |
| 2+2 | 2.0 | 0.740 | 0.202 | 0.098 | 0.040 | 0.036 |
| 3+3 | 0.5 | 0.107 | 0.073 | 0.062 | 0.045 | 0.023 |
| 3+3 | 1.0 | 0.411 | 0.332 | 0.216 | 0.149 | 0.084 |
| 3+3 | 1.5 | 0.787 | 0.552 | 0.296 | 0.208 | 0.105 |
| 3+3 | 2.0 | 1.216 | 0.845 | 0.291 | 0.243 | 0.088 |

- Both terms together are the best classical ansatz. At eps_b=2 they remove 82% (2+2) and 90% (3+3) of the AGP's error.
- 1+1 stays at the exact 2 - eps_b (largest deviation 2.9 standard errors, eps_b=1, out of 18), but with a larger variance than the plain AGP
  (2.7 against 0.2 at eps_b=2): the new terms are not needed there and add optimisation noise.
- At eps_b=0.1 every ansatz, Slater included, lies 0.024-0.033 above the curve read from the paper. That curve itself is 0.06 below the exact
  value 10 at eps_b=0 for 3+3, so gaps of this size at small eps_b are not evidence against the ansatz.
- Caveat: AGP and Slater had 2000 iterations with the older optimiser settings, the new ones 700 more. Part of the gain could be training;
  Experiment 1 (control trained equally long) and Experiment 4 separate the two.

## Experiment 4: all ansaetze at one fixed point, C(p,-p) with errors (started 2026-12-29)

**Point.** 3+3, eps_b=1.97, r2D=-0.1 (the red line of Fig. 4): the strongest binding, where the AGP is worst. Paper: C only, no energy.
**Tool.** `python ansatz_compare.py RUN ...`: C(p,-p) from 60k fresh configurations per model, energies, VMC - paper with errors.

### 4a. Classical (`out/ansatz_3+3_classical`)

Each from the same AGP, 700 more iterations with identical settings, plain AGP included.

| Ansatz | E | var | rms C error | peak of C (paper: 1.80 at p=0.8) |
|---|---|---|---|---|
| AGP | 4.166(16) | 33.4 | 0.124(11) | none, flat below p=1.3 |
| + new Jastrow | 3.260(8) | 10.9 | 0.098(24) | none, flat below p=1.3 |
| + short-range pairs | 3.266(9) | 10.3 | 0.155(30) | 2.12(6) at 0.7 |
| + both | 3.065(6) | 5.9 | 0.112(30) | 2.09(7) at 0.9 |

- Longer training does not help the plain AGP (4.127 before): the gain in Experiment 3 comes from the new terms.
- The short-range pairs create the peak inside the Fermi sea; the Jastrow fixes the tail above p_F. With both, the shape is right,
  but the peak is about 0.3 (4 standard errors) too high.
- The rms does not rank these ansaetze: its error is as large as the differences, and the low-p points move together. Experiment 1 found
  0.067-0.077 for "both" with other samples and parameters. The energy ranks them clearly.

### 4b. Backflow and neural (`nqs.py`, `out/ansatz_3+3_nqs`)

`agp_backflow` and `agp_neural_backflow` start exactly at "+ both", `agp_ferminet` within 1e-3 random coefficients of it, `ferminet` from its Jastrow
and noninteracting orbitals. 1000 iterations each, "+ both" trained equally long as the control. Checked: antisymmetry, gradients
against finite differences. Network: 2 message-passing layers of width 10 (width 16 took 7 s per iteration).

| Ansatz | Parameters | Minutes for 1000 it. | E | var | rms C error | peak of C (paper: 1.80 at 0.8) |
|---|---|---|---|---|---|---|
| + both (control) | 156 | 9 | 3.060(6) | 5.2 | 0.067(22) | 1.95(5) |
| + backflow | 174 | 11 | 2.984(4) | 2.4 | 0.023(20) | 1.82(5) |
| + neural backflow | 1546 | 58 | 3.028(5) | 3.8 | 0.073(23) | 1.93(4) |
| AGP FermiNet | 1906 | 75 | 2.954(3) | 1.5 | 0.056(24) | 1.72(5) |
| FermiNet | 1870 | 63 | 3.048(5) | 4.4 | 0.052(26) | 1.70(4) |

- AGP FermiNet has the lowest energy and variance. Backflow, with only 18 more parameters than the control, is second, 0.030(5) higher.
- Converged: control and backflow. NOT converged: the three networks, whose energies were still falling after 1000 iterations (FermiNet started at 5).
  Their ranking is therefore provisional, and only one seed and one width (10) were run.
- C(p,-p): backflow follows the paper within the errors at all p. AGP FermiNet and FermiNet are about 0.1 low below p=1.3, near 2 standard errors;
  these points are correlated, so this is weak evidence of a real difference.
- Correction to 4a: the excess of "+ both" at the peak is 0.16(5) here, not 0.3. Two measurements differ by more than their errors
  suggest, so the quoted errors of C at low p may be too small. Use more configurations before claiming differences below 0.1.
- Second seed of `agp_backflow` (`out/ansatz_3+3_backflow_seed2`, same start and settings): E 2.983(4), var 2.1, rms C error 0.026(14), peak 1.75(4).
  Both seeds together (120k configurations): rms 0.013, peak 1.78(4) at p=0.66 (grid step 0.22), within 1.6 standard errors of the paper at every p up to 2.9.
- Suggested ansatz for the sweep over particle numbers: `agp_backflow`. Best network: `agp_ferminet`, to be trained longer.

## Experiment 5: peak of C(p,-p) against particle number, agp_backflow (started 2027-01-02)

**Setup.** r2D=-0.1, eps_b=1.97 first. Each size AGP -> `agp_jastrow_pair` -> `agp_backflow`; C from 120k configurations; peak from a parabola through the
points within 0.25 p_F of the maximum (`python size_compare.py 1.97 RUN ...`). p_F = (8 N_up)^(1/4) as in Laird et al. NOTE: the 2026 Heidelberg
paper marks p_F = 1.9 for 6+6 where this formula gives 2.63.

### Validation against Laird et al., 1+1 to 3+3 (`out/sizes_EB1.97_1-3`)

| | E | var | C at peak, VMC / paper | peak p/p_F, VMC / paper | rms C error |
|---|---|---|---|---|---|
| 1+1 | 0.0294(8), exact 0.03 | 0.12 | 1.246(2) / 1.245 | 0 / 0 | 0.001 |
| 2+2 | 1.2148(22) | 0.92 | 1.62(3) / 1.53 | 0 / 0.24 | 0.037 |
| 3+3 | 2.9761(35) | 2.4 | 1.77(4) / 1.80 | 0.32(1) / 0.35 | 0.017 |

- 2+2 does NOT reproduce the paper below p = 0.3 p_F: C(0) is 0.12 (3.5 standard errors) too high, so the shallow maximum (2% above C(0) in the
  paper) is missed. Above 0.3 p_F the agreement is within about 0.015. The trained state is rotationally symmetric (log|psi| varies by 0.001 over rotations),
  so a broken symmetry is not the cause. Open: sampling fluctuation or ansatz error. 4+4 and 5+5 are open shells as well.
- The bootstrap error of the peak position is too small when the maximum is flat or at p=0 (it gives 0 for 2+2): do not quote it there.
