# Report roadmap

A plan only: no report text yet. It starts from the code, `EXPERIMENTS.md`, `out/` and the papers, not from the earlier `TPIV1/report`.
Status of the evidence: **have** = in the repo; **partial** = exists, but not with the final wave function or not complete; **need** = not run or not made yet.
Units: hbar = m = omega_r = 1. C(p) means C(p,-p), quoted in 1e-2 l_r^4.

## The argument in one paragraph

Laird et al. (`papers/2023.pdf`; it is arXiv:2408.17015, from 2024) compute C(p) up to 3+3 and find pairing strongest well inside the Fermi sea.
The Heidelberg experiment (Holten 2022) sees it at the Fermi surface for 6+6. Laird's method cannot go beyond 3+3, and they name 4+4, 5+5 and
6+6 as the missing calculation. We build a variational Monte Carlo method that reproduces their results up to 3+3 and then computes the missing
sizes. Question of the report: **how does the peak of C(p) move between 3+3 and 6+6?**

The answer is not known yet: 4+4 and 5+5 are trained, 6+6 is training, and C(p) is not measured for any of them. The structure below holds
whichever way it turns out; the title, abstract and conclusion do not, so they come last.

## 1. Introduction

| Paragraph | Content | Sources |
|---|---|---|
| 1. Why few fermions | Pairing from two particles to a Fermi sea; cold atoms allow control of number and interaction | Cooper 1956, Bayha 2020 |
| 2. The open question | Peak at the Fermi surface for 6+6 in experiment, well below it for 3+3 in theory; nothing in between | Holten 2022, Laird 2024 |
| 3. Why VMC | Laird's explicitly correlated Gaussians are limited by the number of permutations; a determinant antisymmetrises at polynomial cost | Laird 2024, Foulkes 2001 |
| 4. What we do | Contributions: a finite-variance estimator of C(p), a tested choice of wave function, sizes beyond 3+3. Outline of the report | ours |

## 2. System and observables

| Paragraph | Content | Status |
|---|---|---|
| 1. Hamiltonian | 2D harmonic trap, N_up = N_down, interaction between opposite spins only | have |
| 2. Interaction | Gaussian well plus barrier (Laird eq. 3); why a finite range: r2D = -0.1 mimics the 1:7 trap of Holten 2022 | have |
| 3. Calibration | Depth and width fixed by two targets, eps_b (trapped 1+1 energy) and r2D (free-space phase shift), with our own two-body solver; table of V0, r0 | have (`numerical2body.py`) |
| 4. Shells | Closed shells at 1+1, 3+3, 6+6; open at 2+2, 4+4, 5+5. Needed later to read the trend with size | have |
| 5. Observables | Energy; C(p) as the connected opposite-spin momentum correlation; C(r,r) for the 2026 experiment | have |
| 6. Fermi momentum | The papers use three definitions (see "To settle" below). Choose one and also give p in units of hbar/l_r | need a decision |

## 3. Method

### 3.1 Variational Monte Carlo
1. **Principle.** Sampling |psi|^2, local energy, upper bound. The local-energy variance is zero for an exact eigenstate, so it measures quality
   even where no reference energy exists.
2. **Sampling.** Gaussian Metropolis steps, with a step size that shrinks until about half the moves are accepted. Motivation: the fixed step gave only
   12-20% acceptance for 4+4 to 6+6.
3. **Optimisation.** Stochastic reconfiguration with a direct solver; norm clipping, without which the extended wave functions diverged (3+3: NaN);
   each richer wave function starts from the trained simpler one.

### 3.2 Estimating C(p): the methodological core
1. **What has to be computed.** C(p) is not a function of the sampled positions: it needs the two-body density matrix away from its diagonal,
   Fourier transformed, minus the product of the two momentum densities.
2. **First attempt, and why it fails.** Move one particle of each spin and average psi(new)/psi(old). The second moment of this ratio contains an
   integral of 1 over the old positions, so the variance is infinite. Drawing the new position instead of the displacement does not cure it. The
   danger: the results are finite and look reasonable.
3. **Solution.** Integrate out the old positions of the displaced pair as well. Each configuration then contributes |A|^2/Z, whose
   integral over momenta is fixed (Parseval), so no single configuration can dominate.
4. **Price.** An inner integral of 512 points per configuration, half placed near opposite-spin particles where the pair peak sits; a ratio bias,
   removed with a jackknife.
5. **Validation.** 1+1 against deterministic quadrature of the same wave function: at equal cost the rms error is 0.006, against 0.023 for the old estimator.
6. **Error bars.** From independent groups of chains. Neighbouring momenta are correlated, and the errors are largest at low p: two trainings of
   the same wave function gave peaks 0.14 apart (combined error 0.09). Consequence: no claims from differences below 0.1.

*Figure:* old and new estimator against the exact 1+1 curve, and their error against the number of samples. **Have** (`estimator_figure.py`).

## 4. Choosing the wave function

Each step is told the same way: the defect seen, the term added to fix it, the test, the decision. Test point: 3+3, eps_b = 1.97,
r2D = -0.1, where the basic wave function is worst.

| Step | Why | Evidence (have) | Decision |
|---|---|---|---|
| Slater-Jastrow -> AGP (determinant of pair functions) | Pairing belongs in the determinant | Energy error at 3+3, eps_b = 2: 1.22 -> 0.85 | Keep AGP |
| Longer training of AGP | Is it the optimiser or the wave function? | E 4.127 -> 4.166(16): no gain | The wave function is the limit |
| General Jastrow (same-spin, one-body, pair-centre, three-body) | The pair factor enhances every pair, so it favours clusters | E 4.166 -> 3.260; fixes C(p) above p_F, no peak inside | Keep |
| Short-range pairs in the determinant | Smooth orbitals cannot describe close pairs | E 4.166 -> 3.266; creates the peak, too high | Keep both: E = 3.065 |
| Trainable orbitals | Are the fixed orbitals the limit? | No gain from any of three variants (tested at eps_b = 2, r2D = -0.001) | Reject |
| Backflow (18 more parameters) | Let each orbital depend on the other particles | E 3.060 -> 2.984, variance 5.2 -> 2.4; C(p) within errors; same with a second seed | **Production choice** |
| Neural backflow, AGP FermiNet, FermiNet | Is a network worth its cost? | AGP FermiNet has the lowest E, 2.954(3), at about 7 times the cost; none of the three had converged | Comparison only |

Paragraphs after the table:
1. **Energy and correlations do not rank the wave functions alike.** Short-range pairs alone have a good energy and the worst C(p). Both must be checked.
2. **Trade-off.** Backflow is not the variational best. It is chosen for cost, convergence and C(p); say so openly.
3. **A circularity to avoid.** Backflow was chosen partly because it matches Laird's C(p) at this point, so agreement *at this point* is not
   independent validation. That has to come from other sizes, couplings and energies (section 5.1).

*Figures:* energy error against eps_b for the classical wave functions (**have**); C(p) of all wave functions at the test point (**have**).

## 5. Results

### 5.1 Validation against Laird et al., up to 3+3
1. **Energies (their Fig. 2b).** Partial: with both classical terms the 3+3 error at eps_b = 2 is 0.088. Backflow has never been run at
   r2D = -0.001, the only range where the paper gives energies, so the production choice has no absolute energy test. **Need.**
2. **C(p) against size (their Fig. 5).** eps_b = 1.97: have. 1+1 and 3+3 agree; **2+2 does not**: C(0) is 0.12 (3.5 standard errors) too high.
   Discuss it, do not hide it. eps_b = 0.79 and 1.20: partial, plain AGP only.
3. **C(p) against coupling and range (their Fig. 4).** Partial: plain AGP at r2D = -0.1 and -0.05, visibly off. Redo with backflow.
4. **Number of pairs (their Fig. 6).** Integral of our saved C(p). First check for 3+3, eps_b = 1.97: 0.35 up to 2.4 p_F, against about 0.38 read by eye from
   their figure; the missing tail is of the right size to explain the gap. Almost free once point 3 is done.

Not reproduced: the excitation spectrum (their Fig. 2a, c). It needs excited states; mention it in the outlook.

### 5.2 Beyond 3+3
1. **Quality without a reference.** Energies and variances for 4+4 (E = 5.471(5), variance 3.1) and 5+5 (8.489(6), 5.7); 6+6 is training. Variance per
   particle grows slowly (0.39 for 3+3 and 4+4, 0.57 for 5+5): say what this implies for trust in C(p).
2. **C(p) from 1+1 to 6+6**, position and height of the peak. The central figure. **Need.**
3. **Shell effects.** Separate the trend with N from open against closed shells (4+4 and 5+5 against 3+3 and 6+6).
4. **The same at weaker coupling**, eps_b = 0.79 and 1.20. **Need.**

### 5.3 Comparison with experiment
1. **Momentum space, 6+6**, against Holten 2022 (data already extracted through Laird's Fig. 5).
2. **Position space**, against Brandstetter 2026: C(r,r) for 3+3 and 6+6 at eps_b = 1, and 5+5 against 6+6 at 0.47, where they see pairing at the centre
   for the open shell and at the surface for the closed one. Partial: plain AGP at eps_b = 1 only.
3. **What differs from the experiment:** temperature and preparation fidelity (76% in Holten), resolution, quasi-2D geometry.

## 6. Discussion and limits
1. Answer to the question of the introduction, as far as the data carry it.
2. Limits: variational bias grows with size; 2+2; low-p errors; most results from one seed; networks not converged.
3. Outlook: converged AGP FermiNet, excited states, spin imbalance, larger closed shells.

## 7. Conclusion, then abstract and title
Written last.

**Appendices:** calibration table; derivation of the estimator; definition of every wave-function term; training settings.

## Runs the report still needs, in order

| | Run | For |
|---|---|---|
| 1 | 6+6 at eps_b = 1.97 (running), then C(p) for 4+4 to 6+6. The running script does **not** do this last step: `python size_compare.py 1.97 sizes_EB1.97_1-3 sizes_EB1.97_4-6` | 5.2 |
| 2 | Backflow at r2D = -0.001, 2+2 and 3+3, eps_b = 1, 1.5, 2 | 5.1, energy test |
| 3 | Backflow at r2D = -0.1, 1+1 to 3+3 at eps_b = 0.79 and 1.20; 3+3 also at 0.40 and 1.59 | 5.1 |
| 4 | 2+2 at eps_b = 1.97: second seed, more samples | 5.1, the disagreement |
| 5 | 4+4 to 6+6 at eps_b = 0.79 and 1.20 | 5.2 |
| 6 | 3+3 and 6+6 at eps_b = 1, 5+5 and 6+6 at 0.47, with C(r,r) | 5.3 |
| 7 | Optional: second seed for 4+4 to 6+6; longer AGP FermiNet; other r2D | 4, 5 |

Cost: the whole 1+1 to 6+6 chain at one coupling takes about 6 hours on this machine, so run 5 is the expensive one.

## To settle

**The two Heidelberg papers do not put the 6+6 peak at the same place.** At eps_b = 1.97 the Holten data are highest at p = 2.75-3.25 hbar/l_r; at E_B = 2,
Fig. 2e of Brandstetter peaks near 1.7 (read by eye). Their Fermi momenta differ too: 2.45 and 1.9, and Laird's formula gives 2.63. The 1.9 is sqrt(E_F), without
the usual factor sqrt(2), which explains the open note in `EXPERIMENTS.md`, but rescaling by sqrt(2) moves the peak only to about 2.4. This
decides what "the peak is at the Fermi surface" means, so it should be asked before section 5.3 is written.

## Order of writing
Section 2, then 3, then 4 (all evidence is there except the estimator figure); 5.1 after runs 2-4; 5.2 and 5.3 after runs 5-6; then 6, 1, 7.
