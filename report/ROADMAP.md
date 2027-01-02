# Roadmap of the report

Draft of 2027-01-02. Build: `python make_figures.py`, then `tectonic main.tex`. Open points are red `[TODO]`s in the PDF.
Numbers come from `Project/Project/EXPERIMENTS.md` and were checked against the files in `out/`.

**Message.** VMC with a well-chosen wave function reproduces the momentum pair correlations of Laird et al. up to 3+3, and can go to the
sizes they could not reach (4+4, 5+5, 6+6). That tests where the "Fermi sea" emerges.

## Status by section

| Section | File | Status |
|---|---|---|
| Abstract | `00_abstract` | draft; last sentence waits for 4+4 to 6+6 |
| I Introduction | `01_introduction` | draft |
| II Model, III Method and estimators | `02_model_method` | draft; estimator figure missing |
| IV Design of the wave function | `02b_wavefunctions` | draft, complete with present data |
| V Results | `03_results` | energies and 1+1 to 3+3 done; larger sizes missing |
| VI Discussion | `04_discussion` | draft; comparison of experiments to be checked |
| VII Conclusion | `05_conclusion` | draft; waits for larger sizes |
| Appendices | `A_appendix` | parameters, trainable orbitals done; diagnostics missing |

## What is missing, in order of importance

1. **4+4, 5+5, 6+6 at eps_b = 1.97, r2D = -0.1** (running). Then `size_compare.py` on both `sizes_EB1.97_*` runs, curves in Fig. 3, figure of the
   peak position against N. This is the main new result.
2. **2+2 at low momentum.** C(0) is 3.5 standard errors above the reference. Second seed, more configurations. Needed before trusting 4+4 and 5+5 (open shells).
3. **Backflow energies at r2D = -0.001** for 2+2 and 3+3. Laird et al. give energies only there, so the final wave function has no reference energy yet.
4. **Estimator check.** The script behind "0.0017 against 0.0120" is not in the repo or in `TPIV1_experiments`. Rewrite and commit it, and make the figure: both
   estimators against the quadrature, and the heavy tail of the weights.
5. **Backflow correlator at eps_b = 0.79 and 1.20**, 1+1 to 3+3: an independent test, since the wave function was chosen at 1.97. Completes Laird's Fig. 5.
6. **Brandstetter et al. 2026.** Real-space C(r,r) for 3+3 at eps_b = 1 (they have exact diagonalization) and 5+5 against 6+6 at 0.47 (shell effect).
7. Optional: AGP-FermiNet trained to convergence, second seed; control runs for Fig. 1; optimization diagnostics.

## To discuss with the supervisor

- **Fermi momentum for 6+6.** Laird: 2.63. Holten: 2.45. Brandstetter: 1.9 = sqrt(m E_F), without the factor 2. In absolute units the maximum is at about 3 in Holten's data and,
  read by eye, at about 1.8 in Brandstetter's Fig. 2e, at nearly the same binding energy. Is this real, or a difference in the analysis? It affects the "puddle to sea" argument.
- Excited states (Laird's Fig. 2a, c) and number of pairs (Fig. 6): out of scope?
- Length limit, format, and authors.

## Choices made in this draft

- Two-column REVTeX, no table of contents.
- The old outline described a sech^2 potential and a free-space calibration. The code uses Laird's two-Gaussian potential, calibrated through the trap energy E = 2 - eps_b; the text follows the code.
- Only papers the argument needs are cited. Not used: Hubbard-model and orbital backflow, grand-canonical networks, Compton profiles, ODLRO.
- FermiNet is listed with 1818 parameters, not 1870 as in the log: 52 are kept in the file but unused.
