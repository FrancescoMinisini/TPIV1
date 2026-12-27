"""Train the models for Figs. 4 and 5 of Laird et al. (arXiv:2408.17015) with sweep() from 2b.py.

    python fig45_runs.py         # every run below, in order
    python fig45_runs.py 0 1     # only these runs (indices into RUNS)

Fig. 5: 1+1, 2+2, 3+3 at eps_b = 0.79, 1.20, 1.97 and r2D/l_r^2 = -0.1.
Fig. 4: 3+3 at eps_b = 0.40, 0.79, 1.20, 1.59, 1.97, for r2D = -0.1 (red line) and -0.05, -0.2, -0.001 (gray lines).
One run folder in out/ per row of RUNS. A folder that already exists is skipped, not continued: to continue an
interrupted run, rename its folder and pass it as warmstart (finished models then only get a new production sample).
Then: python correlation_plots.py <run> ...   and   python fig45_compare.py
"""
import importlib
import sys

from runs import OUT_DIR

sweep = importlib.import_module("2b").sweep    # "2b" is not a valid name for a plain import

FIG4_EB = [0.4, 0.79, 1.2, 1.59, 1.97]
FIG5_EB = [0.79, 1.2, 1.97]
RUNS = [    # keyword arguments of sweep(), one run folder in out/ each
    dict(run_name="fig45_1+1_2+2_r2D-0.1", EB_values=FIG5_EB, populations=[1, 2], r2D=-0.1),
    dict(run_name="fig45_3+3_r2D-0.1", EB_values=FIG4_EB, populations=[3], r2D=-0.1),
    # Fig. 4's gray lines start from the r2D = -0.1 models: 500 iterations on the new potential
    # (n_iter counts the source's 2000 too). eps_b = 1.97 is out of reach for r2D = -0.2: r2D(R0) saturates near -0.2.
    dict(run_name="fig4_3+3_r2D-0.05", EB_values=FIG4_EB, populations=[3], r2D=-0.05, warmstart="fig45_3+3_r2D-0.1", n_iter=2500),
    dict(run_name="fig4_3+3_r2D-0.2", EB_values=FIG4_EB[:4], populations=[3], r2D=-0.2, warmstart="fig45_3+3_r2D-0.1", n_iter=2500),
    dict(run_name="fig4_3+3_r2D-0.001", EB_values=FIG4_EB, populations=[3], r2D=-0.001, warmstart="fig45_3+3_r2D-0.1", n_iter=2500),
]
SETTINGS = dict(n_iter=2000, lr=0.005, extra_shells=1, n_chains=1000, samples_per_chain=30,
                production_per_chain=100, seed=123, plot=True, ansatz="agp", target_acceptance=0.5)

if __name__ == "__main__":
    for i in map(int, sys.argv[1:]) if len(sys.argv) > 1 else range(len(RUNS)):
        run = {**SETTINGS, **RUNS[i]}
        if (OUT_DIR/run["run_name"]).exists():
            print(f"skip {run['run_name']}: it exists in out/", flush=True)
            continue
        print(f"=== {run['run_name']}: " + ", ".join(f"{k}={v}" for k, v in RUNS[i].items() if k != "run_name"), flush=True)
        sweep(**run)
