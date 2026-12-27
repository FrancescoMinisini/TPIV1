"""Regenerate every correlation plot, including the comparison with Laird et al. (arXiv:2408.17015).

    python regenerate_plots.py                         # everything below
    python regenerate_plots.py fig45_3+3_r2D-0.1 ...   # step 2 only for these runs or models (names as in correlation_plots.py)
    python regenerate_plots.py --plots-only            # steps 1 and 3: redraw Figs. 4 and 5 from the saved corr_*.npz

1. extract the paper's curves (Figs. 4 and 5) from the PDF and save them in fig45_paper.csv;
2. recompute the correlations of the saved models: overwrites corr_<tag>.npz/.png and corr_compare.png in each run;
3. draw out/fig4_compare.png and out/fig5_compare.png, our points on the saved paper curves.

Step 2 covers the models that already have a corr_*.npz and every model of the fig4_*/fig45_* runs, except *_crashed.
A run that fails is reported at the end and does not stop the others.
"""
import argparse
import time
import traceback

import fig45_compare
from runs import OUT_DIR


def default_models():
    """run name -> its models '<run>/<tag>'."""
    todo = {}
    for path in sorted(OUT_DIR.glob("*/fig2b_vmc_params_*.npz")):
        run, tag = path.parent.name, path.stem.removeprefix("fig2b_vmc_params_")
        if run.endswith("_crashed"):    # same models as the run that continued it
            continue
        # older runs have no ansatz in the params name, nor in corr_<tag>.npz
        if run.startswith(("fig4_", "fig45_")) or (path.parent/f"corr_{tag}.npz").exists():
            todo.setdefault(run, []).append(f"{run}/{tag}")
    return todo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="*", help="runs or run/model names; default: see above")
    parser.add_argument("--plots-only", action="store_true", help="do not recompute the correlations")
    args = parser.parse_args()

    fig45_compare.extract()
    print(f"paper curves saved in {fig45_compare.PAPER_CSV}", flush=True)

    failed = []
    if not args.plots_only:
        import correlation_plots    # here: it starts JAX, which --plots-only does not need
        todo = {m: [m] for m in args.models} or default_models()
        for run, models in todo.items():    # one call per run: its models share corr_compare.png
            print(f"=== {run}: {len(models)} model(s)", flush=True)
            start = time.time()
            try:
                correlation_plots.main(models)
            except Exception:
                traceback.print_exc()
                failed.append(run)
            print(f"    {time.time()-start:.0f} s", flush=True)

    fig45_compare.compare_all()
    if failed:
        raise SystemExit(f"FAILED, old plots kept where not rewritten: {failed}")
