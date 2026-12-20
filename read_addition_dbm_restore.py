#!/usr/bin/env python3
"""Report Addition DBM C -> T Restore over the 27 fixed layer pairs using CPU only."""

import argparse
import csv
from itertools import product
from pathlib import Path

from addition_eval_restore import summarize
from addition_pipeline_utils import write_csv
from read_addition_dbm_lambda import BASES, LAMBDAS
from read_addition_restore import read_records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results_addition_dbm_restore"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lambdas", nargs="+", type=float, choices=LAMBDAS, default=LAMBDAS)
    parser.add_argument("--basis", nargs="+", choices=[*BASES, "pca"], default=list(BASES))
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("Expected a nonnegative seed")

    bases = dict.fromkeys("pca_std_rfull" if b == "pca" else b for b in args.basis)
    rows, report, errors = [], [], []
    for lam, basis in product(dict.fromkeys(args.lambdas), bases):
        folder = args.root / f"lambda_{lam:g}" / basis / f"dbm_seed_{args.seed}"
        try:
            batch = read_records(folder, seed=args.seed, method="dbm", dbm_lambda=lam, basis=basis)
        except (OSError, ValueError, TypeError, KeyError, csv.Error) as exc:
            errors.append(f"{folder}: {exc}")
            continue
        rows.extend(batch)
        report.extend(summarize(batch))
    if errors:
        parser.error("No report written. Check these runs:\n" + "\n".join(errors))

    for r in report:
        score = "N/A" if r["mean_pct"] is None else f"{r['mean_pct']:.2f}%"
        sd = "N/A" if r["sd_pp"] is None else f"{r['sd_pp']:.2f} pp"
        print(f"seed={args.seed} lambda={r['dbm_lambda']:3g} DBM-{BASES[r['basis']]:6} "
              f"{r['regime']:10} mean={score} SD={sd} valid={r['valid_configs']}/{r['configs']}")
    write_csv(args.root / "per_config.csv", rows)
    write_csv(args.root / "summary.csv", report)
    print(f"Saved per_config.csv and summary.csv in {args.root}")


if __name__ == "__main__":
    main()
