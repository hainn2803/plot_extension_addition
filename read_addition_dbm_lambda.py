"""Summarize the Addition DBM sweep on the fixed 27 SDAS pairs using only saved CSV/JSON."""
import argparse
import csv
import statistics as stats
import sys
import zipfile
from pathlib import Path

from addition_mask_pipeline import SDAS_LAYERS, SDAS_PAIRS
from addition_pipeline_utils import read_json, write_csv


LAMBDAS = (0.1, 1., 5., 10.)
BASES = {"native": "Native", "pca_std_rfull": "PCA", "sae": "SAE"}
REGIMES = {"controlled": "only", "sensitive": "sensitive", "invariance": "invariance"}
# Use the pooled sensitive columns already computed by addition_eval_all.
# Recipient_T is transfer of induced T, distinct from direct C transfer.
METRICS = {
    "C": {"IIA": "Y_after_C", "Joint": "Joint_C_T_Y_after_C",
          "Replay_T": "Y_via_T_replay", "Restore_T": "Y_restored_via_T",
          "Recipient_T": "Y_via_T_replay_recipient_different"},
    "T": {"IIA": "Y_after_T", "Joint": "Joint_T_Y_after_T"},
}
GRID = [(r["C_layer"], r["T_layer"]) for r in SDAS_PAIRS]


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def pct(x):
    value = float(x)
    if not 0 <= value <= 1:
        raise ValueError(f"Invalid accuracy {x}")
    return 100 * value


def read_run(run, lam, basis, seed, profile=None):
    feature = "pca" if basis == "pca_std_rfull" else basis
    manifest = read_json(run / "run_manifest.json")
    if (manifest["method"] != "dbm" or manifest["seed"] != seed
            or manifest.get("feature_basis", "native") != feature
            or manifest["params"]["dbm_regularization"] != lam
            or manifest["variable_layers"] != SDAS_LAYERS
            or (feature == "pca" and manifest["pca_mode"] != "standardized_full")):
        raise ValueError("Wrong method, seed, basis, lambda or layer grid")
    handles = {}
    for row in csv_rows(run / "summary.csv"):
        key = row["variable"], int(row["layer"])
        width, total = int(row["width"]), int(row["feature_dim"])
        if (key in handles or int(row["seed"]) != seed or float(row["dbm_lambda"]) != lam
                or not 0 <= width <= total or total <= 0):
            raise ValueError(f"Invalid or duplicate handle {key}")
        handles[key] = width, total, pct(row["cal_iia"])
    if set(handles) != {(v, l) for v in SDAS_LAYERS for l in SDAS_LAYERS[v]}:
        raise ValueError(f"Expected 7 C and 6 T handles, found {len(handles)}")
    profiles = sorted(run.glob("eval_configs_all_*/config_summary.csv"))
    if profile:
        profiles = [p for p in profiles if p.parent.name == profile]
    if not profiles:
        raise ValueError("No matching evaluation CSV yet")
    if len(profiles) > 1:
        raise ValueError("Specify --profile with one of " + ", ".join(p.parent.name for p in profiles))
    path, = profiles
    settings = read_json(path.parent / "settings.json")
    if (settings["seed"] != seed or settings["test_pair_mode"] != "all"
            or settings["recipient_conditions"] != ["different"]
            or sorted(map(tuple, settings["layer_pairs"])) != sorted(GRID)):
        raise ValueError("Unexpected evaluation settings")
    rows = csv_rows(path)
    if sorted((int(r["C_layer"]), int(r["T_layer"])) for r in rows) != sorted(GRID):
        raise ValueError(f"{len(rows)} rows, expected exactly 27 distinct SDAS configurations")

    tag = dict(dbm_lambda=lam, basis=basis, seed=seed)
    details, summary = [], []
    for regime, suffix in REGIMES.items():
        batch = []
        for r in rows:
            if r["method"] != "dbm" or r["test_pair_mode"] != "all":
                raise ValueError("Mixed evaluation methods or regimes")
            record = dict(**tag, regime=regime, C_layer=int(r["C_layer"]), T_layer=int(r["T_layer"]))
            for v, metrics in METRICS.items():
                width, total, cal = handles[v, record[v + "_layer"]]
                if abs(pct(r[v + "_cal_iia"]) - cal) > 1e-5:
                    raise ValueError(f"{v} CAL IIA differs from training summary")
                record[v + "_width"], record[v + "_feature_dim"] = width, total
                record[v + "_cal_iia_pct"] = cal
                prefix = f"{v}_{suffix}_"
                record[v + "_n_pairs"] = int(r[prefix + "n_pairs"])
                if record[v + "_n_pairs"] <= 0:
                    raise ValueError(f"No {v} pairs in {regime}")
                for name, column in metrics.items():
                    record[f"{v}.{name}_pct"] = pct(r[prefix + column])
                # Retain additional readout and transfer diagnostics in the detailed export.
                for key, x in r.items():
                    if (key.startswith(prefix) and key != prefix + "n_pairs" and x
                            and key[len(prefix):] not in metrics.values()):
                        field = f"{v}.{key[len(prefix):]}"
                        if key.endswith("_count"):
                            record[field] = int(x)
                        else:
                            record[field + "_pct"] = pct(x)
            batch.append(record)
        details.extend(batch)
        for v, metrics in METRICS.items():
            total, = {r[v + "_feature_dim"] for r in batch}
            active = stats.mean(r[v + "_width"] for r in batch)
            for name in metrics:
                xs = [r[f"{v}.{name}_pct"] for r in batch]
                summary.append(dict(**tag, regime=regime, variable=v, metric=name, configs=len(xs),
                                    mean_pct=stats.mean(xs), sd_pp=stats.stdev(xs),
                                    mean_active=active, total_features=total))
    return summary, details, (settings["test_pairs_sha256"], settings["invariance_pairs_sha256"])


def display(rows):
    print("Accuracy in % (sample SD in pp) over 27 configurations. Active = mean / total.")
    for lam in dict.fromkeys(r["dbm_lambda"] for r in rows):
        group = [r for r in rows if r["dbm_lambda"] == lam]
        table = {(r["variable"], r["metric"], r["regime"], r["basis"]): r for r in group}
        bases = list(dict.fromkeys(r["basis"] for r in group))
        print(f"\nLambda {lam:g}   seed {group[0]['seed']}")
        print(f"{'Intervention':<15}" + "".join(f"{BASES[b]:>17}" for b in bases))
        for v in METRICS:
            line = f"{v + ' active':<15}"
            for b in bases:
                r = table[v, "IIA", "controlled", b]
                cell = f"{r['mean_active']:.0f}/{r['total_features']}"
                line += f"{cell:>17}"
            print(line)
        for regime in REGIMES:
            print(regime.title())
            for v, metrics in METRICS.items():
                for metric in metrics:
                    line = f"{v + ' ' + metric:<15}"
                    for b in bases:
                        r = table[v, metric, regime, b]
                        cell = f"{r['mean_pct']:.2f} ({r['sd_pp']:.2f})"
                        line += f"{cell:>17}"
                    print(line)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results_addition_dbm_lambda"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lambdas", type=float, nargs="+", choices=LAMBDAS, default=LAMBDAS)
    p.add_argument("--basis", nargs="+", choices=[*BASES, "pca"], default=list(BASES))
    p.add_argument("--profile", help="Exact eval_configs_all_<hash> folder if several exist")
    args = p.parse_args(argv)
    bases = list(dict.fromkeys("pca_std_rfull" if b == "pca" else b for b in args.basis))
    lambdas = list(dict.fromkeys(args.lambdas))
    rows, details, fingerprints = [], [], set()
    for lam in lambdas:
        for basis in bases:
            run = args.root / f"lambda_{lam:g}" / basis / f"dbm_seed_{args.seed}"
            try:
                summary, batch, identity = read_run(run, lam, basis, args.seed, args.profile)
            except (OSError, KeyError, ValueError, TypeError, csv.Error) as exc:
                print(f"Skipped {run}: {exc}", file=sys.stderr)
                continue
            rows.extend(summary)
            details.extend(batch)
            fingerprints.add(identity)
    if not rows:
        p.error("No complete runs found. No report written.")
    if len(fingerprints) > 1:
        p.error("Test pairs differ. Report each run separately with --lambdas and --basis.")
    complete = len(details) // (len(GRID) * len(REGIMES))
    requested = len(lambdas) * len(bases)
    print(f"Complete runs: {complete}/{requested}")
    display(rows)
    label = f"addition_dbm_seed{args.seed}"
    if lambdas != list(LAMBDAS) or bases != list(BASES):
        label += "_" + "_".join([*(f"{x:g}" for x in lambdas), *bases])
    if complete != requested:
        label += "_partial"
    output = args.root / label
    write_csv(output / "summary.csv", rows)
    write_csv(output / "per_config.csv", details, list(dict.fromkeys(k for row in details for k in row)))
    archive = output.parent / (label + ".zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("summary.csv", "per_config.csv"):
            z.write(output / name, name)
    print(f"\nCSV folder: {output}\nReport ZIP: {archive}")


if __name__ == "__main__":
    main()
