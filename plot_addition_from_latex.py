import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASETS = ["controlled", "sensitive", "invariance"]
DIMS = [32, 64, 128, 256]
METHODS = ["SDAS", "GDAS02", "GDAS20", "GDAS22"]

METHOD_LABELS = {
    "SDAS": "SDAS",
    "GDAS02": "GDAS-R",
    "GDAS20": "GDAS-M",
    "GDAS22": "GDAS-O",
}


METRICS = ["IIA", "Joint", "Replay_T", "Restore_T", "Recipient_T"]
METRIC_LABELS = {
    "IIA": "IIA", "Joint": "Joint",
    "Replay_T": r"Replay$_T$", "Restore_T": r"Restore$_T$",
    "Recipient_T": r"Recipient$_T$",
}
COLORS = ["#5B9BE8", "#6BC38A", "#ED9868", "#B39AEB"]
MARKERS = ["o", "s", "^", "D"]
LINESTYLES = ["--", "-", "-.", "-"]


def extract_tables(path):
    text = Path(path).read_text(encoding="utf-8")
    tables = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", text, re.S)
    results = {}
    seen = set()

    for table in tables:
        label = re.search(r"\\label\{tab:addition-(controlled|sensitive|invariance)-d(\d+)\}", table)
        if label is None:
            continue
        dataset, dim = label.group(1), int(label.group(2))
        if (dataset, dim) in seen:
            raise ValueError(f"Duplicate table: {dataset}, d={dim}")
        seen.add((dataset, dim))
        intervention = None
        methods = []

        for row in table.splitlines():
            row = row.strip()
            if "C intervention" in row:
                intervention = "C"
                continue
            if "T intervention" in row:
                intervention = "T"
                continue
            if "&" not in row:
                continue

            row = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", row)
            cells = [cell.strip() for cell in row.split("&")]
            metric = cells[0].replace(r"\_", "_")
            if metric == "Metric":
                methods = cells[1:-1]
                if len(methods) != len(METHODS) or set(methods) != set(METHODS):
                    raise ValueError(f"Unexpected methods: {methods}")
                continue
            if metric not in METRICS or intervention is None:
                continue
            if len(cells) != len(METHODS) + 2 or not methods:
                raise ValueError(f"Invalid row: {row}")

            for method, cell in zip(methods, cells[1:-1]):
                match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*\(\s*(\d+(?:\.\d+)?)\s*\)", cell)
                if match is None:
                    raise ValueError(f"Cannot parse {dataset}, d={dim}, {metric}, {method}: {cell}")
                mean, sd = map(float, match.groups())
                key = (dataset, dim, intervention, metric, method)
                if key in results:
                    raise ValueError(f"Duplicate result: {key}")
                if not 0 <= mean <= 100:
                    raise ValueError(f"Invalid accuracy: {key}: {mean}")
                results[key] = (mean, sd)

    # Fail explicitly rather than silently plotting incomplete curves.
    for dataset in DATASETS:
        for dim in DIMS:
            for intervention, metrics in [("C", METRICS), ("T", ["IIA", "Joint"])]:
                for metric in metrics:
                    for method in METHODS:
                        key = (dataset, dim, intervention, metric, method)
                        if key not in results:
                            raise ValueError(f"Missing result: {key}")
    print(f"Parsed {len(seen)} tables and {len(results)} mean/SD pairs.")
    return results


def plot_results(results, output, intervention="C", show_sd=False):
    metrics = METRICS if intervention == "C" else ["IIA", "Joint"]
    output = Path(output) / intervention
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "pdf.fonttype": 42, "ps.fonttype": 42})

    # Same y-axis limits for each metric across the three datasets.
    for metric in metrics:
        lower = []
        upper = []
        for dataset in DATASETS:
            for dim in DIMS:
                for method in METHODS:
                    mean, sd = results[(dataset, dim, intervention, metric, method)]
                    spread = sd if show_sd else 0
                    lower.append(mean - spread)
                    upper.append(mean + spread)
        lo, hi = min(lower), max(upper)
        pad = max(1.0, 0.08 * (hi - lo))
        ylim = (max(0, lo - pad), min(100, hi) + pad)

        for dataset in DATASETS:
            fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
            for i, method in enumerate(METHODS):
                means, sds = [], []
                for dim in DIMS:
                    mean, sd = results[(dataset, dim, intervention, metric, method)]
                    means.append(mean)
                    sds.append(sd)
                line, = ax.plot(DIMS, means, marker=MARKERS[i], linestyle=LINESTYLES[i],
                                color=COLORS[i], linewidth=2, markersize=6,
                                markeredgecolor="white", markeredgewidth=0.8, label=METHOD_LABELS[method],)
                if show_sd:
                    low = [max(0, m - s) for m, s in zip(means, sds)]
                    high = [min(100, m + s) for m, s in zip(means, sds)]
                    ax.fill_between(DIMS, low, high, color=line.get_color(), alpha=0.12)

            ax.set_xscale("log", base=2)
            ax.set_xticks(DIMS, labels=[str(d) for d in DIMS])
            ax.set_ylim(*ylim)
            ax.set_xlabel("Subspace dimension")
            ax.set_ylabel(f"{METRIC_LABELS[metric]} accuracy (%)")
            # ax.set_title(dataset.capitalize())
            ax.set_title(f"{dataset.capitalize()} test set", fontsize=14)
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
            name = f"{dataset}_{metric.lower()}"
            # No bbox_inches='tight': preserve the square canvas.
            fig.savefig(output / f"addition_{name}_ablatedims.png", dpi=200)
            fig.savefig(output / f"addition_{name}_ablatedims.pdf", dpi=200)
            plt.close(fig)
            print(f"Saved {intervention}/{name}.png and .pdf")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="addition_tables.txt")
    parser.add_argument("--output", default="figures/addition/dim_ablation")
    parser.add_argument("--intervention", choices=["C", "T", "both"], default="C")
    parser.add_argument("--sd", action="store_true", help="Show mean +/- SD bands")
    args = parser.parse_args()

    results = extract_tables(args.input)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "extracted_results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "dim", "intervention", "metric", "method", "mean", "sd"])
        for key, values in sorted(results.items()):
            writer.writerow([*key, *values])

    interventions = ["C", "T"] if args.intervention == "both" else [args.intervention]
    for intervention in interventions:
        plot_results(results, output, intervention, args.sd)


if __name__ == "__main__":
    main()
