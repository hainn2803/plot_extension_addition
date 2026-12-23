"""Fit PLOT/DBM, use CAL-selected or fixed SDAS pairs, then run all TEST regimes."""

import argparse
from pathlib import Path
from statistics import mean

from addition_pipeline_utils import (
    MASK_METHODS, file_hash, handle_paths, read_json, write_csv, write_json,
)
from addition_select_promising_layers import rows_from_csv, select_standard


# Same variable-specific layers and ordering as run_addition_selected_all.sh.
SDAS_LAYERS = {"C": list(range(16, 23)), "T": list(range(18, 24))}
SDAS_PAIRS = [dict(C_layer=c, T_layer=t) for t in SDAS_LAYERS["T"]
              for c in SDAS_LAYERS["C"] if c < t]


def run_dir(args, method, seed):
    folder = "plot_uot" if method == "plot" else method
    return args.result_root / f"{folder}_seed_{seed}"


def check_basis(args, manifest):
    if (manifest.get("feature_basis", "native") != args.feature_basis
            or manifest.get("pca_rank") != args.pca_rank):
        raise ValueError("Feature basis or PCA rank does not match training")
    if manifest.get("variable_layers") != getattr(args, "variable_layers", None):
        raise ValueError("Layer grid does not match training")
    if getattr(args, "sdas27", False):
        if (manifest["params"]["dbm_regularization"] != args.dbm_regularization or
                (args.feature_basis == "pca" and manifest.get("pca_mode") != "standardized_full")):
            raise ValueError("DBM lambda or PCA mode does not match training")


def calibration_selection(args, method):
    """One common grid across requested seeds for this method, never average partial sweeps."""
    reference = None
    scores = {}
    for seed in args.seeds:
        root = run_dir(args, method, seed)
        manifest = read_json(root / "run_manifest.json")
        check_basis(args, manifest)
        if manifest.pop("seed") != seed or manifest["method"] != method:
            raise ValueError(f"Wrong seed/method in {root}")
        if reference is not None and reference != manifest:
            raise ValueError("Cannot pool different layer grids, training settings or data across seeds")
        reference = manifest
        if method == "plot":
            coarse = read_json(root / "coarse_layers.json")
            shortlist = coarse["shortlist"]
            n = min(len(manifest["layers"]), manifest["params"]["plot_layer_top_k"])
            if coarse["layers"] != manifest["layers"] or any(
                len(shortlist[v]) != n or len(set(shortlist[v])) != n
                or not set(shortlist[v]).issubset(manifest["layers"]) for v in ("C", "T")
            ):
                raise ValueError(f"Invalid UOT shortlist in {root}")
        elif getattr(args, "sdas27", False):
            shortlist = SDAS_LAYERS
        else:
            shortlist = {v: manifest["layers"] for v in ("C", "T")}
        expected = {(v, layer) for v in ("C", "T") for layer in shortlist[v]}
        for row in rows_from_csv(root / "summary.csv"):
            key = row["variable"], int(row["layer"])
            score = float(row["cal_iia"])
            if getattr(args, "sdas27", False) and float(row["dbm_lambda"]) != args.dbm_regularization:
                raise ValueError(f"Incorrect DBM lambda at {key} in {root}")
            if int(row["seed"]) != seed or key not in expected or not 0 <= score <= 1:
                raise ValueError(f"Invalid or duplicate CAL row in {root}: {row}")
            expected.remove(key)
            for path in handle_paths(root, *key):
                if not path.is_file():
                    raise FileNotFoundError(path)
            scores.setdefault(key, []).append(score)
        if expected:
            raise ValueError(f"Incomplete CAL sweep in {root}: missing {sorted(expected)}")

    summary = [dict(variable=v, layer=layer, cal_iia=mean(values), n_seeds=len(values))
               for (v, layer), values in sorted(scores.items()) if len(values) == len(args.seeds)]
    if getattr(args, "sdas27", False):
        # CAL chooses each checkpoint's epoch only. Do not filter this grid by DBM IIA.
        return dict(method=method, seeds=args.seeds, layers=SDAS_LAYERS, pairs=SDAS_PAIRS,
                    selection_source="fixed_sdas27", threshold_pct=None,
                    feature_basis=args.feature_basis, dbm_lambda=args.dbm_regularization), summary
    common = {v: [r["layer"] for r in summary if r["variable"] == v] for v in ("C", "T")}
    if not all(common.values()):
        raise ValueError(f"No common shortlisted layers across seeds: {common}")
    choice = select_standard(summary, args.threshold_pct)
    if not choice["pairs"]:
        raise ValueError(f"{method}: no C<T pairs within {args.threshold_pct} pp. "
                         f"Inspect controlled CAL scores and selected layers: {choice['layers']}")
    choice.update(method=method, seeds=args.seeds, threshold_pct=args.threshold_pct,
                  calibration_split="validation", selection_source="mean_controlled_cal_iia",
                  evaluated_layers=reference["layers"])
    if method == "plot":
        choice.update(coarse_search_layers=reference["layers"], common_shortlist=common,
                      evaluated_layers=sorted(set(common["C"] + common["T"])))
    return choice, summary


def select_layers(args, method):
    choice, summary = calibration_selection(args, method)
    for seed in args.seeds:
        root = run_dir(args, method, seed)
        write_csv(root / "cal_mean.csv", summary)
        write_csv(root / f"selected_layers_{method}.csv", choice["pairs"])
        write_json(root / f"selected_layers_{method}.json", choice)
    print(f"[{method} CAL] {choice['layers']} => {len(choice['pairs'])} C<T pairs", flush=True)
    return choice


def evaluate(args, method, seed, loaded):
    from addition_eval_all import main as eval_all

    root = run_dir(args, method, seed)
    manifest = read_json(root / "run_manifest.json")
    check_basis(args, manifest)
    if args.sdas27:
        selected = read_json(root / "selected_layers_dbm.json")
        if (selected["pairs"] != SDAS_PAIRS or selected.get("dbm_lambda") != args.dbm_regularization
                or selected.get("feature_basis") != args.feature_basis):
            raise ValueError(f"Stale fixed SDAS selection in {root}")
    if (manifest["method"] != method or manifest["seed"] != seed
            or manifest["data"]["model"] != str(loaded[0].config._name_or_path)
            or args.generation_cap != manifest["generation_cap"]
            or args.max_new_tokens != manifest["data"]["max_new_tokens"]):
        raise ValueError(f"Evaluation settings do not match {root}")
    for split, sha in manifest["data"]["raw_files"].items():
        if file_hash(args.data_dir / f"{split}.jsonl") != sha:
            raise ValueError(f"Evaluation dataset differs from training: {split}")
    eval_all([
        "--method", method, "--result-dir", str(root), "--seed", str(seed),
        "--test-pair-mode", "all", "--device", args.device,
        "--data-dir", str(args.data_dir), "--cache-dir", str(args.cache_dir),
        "--max-new-tokens", str(args.max_new_tokens), "--generation-cap", str(args.generation_cap),
        "--eval-batch-size", str(args.eval_batch_size), "--invariance-size", str(args.invariance_size),
        "--invariance-cache", str(args.invariance_cache),
    ], loaded=loaded)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--stage", choices=("all", "train", "select", "eval"), default="all")
    p.add_argument("--methods", nargs="+", choices=MASK_METHODS)
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--feature-basis", choices=("native", "pca", "sae"), default="native")
    p.add_argument("--sdas27", action="store_true",
                   help="DBM on the 27 fixed SDAS C<T pairs. PCA uses per-variable standardized full rank.")
    p.add_argument("--pca-rank", type=int, help="PCs per layer (default 512, fixed full rank with --sdas27)")
    p.add_argument("--layers", default="all", help="all, comma-separated or half-open range e.g. 0:26")
    p.add_argument("--threshold-pct", type=float, default=5., help="CAL window in percentage points")
    p.add_argument("--result-root", type=Path, default=Path("results_addition_masks"))
    p.add_argument("--data-dir", type=Path, default=Path("addition_controlled_data"))
    p.add_argument("--cache-dir", type=Path, default=Path("addition_filtered_cache"))
    p.add_argument("--invariance-cache", type=Path, default=Path("results_addition_invariance_same_ones"))
    p.add_argument("--invariance-size", type=int, default=400)
    p.add_argument("--max-new-tokens", type=int, default=4)
    p.add_argument("--generation-cap", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--eval-batch-size", type=int, default=32)
    dbm = p.add_argument_group("DBM")
    dbm.add_argument("--train-batch-size", type=int, default=32)
    dbm.add_argument("--epochs", type=int, help="10 for --sdas27, otherwise 20")
    dbm.add_argument("--lr", type=float, default=0.01)
    dbm.add_argument("--dbm-regularization", type=float, default=0.)
    plot = p.add_argument_group("PLOT")
    plot.add_argument("--plot-layer-top-k", type=int, default=6,
                      help="Stage A UOT layer shortlist size per variable")
    plot.add_argument("--plot-layer-epsilon", type=float, default=0.5)
    plot.add_argument("--plot-layer-betas", type=float, nargs="+", default=[0.1, 0.3, 1., 3.],
                      help="Stage A neural KL penalties selected by full-layer CAL IIA")
    widths = plot.add_mutually_exclusive_group()
    widths.add_argument("--plot-block-size", type=int, default=16)
    widths.add_argument("--plot-block-sizes", type=int, nargs="+",
                        help="Cross these Stage B widths with every top-k and strength")
    plot.add_argument("--reuse-coarse-root", type=Path,
                      help="Read matching Stage A results from this previous result root")
    plot.add_argument("--plot-top-k", nargs="+", type=int, default=[4])
    plot.add_argument("--plot-strengths", nargs="+", type=float, default=[0.5, 1., 2., 4., 8., 16.])
    plot.add_argument("--plot-epsilon", type=float, default=1.)
    plot.add_argument("--plot-beta", type=float, help="Optional neural KL penalty for one-sided UOT")
    plot.add_argument("--plot-signature-mode", default="family_label_delta_norm",
                      choices=("family_label_delta_norm", "transition_label_delta_norm"))
    plot.add_argument("--plot-train-size", type=int, default=0,
                      help="Optional seed-specific cap per controlled TRAIN family (0 = all)")
    args = p.parse_args(argv)
    dbm_only = args.sdas27 or args.feature_basis == "sae"
    args.methods = args.methods or (["dbm"] if dbm_only else list(MASK_METHODS))
    args.seeds = args.seeds or ([0] if args.sdas27 else list(range(5)))
    if args.epochs is None:
        args.epochs = 10 if args.sdas27 else 20
    if dbm_only and args.methods != ["dbm"]:
        p.error("The fixed SDAS grid and Gemma Scope SAE are available for DBM only")
    if not 0 <= args.dbm_regularization < float("inf"):
        p.error("--dbm-regularization must be finite and nonnegative")
    args.variable_layers = SDAS_LAYERS if args.sdas27 else None
    if args.plot_block_sizes is None:
        del args.plot_block_sizes  # Preserve single-width run manifests.
    else:
        if min(args.plot_block_sizes) < 1:
            p.error("PLOT block sizes must be positive")
        args.plot_block_sizes = list(dict.fromkeys(args.plot_block_sizes))
        args.plot_block_size = args.plot_block_sizes[0]
    if args.sdas27:
        if args.layers != "all" or args.pca_rank is not None:
            p.error("--sdas27 fixes the layer grid and uses full rank for PCA")
        args.layers = ",".join(map(str, sorted(set().union(*SDAS_LAYERS.values()))))
        if args.result_root == Path("results_addition_masks"):
            args.result_root = Path("results_addition_dbm_lambda") / f"lambda_{args.dbm_regularization:g}"
        args.result_root /= "pca_std_rfull" if args.feature_basis == "pca" else args.feature_basis
    elif args.feature_basis == "pca":
        if args.pca_rank is None:
            args.pca_rank = 512
        if args.pca_rank < 1:
            p.error("--pca-rank must be positive")
        args.result_root = args.result_root / f"pca_r{args.pca_rank}"
        if args.reuse_coarse_root is not None:
            args.reuse_coarse_root /= f"pca_r{args.pca_rank}"
    elif args.pca_rank is not None:
        p.error("--pca-rank requires --feature-basis pca")
    elif args.feature_basis == "sae":
        args.result_root /= "sae"
    if len(set(args.methods)) != len(args.methods):
        p.error("Provide each method only once")
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        p.error("Use distinct nonnegative seeds")
    if not 0 <= args.threshold_pct <= 100:
        p.error("--threshold-pct must be in [0,100]")
    if min(args.train_batch_size, args.eval_batch_size, args.generation_cap, args.max_new_tokens,
           args.epochs, args.invariance_size, args.plot_block_size, *args.plot_top_k) < 1:
        p.error("Sizes, epochs and top-k must be positive")
    if args.plot_layer_top_k < 1 or not all(
            0 < x < float("inf") for x in (args.plot_layer_epsilon, *args.plot_layer_betas)):
        p.error("Stage A requires positive top-k, epsilon and finite positive betas")
    if args.plot_train_size < 0:
        p.error("--plot-train-size cannot be negative")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.stage != "select":
        from addition_neural_network import load_gemma_model
        model, tokenizer = load_gemma_model(args.device)
        model.eval().requires_grad_(False)
    if args.stage in ("all", "train"):
        from addition_mask_training import build_banks, controlled_data, train_run
        rows, sig = controlled_data(model, tokenizer, args)
        banks, prefix = build_banks(tokenizer, rows)
        for method in args.methods:
            for seed in args.seeds:
                train_run(model, tokenizer, args, run_dir(args, method, seed),
                          method, seed, rows, sig, banks, prefix)
    if args.stage in ("all", "select"):
        for method in args.methods:
            select_layers(args, method)
    if args.stage in ("all", "eval"):
        for method in args.methods:
            for seed in args.seeds:
                evaluate(args, method, seed, (model, tokenizer))


if __name__ == "__main__":
    main()
