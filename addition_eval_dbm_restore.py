#!/usr/bin/env python3
"""Re-evaluate only C -> T Restore for an existing Addition DBM lambda/basis run."""

import argparse
from functools import lru_cache
from itertools import product
import os
from pathlib import Path

from addition_eval_restore import FAMILIES, VERSION, load_test_banks, make_evaluator, regime_rows, summarize
from addition_mask_pipeline import SDAS_LAYERS, SDAS_PAIRS
from addition_pipeline_utils import handle_paths, load_checkpoint, read_json, write_csv, write_json
from read_addition_dbm_lambda import BASES, LAMBDAS


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--lambda", type=float, dest="lam", choices=LAMBDAS, required=True)
    p.add_argument("--basis", choices=[*BASES, "pca"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--result-root", type=Path, default=Path("results_addition_dbm_lambda"))
    p.add_argument("--output-dir", type=Path, default=Path("results_addition_dbm_restore"))
    p.add_argument("--test-pairs", type=Path, default=os.getenv("ADDITION_RESTORE_TEST_PAIRS") or None)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--generation-cap", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--check", action="store_true", help="Locate all handles and TEST data without loading Gemma")
    p.add_argument("--force", action="store_true", help="Recompute the entire selected job")
    a = p.parse_args(argv)
    if a.seed < 0 or min(a.generation_cap, a.eval_batch_size) < 1:
        p.error("Expected a nonnegative seed and positive generation cap and batch size")
    if a.basis == "pca":
        a.basis = "pca_std_rfull"
    run = Path(f"lambda_{a.lam:g}") / a.basis / f"dbm_seed_{a.seed}"
    a.run, a.out = a.result_root / run, a.output_dir / run
    if a.run.resolve() == a.out.resolve():
        p.error("Choose a different output directory to keep the original training summary intact")
    return a


def test_bank_path(args):
    # Resume with the saved ordering so that cached indices still identify the same donors.
    prior = args.out / "test_pairs.json"
    if not args.force and prior.is_file():
        return prior
    if args.test_pairs is not None:
        return args.test_pairs
    # Use the same bank for every lambda and basis, including DBM-only installations.
    sdas = args.result_root.parent / "results_addition_restore" / "d64" / f"seed_{args.seed}" / "SDAS"
    if (sdas / "test_pairs.json").is_file():
        return sdas / "test_pairs.json"
    for lam, basis in product(LAMBDAS, BASES):
        root = args.result_root / f"lambda_{lam:g}" / basis / f"dbm_seed_{args.seed}"
        for path in sorted(root.glob("eval_configs_all_*/test_pairs.json")):
            data = read_json(path)
            if all(data.get(f) for f in FAMILIES):
                return path
    raise FileNotFoundError("No saved Addition TEST pairs. Set ADDITION_RESTORE_TEST_PAIRS to test_pairs.json.")


def inputs(args):
    handles = {(var, layer): handle_paths(args.run, var, layer)[0]
               for var, layers in SDAS_LAYERS.items() for layer in layers}
    missing = [str(path) for path in handles.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing DBM checkpoints:\n" + "\n".join(missing))
    path = test_bank_path(args)
    data = read_json(path)
    if any(not isinstance(data.get(f), list) or not data[f] for f in FAMILIES):
        raise ValueError(f"Expected nonempty C_only, C_T and C_invariance TEST pairs in {path}")
    print(f"[Restore] DBM lambda={args.lam:g} basis={args.basis} seed={args.seed} "
          f"{len(handles)} handles, {len(SDAS_PAIRS)} pairs, TEST={path}", flush=True)
    return handles, path, {f: data[f] for f in FAMILIES}


def main(argv=None, *, loaded=None):
    args = parse_args(argv)
    paths, source, saved = inputs(args)
    if args.check:
        return

    from addition_das import load_handle
    from addition_data_load import get_answer_prefix_ids
    from addition_neural_network import load_gemma_model

    model, tokenizer = loaded if loaded is not None else load_gemma_model(args.device)
    model.eval()
    device = next(model.parameters()).device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prefix = get_answer_prefix_ids(tokenizer)
    families = load_test_banks(args, model, tokenizer, prefix, saved)
    evaluate = make_evaluator(args, model, tokenizer, prefix, families)
    identity = dict(dbm_lambda=args.lam, basis=args.basis, seed=args.seed, method="dbm")
    if source != args.out / "test_pairs.json":
        write_json(args.out / "test_pairs.json", families)
        write_json(args.out / "settings.json", dict(
            **identity, version=VERSION, training_root=str(args.run), test_pairs_source=str(source),
            model=str(model.config._name_or_path), generation_cap=args.generation_cap,
            batch_size=args.eval_batch_size, pairs=SDAS_PAIRS))

    @lru_cache(maxsize=None)
    def handle(var, layer):
        path = paths[var, layer]
        ckpt = load_checkpoint(path, var, layer, "dbm")
        basis = "pca" if args.basis == "pca_std_rfull" else args.basis
        if (ckpt["seed"] != args.seed or ckpt.get("feature_basis", "native") != basis
                or ckpt["dbm_lambda"] != args.lam):
            raise ValueError(f"Unexpected DBM seed, basis or lambda at {path}")
        # Native and PCA use the saved linear basis. SAE uses the frozen dictionary and gate.
        return load_handle(ckpt, device)

    rows = []
    for i, pair in enumerate(SDAS_PAIRS, 1):
        c, t = pair["C_layer"], pair["T_layer"]
        config = dict(**identity, **pair)
        path = args.out / f"T_L{t}__C_L{c}.json"
        if path.is_file() and not args.force:
            result = read_json(path)
        else:
            scores = evaluate(c, t, paths["C", c], handle("C", c), handle("T", t))
            result = dict(config=config, families=scores)
            write_json(path, result)
        metrics = list(regime_rows(result["families"]))
        rows.extend(dict(**config, **r) for r in metrics)
        counts = " ".join(f"{r['regime']}={r['n_restored']}/{r['n_eligible']}" for r in metrics)
        print(f"[{i}/{len(SDAS_PAIRS)}] DBM C{c}->T{t} {counts}", flush=True)
    write_csv(args.out / "per_config.csv", rows)
    write_csv(args.out / "summary.csv", list(summarize(rows)))
    print(f"[saved] {args.out}/summary.csv")


if __name__ == "__main__":
    main()
