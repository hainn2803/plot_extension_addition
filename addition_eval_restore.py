#!/usr/bin/env python3
"""Re-evaluate C -> T restoration only, using saved Addition DAS handles."""

import argparse
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

from addition_gradual_snapshot import normalize_pairs, validate_gradual_pair_snapshot
from addition_mask_pipeline import SDAS_PAIRS
from addition_pipeline_utils import (
    file_hash, gradual_paths, handle_paths, json_digest, load_checkpoint,
    read_json, write_csv, write_json,
)

METHODS = {"SDAS": ("sdas", 0, 0), "GDAS-R": ("gdas_02", 0, 2), "GDAS-O": ("gdas_22", 2, 2)}
REGIMES = {"controlled": ("C_only",), "sensitive": ("C_only", "C_T"),
           "invariance": ("C_invariance",)}
FAMILIES = ("C_only", "C_T", "C_invariance")
VERSION = "addition_restore_effective_c_v1"


def run_root(dim):
    return Path(f"runs_addition_controlled_c{dim}_t{dim}_fixed")


def check_all(seed):
    """List actual checkpoint directories and check every required pair, without Gemma."""
    failed = []
    for dim in (32, 64, 128, 256):
        root = run_root(dim)
        selection = root / "fixed_selection.json"
        if selection.exists() and normalize_pairs(read_json(selection)["pairs"]) != normalize_pairs(SDAS_PAIRS):
            failed.append(f"Unexpected layer grid in {selection}")
        for method, (prefix, _, _) in METHODS.items():
            run = root / f"{prefix}_seed_{seed}"
            directory = (run / "trained_handles").resolve()
            try:
                checkpoint_plan({method: run}, normalize_pairs(SDAS_PAIRS))
            except (OSError, RuntimeError, KeyError, ValueError) as exc:
                print(f"[missing/invalid] {method} {directory}")
                failed.append(str(exc))
            else:
                print(f"[27/27] {method} {directory}")
    if failed:
        raise SystemExit("\n".join(failed))


def eligible_indices(family, base, target, clean, patched):
    """Indices into the original TEST bank, before any restoration is performed."""
    if family == "C_invariance":
        # Same-value interventions test final output stability on *all* pairs.
        if base != target:
            raise ValueError("Invariance targets must equal the base answers")
        return list(range(len(base)))
    if family not in ("C_only", "C_T"):
        raise ValueError(f"Unknown C intervention family: {family}")
    return [i for i, (y, cf, y0, yc) in enumerate(zip(base, target, clean, patched, strict=True))
            if y0 == y and cf != y and yc == cf]


def regime_rows(families):
    """Pool counts before dividing, including when a stratum has no successes."""
    for regime, names in REGIMES.items():
        groups = [families[name] for name in names]
        n = sum(len(g["eligible_indices"]) for g in groups)
        successes = sum(g["n_restored"] for g in groups)
        yield dict(regime=regime,
                   denominator="all" if regime == "invariance" else "successful_C_change",
                   n_total=sum(g["n_total"] for g in groups), n_eligible=n,
                   n_restored=successes, restore_pct=100 * successes / n if n else None)


def summarize(rows):
    """One observation per valid layer configuration, not per example."""
    groups = {}
    for r in rows:
        # DBM is indexed by regularization and feature basis, not a fixed DAS rank.
        fields = ("dbm_lambda", "basis") if "dbm_lambda" in r else ("dim",)
        key = tuple((k, r[k]) for k in (*fields, "seed", "method", "regime", "denominator"))
        groups.setdefault(key, []).append(r)
    for identity, group in groups.items():
        scores = [r["restore_pct"] for r in group if r["restore_pct"] is not None]
        yield dict(identity, configs=len(group), valid_configs=len(scores),
                   n_total=sum(r["n_total"] for r in group),
                   n_eligible=sum(r["n_eligible"] for r in group),
                   n_restored=sum(r["n_restored"] for r in group),
                   mean_pct=mean(scores) if scores else None,
                   sd_pp=stdev(scores) if len(scores) > 1 else None)


def saved_banks(args, roots):
    """Prefer the original evaluation's examples, shared by all methods."""
    if args.test_pairs:
        candidates = [args.test_pairs]
    else:
        candidates = [p for root in roots for p in sorted(root.glob("eval_configs_all_*/test_pairs.json"))]
    selected = None
    for path in candidates:
        data = read_json(path)
        if not args.test_pairs and "C_invariance" not in data:
            continue
        settings_file = path.parent / "settings.json"
        if settings_file.exists():
            settings = read_json(settings_file)
            if settings["seed"] != args.seed or settings["test_pairs_sha256"] != json_digest(data):
                raise ValueError(f"Wrong seed or altered TEST pairs at {path}")
        banks = {name: data[name] for name in FAMILIES}
        if not all(banks.values()) or len(banks["C_invariance"]) != args.invariance_size:
            if not args.test_pairs:
                continue
            raise ValueError(f"Empty TEST banks or unexpected invariance size at {path}")
        if selected is not None and selected != banks:
            raise ValueError("Conflicting saved TEST banks. Specify --test-pairs explicitly.")
        selected = banks
    return selected


def load_test_banks(args, model, tokenizer, prefix, saved):
    from addition_data_load import read_jsonl
    from addition_eval_all import invariance_rows, with_targets

    if saved is None:
        # Read only the two filtered TEST files. Never rebuild the training cache.
        cache = args.cache_dir
        manifest = read_json(cache / "manifest.json")
        if (manifest["model"] != str(model.config._name_or_path)
                or manifest["max_new_tokens"] != args.max_new_tokens
                or manifest["raw_files"]["test"] != file_hash(args.data_dir / "test.jsonl")):
            raise ValueError(f"Incompatible TEST data/model in {cache}")
        saved = {f: read_jsonl(cache / f"test_{f}.jsonl") for f in ("C_only", "C_T")}
        saved["C_invariance"] = invariance_rows(args, model, tokenizer, prefix)["C"]
    for name in ("C_only", "C_T"):
        saved[name] = [with_targets(row, name) for row in saved[name]]
        if not saved[name]:
            raise ValueError(f"Empty TEST bank: {name}")
    for r in saved["C_invariance"]:
        if (r["pair_type"] != "C_invariance" or r["base_C"] != r["source_C"]
                or r["base_Y"] % 10 != r["source_Y"] % 10
                or r["Y_after_C_intervene"] != r["base_Y"]
                or r["base_input"] == r["source_input"]):
            raise ValueError("Invalid same-ones C invariance pair")
    return saved


def checkpoint_plan(roots, pairs):
    """Validate the frozen upstream dependency before launching inference."""
    hashes = {}
    plan = []
    for method, root in roots.items():
        for c, t in pairs:
            if method == "SDAS":
                cp = handle_paths(root, "C", c)[0]
            else:
                validate_gradual_pair_snapshot(root, c, t)
                cp = gradual_paths(root, c, t)[0]
            tp = handle_paths(root, "T", t)[0]
            for path in (cp, tp):
                if path not in hashes:
                    hashes[path] = file_hash(path)
            plan.append((method, c, t, cp, tp, hashes[cp], hashes[tp]))
    return plan


def bases_for(args, method, c, t, cp, tp, device):
    from addition_das import load_handle

    gradual = method != "SDAS"
    c_ckpt = load_checkpoint(cp, "C", c, "gradual" if gradual else "standard", t if gradual else None)
    t_ckpt = load_checkpoint(tp, "T", t, "standard")
    for path, ckpt in ((cp, c_ckpt), (tp, t_ckpt)):
        if (ckpt["seed"] != args.seed or ckpt["subspace_dim"] != args.dim
                or ckpt["basis"].shape[1] != args.dim):
            raise ValueError(f"Unexpected seed or dimension at {path}")
    if (c_ckpt["lambda_med"], c_ckpt["lambda_readout"]) != METHODS[method][1:]:
        raise ValueError(f"Wrong coefficients for {method} at {cp}")
    return load_handle(c_ckpt, device), load_handle(t_ckpt, device)


def make_evaluator(args, model, tokenizer, prefix, families):
    """Keep clean outputs and unpatched layer states on CPU across methods."""
    from addition_das import collect_layer_states
    from addition_data_load import build_pair_bank
    from addition_train_standard_grid import run_c_restoration, run_free_generation, score_sequences

    bs, cap = args.eval_batch_size, args.generation_cap
    banks = {f: build_pair_bank(tokenizer, rows, "C", prefix) for f, rows in families.items()}
    base = {f: [r["base_Y"] for r in rows] for f, rows in families.items()}

    @lru_cache(maxsize=None)
    def states(f, side, layer):
        bank = banks[f]
        return collect_layer_states(model, bank[side + "_input_ids"], bank[side + "_attention_mask"],
                                    bank[side + "_positions"], layer, bs)

    @lru_cache(maxsize=None)
    def clean(f):
        ids = run_free_generation(model, banks[f], None, None, None, tokenizer, bs, cap)
        return score_sequences(ids, base[f], tokenizer)[1]

    # SDAS reuses its C handle across T layers. GDAS learns a distinct C for each T.
    direct = {}

    def evaluate(c, t, c_path, qc, qt):
        results = {}
        for f, bank in banks.items():
            src = states(f, "source", c)
            patched = None
            if f != "C_invariance":
                key = (f, c_path)
                if key not in direct:
                    ids = run_free_generation(model, bank, src, qc, c, tokenizer, bs, cap)
                    direct[key] = score_sequences(ids, bank["target_y"], tokenizer)[1]
                patched = direct[key]
            idx = eligible_indices(f, base[f], bank["target_y"].tolist(),
                                   clean(f) if patched is not None else None, patched)
            restored = []
            if idx:
                # Index every donor and base with the same indices, retaining left padding.
                sub = {key: bank[key][idx] for key in
                       ("base_input_ids", "base_attention_mask", "base_positions")}
                ids = run_c_restoration(model, sub, src[idx], qc, c, states(f, "base", t)[idx],
                                        qt, t, tokenizer, bs, cap)
                restored = score_sequences(ids, [base[f][i] for i in idx], tokenizer)[1]
            results[f] = dict(n_total=len(base[f]), eligible_indices=idx,
                              n_restored=sum(y == base[f][i] for i, y in zip(idx, restored, strict=True)),
                              clean_predictions=clean(f) if patched is not None else None,
                              patched_predictions=patched, restored_predictions=restored)
        return results

    return evaluate


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--method", choices=METHODS, help="One trained method per job")
    parser.add_argument("--result-root", type=Path, help="Parent of sdas_seed_N and gdas_*_seed_N")
    parser.add_argument("--selection", type=Path, help="Override fixed_selection.json")
    parser.add_argument("--output-dir", type=Path, default=Path("results_addition_restore"))
    parser.add_argument("--test-pairs", type=Path, help="Exact eval_configs_all_*/test_pairs.json")
    parser.add_argument("--data-dir", type=Path, default=Path("addition_controlled_data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("addition_filtered_cache"))
    parser.add_argument("--invariance-size", type=int, default=400)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=4)
    parser.add_argument("--generation-cap", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true", help="Recompute only this restoration evaluation")
    parser.add_argument("--check", action="store_true", help="Check paths and frozen T dependencies on CPU")
    parser.add_argument("--check-all", action="store_true", help="Locate checkpoints for all four dimensions")
    a = parser.parse_args(argv)
    if min(a.dim, a.invariance_size, a.eval_batch_size, a.max_new_tokens, a.generation_cap) < 1 or a.seed < 0:
        parser.error("Expected positive sizes and a nonnegative seed")
    if a.check_all:
        return a
    if a.method is None:
        parser.error("--method is required unless using --check-all")
    if a.result_root is None:
        a.result_root = run_root(a.dim)
    a.out = a.output_dir / f"d{a.dim}" / f"seed_{a.seed}" / a.method
    a.invariance_cache = a.out / "invariance_cache"
    return a


def main(argv=None, *, loaded=None):
    args = parse_args(argv)
    if args.check_all:
        return check_all(args.seed)
    selection = args.selection or args.result_root / "fixed_selection.json"
    grid = read_json(selection)["pairs"] if args.selection or selection.exists() else SDAS_PAIRS
    pairs = normalize_pairs(grid)
    if not pairs or len(pairs) != len(grid):
        raise ValueError(f"Empty or duplicate layer pairs in {selection}")
    roots = {m: args.result_root / f"{METHODS[m][0]}_seed_{args.seed}" for m in METHODS}
    plan = checkpoint_plan({args.method: roots[args.method]}, pairs)
    saved = saved_banks(args, roots.values())
    if saved is None:
        for path in [args.cache_dir / name for name in
                     ("manifest.json", "test_C_only.jsonl", "test_C_T.jsonl")] + [args.data_dir / "test.jsonl"]:
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. You can also provide --test-pairs.")
    print(f"[restore] d={args.dim} seed={args.seed} {args.method} x {len(pairs)} pairs, "
          f"TEST from {'saved evaluation' if saved else 'filtered cache'}", flush=True)
    if args.check:
        return

    from addition_data_load import get_answer_prefix_ids
    from addition_neural_network import load_gemma_model

    model, tokenizer = loaded if loaded is not None else load_gemma_model(args.device)
    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    prefix = get_answer_prefix_ids(tokenizer)
    families = load_test_banks(args, model, tokenizer, prefix, saved)
    settings = dict(version=VERSION, dim=args.dim, seed=args.seed, method=args.method,
                    model=str(model.config._name_or_path), revision=getattr(model.config, "_commit_hash", None),
                    tokenizer=tokenizer.name_or_path, prefix_ids=prefix, batch_size=args.eval_batch_size,
                    generation_cap=args.generation_cap, test_pairs_sha256=json_digest(families),
                    pairs=[list(pair) for pair in pairs])
    settings_file = args.out / "settings.json"
    if settings_file.exists() and read_json(settings_file) != settings:
        raise ValueError(f"Different evaluation settings at {args.out}. Use a separate --output-dir.")
    write_json(settings_file, settings)
    write_json(args.out / "test_pairs.json", families)
    evaluate = make_evaluator(args, model, tokenizer, prefix, families)
    device = next(model.parameters()).device
    rows = []
    for i, (method, c, t, cp, tp, chash, thash) in enumerate(plan, 1):
        identity = dict(dim=args.dim, seed=args.seed, method=method, C_layer=c, T_layer=t)
        signature = dict(**identity, settings=json_digest(settings), C_sha256=chash, T_sha256=thash)
        path = args.out / f"T_L{t}__C_L{c}.json"
        cached = path.is_file() and not args.force
        if cached:
            result = read_json(path)
            if result["signature"] != signature:
                raise ValueError(f"Checkpoint changed for {path}. Use --force to recompute.")
        else:
            qc, qt = bases_for(args, method, c, t, cp, tp, device)
            result = dict(signature=signature, families=evaluate(c, t, cp, qc, qt))
            write_json(path, result)
        scores = list(regime_rows(result["families"]))
        rows.extend(dict(**identity, **r) for r in scores)
        counts = " ".join(f"{r['regime']}={r['n_restored']}/{r['n_eligible']}" for r in scores)
        print(f"[{i}/{len(plan)}] {method} C{c}->T{t} {counts}" + (" (cached)" if cached else ""), flush=True)

    write_csv(args.out / "per_config.csv", rows)
    write_csv(args.out / "summary.csv", list(summarize(rows)))
    print(f"[saved] {args.out}/summary.csv")


if __name__ == "__main__":
    main()
