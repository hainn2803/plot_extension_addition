"""Train and evaluate Addition GDBM on the DBM native calibration grid."""

import argparse
from pathlib import Path

from addition_gradual_snapshot import copy_immutable, validate_gradual_pair_snapshot
from addition_mask_pipeline import calibration_selection
from addition_pipeline_utils import (
    GDBM_METHODS, file_hash, gradual_paths, handle_paths, json_digest,
    load_checkpoint, read_json, write_csv, write_json,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--variant", choices=GDBM_METHODS, default="gdbm_r")
    p.add_argument("--coef", type=int, choices=(1, 2), default=1)
    p.add_argument("--feature-basis", choices=("native", "hybrid", "pca"), default="native",
                   help="C/T coordinates: native/native, PCA/native, or PCA/PCA")
    p.add_argument("--pca-rank", type=int)
    p.add_argument("--stage", choices=("all", "train", "eval"), default="all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check", action="store_true", help="Validate the plan without loading Gemma")
    p.add_argument("--force", action="store_true", help="Recompute TEST metrics")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--train-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=.01)
    p.add_argument("--dbm-regularization", type=float, default=0.)
    p.add_argument("--invariance-size", type=int, default=400)
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-dir", type=Path, default=Path("addition_controlled_data"))
    p.add_argument("--baseline-root", type=Path, default=Path("results_addition_masks"))
    p.add_argument("--result-root", type=Path, default=Path("results_addition_gdbm"))
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--selection", type=Path, help="Use an explicit DBM selection JSON")
    choice.add_argument("--selection-seeds", nargs="+", type=int,
                        help="Recompute the grid from native DBM mean CAL IIA, without writing to DBM")
    p.add_argument("--threshold-pct", type=float, help="CAL window in percentage points (default 5)")
    a = p.parse_args(argv)
    if a.seed < 0 or min(a.epochs, a.train_batch_size, a.invariance_size) < 1:
        p.error("Expected a nonnegative seed and positive sizes")
    if not (0 < a.lr < float("inf") and 0 <= a.dbm_regularization < float("inf")):
        p.error("Invalid learning rate or mask penalty")
    if a.selection_seeds and (min(a.selection_seeds) < 0 or
                              len(set(a.selection_seeds)) != len(a.selection_seeds)):
        p.error("Expected distinct nonnegative selection seeds")
    if a.threshold_pct is not None and (a.selection or not 0 <= a.threshold_pct <= 100):
        p.error("Use --threshold-pct in [0,100] only when deriving a grid")
    if a.feature_basis == "native":
        if a.pca_rank is not None:
            p.error("--pca-rank requires PCA or hybrid")
        basis_dir = "native"
    else:
        if a.pca_rank is None:
            a.pca_rank = 512
        if a.pca_rank < 1:
            p.error("Expected a positive PCA rank")
        basis_dir = f"{a.feature_basis}_r{a.pca_rank}"
    a.root = a.result_root / basis_dir / f"coef{a.coef}" / f"{a.variant}_seed_{a.seed}"
    a.cache_dir = a.root / "cache" / "filtered"
    a.native = a.baseline_root / f"dbm_seed_{a.seed}"
    a.t_root = (a.baseline_root / f"pca_r{a.pca_rank}" / a.native.name
                if a.feature_basis == "pca" else a.native)
    a.t_basis = "pca" if a.feature_basis == "pca" else "native"
    a.c_basis = "native" if a.feature_basis == "native" else "pca"
    return a


def dbm_grid(a):
    path = a.selection or a.native / "selected_layers_dbm.json"
    if a.selection or (path.is_file() and not a.selection_seeds and a.threshold_pct is None):
        selected = read_json(path)
        if selected["method"] != "dbm" or (not a.selection and a.seed not in selected["seeds"]):
            raise ValueError(f"Expected a DBM calibration selection in {path}")
    else:
        # Same complete-sweep checks and mean CAL window as DBM, but read-only.
        opts = argparse.Namespace(seeds=a.selection_seeds or [a.seed], result_root=a.baseline_root,
                                  feature_basis="native", pca_rank=None,
                                  threshold_pct=5. if a.threshold_pct is None else a.threshold_pct)
        selected, _ = calibration_selection(opts, "dbm")
    pairs = [(row["C_layer"], row["T_layer"]) for row in selected["pairs"]]
    if (not pairs or len(set(pairs)) != len(pairs) or
            any(type(c) is not int or type(t) is not int or not 0 <= c < t for c, t in pairs)):
        raise ValueError("Expected a nonempty DBM grid with unique ordered C < T pairs")
    pairs.sort(key=lambda pair: (pair[1], pair[0]))
    return dict(method=a.variant, seeds=[a.seed], selection_source="dbm_calibration",
                calibration_split="validation", selection_seeds=selected.get("seeds"),
                threshold_pct=selected.get("threshold_pct"),
                pairs=[dict(C_layer=c, T_layer=t) for c, t in pairs])


def plan(a):
    manifest_path = a.root / "run_manifest.json"
    selection_path = a.root / f"selected_layers_{a.variant}.json"
    if a.stage == "eval":
        # Evaluation remains portable after moving or archiving the original DBM run.
        m = read_json(manifest_path)
        if (m["method"], m["seed"], m["coef"], m["basis"], m["pca_rank"]) != (
                a.variant, a.seed, a.coef, a.feature_basis, a.pca_rank):
            raise ValueError(f"Wrong GDBM run in {a.root}")
        if read_json(selection_path) != m["selection"]:
            raise ValueError("Changed GDBM evaluation grid")
        for pair in m["selection"]["pairs"]:
            c, t = pair["C_layer"], pair["T_layer"]
            validate_gradual_pair_snapshot(a.root, c, t)
            for path in gradual_paths(a.root, c, t):
                if not path.is_file():
                    raise FileNotFoundError(path)
        return m

    ref = read_json(a.t_root / "run_manifest.json")
    expected_rank = a.pca_rank if a.t_basis == "pca" else None
    if (ref["method"], ref["seed"], ref.get("feature_basis", "native"), ref.get("pca_rank")) != (
            "dbm", a.seed, a.t_basis, expected_rank):
        raise ValueError(f"Wrong DBM seed or basis in {a.t_root}")
    selection = dbm_grid(a)
    if a.t_basis == "pca" and a.native.joinpath("run_manifest.json").exists():
        native = read_json(a.native / "run_manifest.json")
        if any(native[k] != ref[k] for k in ("data", "controlled_sha256", "generation_cap")):
            raise ValueError("PCA and native DBM use different data or generation settings")
    for t in {p["T_layer"] for p in selection["pairs"]}:
        if t not in ref["layers"]:
            raise ValueError(f"DBM did not fit T{t}")
        for path in handle_paths(a.t_root, "T", t):
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(path)
    m = dict(version=1, method=a.variant, seed=a.seed, coef=a.coef, basis=a.feature_basis,
             feature_basis=a.c_basis, t_basis=a.t_basis, pca_rank=a.pca_rank,
             selection=selection, data=ref["data"], controlled_sha256=ref["controlled_sha256"],
             metric_version=ref["metric_version"], generation_cap=ref["generation_cap"],
             eval_batch_size=ref["eval_batch_size"], dbm_params=ref["params"],
             params=dict(epochs=a.epochs, lr=a.lr, train_batch_size=a.train_batch_size,
                         dbm_regularization=a.dbm_regularization, lambda_readout=a.coef,
                         lambda_med=a.coef if a.variant == "gdbm_o" else 0))
    if a.t_basis == "pca":
        m["t_pca_revision"] = ref["pca_revision"]
    if manifest_path.exists():
        old = read_json(manifest_path)
        if any(old.get(k) != v for k, v in m.items()):
            raise ValueError(f"Changed GDBM training settings or pairs. Choose another --result-root: {a.root}")
    elif (a.root / "trained_handles").exists():
        raise ValueError(f"Missing run manifest for GDBM handles in {a.root}")
    return m


def cache_sources(a):
    return (a.baseline_root / "cache" / a.native.name / "filtered", Path("addition_filtered_cache"))


def train(a, model, tokenizer, m):
    import torch
    from addition_das import set_seed
    from addition_gdbm_training import train_gdbm
    from addition_mask_training import controlled_data, build_banks, save_tensor
    from addition_pca import layer_pca
    from addition_train_standard_grid import fit_c_readout, METRIC_VERSION

    set_seed(a.seed)
    rows, sig = controlled_data(model, tokenizer, a, reuse_dirs=cache_sources(a))
    if m["data"] != sig or m["controlled_sha256"] != json_digest(rows) or m["metric_version"] != METRIC_VERSION:
        raise ValueError("Model, controlled TRAIN/CAL examples or numeric metric differ from DBM")
    pairs = m["selection"]["pairs"]
    if max(row["T_layer"] for row in pairs) >= len(model.model.layers):
        raise ValueError("DBM selection outside the model's layers")
    if a.c_basis == "pca":
        revision = getattr(model.config, "_commit_hash", None)
        if a.t_basis == "pca" and revision != m["t_pca_revision"]:
            raise ValueError("Model revision differs from the PCA T checkpoint")
        m.update(pca_train_sha256=json_digest(rows["train"]), pca_revision=revision)
    manifest_path = a.root / "run_manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != m:
        raise ValueError("Incompatible GDBM run manifest")
    write_json(manifest_path, m)
    write_json(a.root / f"selected_layers_{a.variant}.json", m["selection"])
    write_csv(a.root / f"selected_layers_{a.variant}.csv", pairs)
    banks, _ = build_banks(tokenizer, rows)
    run_id = json_digest(m)
    # Copy once per T, keeping evaluation independent of the baseline directory.
    frozen = {}
    for t in sorted({row["T_layer"] for row in pairs}):
        paths = handle_paths(a.root, "T", t)
        for src, dst in zip(handle_paths(a.t_root, "T", t), paths):
            copy_immutable(src, dst)
        t_cp = load_checkpoint(paths[0], "T", t, "dbm")
        t_ro = torch.load(paths[1], map_location="cpu", weights_only=False)
        if (t_cp["seed"] != a.seed or t_cp.get("feature_basis", "native") != a.t_basis
                or t_cp.get("pca_rank") != (a.pca_rank if a.t_basis == "pca" else None)
                or t_ro["layer"] != t or not torch.equal(t_cp["basis"], t_ro["basis"])):
            raise ValueError(f"Wrong DBM T mask or readout at L{t}")
        frozen[t] = (t_cp, t_ro, {p.name: file_hash(p) for p in paths})

    summary = []
    for i, pair in enumerate(pairs, 1):
        c, t = pair["C_layer"], pair["T_layer"]
        t_cp, t_ro, hashes = frozen[t]
        cp, ro = gradual_paths(a.root, c, t)
        meta = cp.parent / "train_signature.json"
        identity = dict(**pair, upstream_artifacts=hashes, run_sha256=run_id)
        if meta.exists():
            if read_json(meta) != identity:
                raise ValueError(f"Changed T dependency or settings at {cp.parent}")
        elif cp.exists() or ro.exists():
            raise ValueError(f"Missing train signature at {cp.parent}")
        else:
            write_json(meta, identity)
        print(f"[{a.variant} {i}/{len(pairs)}] C{c} -> T{t}", flush=True)
        if cp.exists():
            info = load_checkpoint(cp, "C", c, a.variant, t_layer=t)
            if info.get("training_signature") != json_digest(identity) or info["seed"] != a.seed:
                raise ValueError(f"Stale GDBM checkpoint at {cp}")
            print(f"[resume] {cp}", flush=True)
        else:
            if ro.exists():
                raise ValueError(f"Orphan C readout at {ro}")
            components, fingerprint = None, None
            if a.c_basis == "pca":
                components, fingerprint = layer_pca(model, banks, c, m, a.root.parent)
            info = train_gdbm(model, tokenizer, banks["C"]["train"], banks["C"]["validation"],
                              t_cp, t_ro, c, a, components)
            info.update(feature_basis=a.c_basis, pca_rank=a.pca_rank, pca_sha256=fingerprint,
                        training_signature=json_digest(identity), t_feature_basis=a.t_basis)
            save_tensor(cp, info)
        if ro.exists():
            probe = torch.load(ro, map_location="cpu", weights_only=False)
            if (probe["layer"] != c or probe["seed"] != a.seed or
                    not torch.equal(info["basis"], probe["basis"])):
                raise ValueError(f"Stale C readout at {ro}")
        else:
            factual = banks["C_factual"]
            probe = fit_c_readout(model, factual["train"], factual["validation"], info["basis"],
                                  c, a.eval_batch_size, a.seed)
            save_tensor(ro, probe)
        summary.append(dict(**pair, seed=a.seed, method=a.variant, coef=a.coef,
                            C_basis=a.c_basis, T_basis=a.t_basis, best_epoch=info["best_epoch"],
                            width=info["subspace_dim"], C_cal_iia=info["validation_direct_iia"],
                            C_cal_score=info["validation_score"],
                            C_cal_T_replay_iia=info["validation_T_mediator_iia"],
                            C_cal_T_readout_acc=info["validation_T_readout_acc"],
                            C_readout_cal_acc=probe["validation_accuracy"], T_cal_iia=t_cp["validation_iia"]))
        write_csv(a.root / "summary.csv", summary)


def evaluate(a, model, tokenizer):
    from addition_data_load import build_cache_manifest, cache_matches
    from addition_eval_all import main as eval_all

    # Use existing matching filtered data read-only, otherwise build a private cache.
    expected = build_cache_manifest(model, a.data_dir, a.max_new_tokens)
    cache = next((p for p in cache_sources(a) if cache_matches(p, expected)), a.cache_dir)
    eval_all(["--method", a.variant, "--result-dir", str(a.root), "--seed", str(a.seed),
              "--test-pair-mode", "all", "--device", a.device, "--data-dir", str(a.data_dir),
              "--cache-dir", str(cache), "--max-new-tokens", str(a.max_new_tokens),
              "--generation-cap", str(a.generation_cap), "--eval-batch-size", str(a.eval_batch_size),
              "--invariance-size", str(a.invariance_size),
              "--invariance-cache", str(a.root / "cache" / "invariance"),
              *(["--force"] if a.force else [])], loaded=(model, tokenizer))


def main(argv=None):
    a = parse_args(argv)
    m = plan(a)
    pairs = m["selection"]["pairs"]
    print(f"[{a.variant} seed {a.seed}] C={a.c_basis} T={a.t_basis} coef={a.coef} "
          f"CAL seeds={m['selection']['selection_seeds']} n_pairs={len(pairs)} output={a.root}", flush=True)
    if not a.check:
        print("[grid]", [(x["C_layer"], x["T_layer"]) for x in pairs], flush=True)
    if a.check:
        return
    from addition_neural_network import load_gemma_model
    model, tokenizer = load_gemma_model(a.device)
    model.eval().requires_grad_(False)
    a.eval_batch_size, a.generation_cap = m["eval_batch_size"], m["generation_cap"]
    a.max_new_tokens = m["data"]["max_new_tokens"]
    if m["data"]["model"] != str(model.config._name_or_path):
        raise ValueError("Model differs from training")
    if a.stage == "eval":
        if a.c_basis == "pca" and m["pca_revision"] != getattr(model.config, "_commit_hash", None):
            raise ValueError("Model revision differs from the GDBM PCA run")
        for split, sha in m["data"]["raw_files"].items():
            if file_hash(a.data_dir / f"{split}.jsonl") != sha:
                raise ValueError(f"Data differs from the GDBM run: {split}")
    else:
        train(a, model, tokenizer, m)
    if a.stage != "train":
        evaluate(a, model, tokenizer)


if __name__ == "__main__":
    main()
