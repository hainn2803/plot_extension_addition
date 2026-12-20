"""Controlled Addition banks and per-layer fitting for PLOT and DBM."""

import hashlib
import json
from pathlib import Path

import torch

from addition_das import collect_layer_states, load_handle, readout_matches, set_seed
from addition_data_load import (
    CACHE_VERSION, answer_content_ids, build_c_only_pair, build_factual_t_bank,
    build_pair_bank, build_t_only_pair, get_answer_prefix_ids, read_jsonl,
    run_model_correctness,
)
from addition_dbm import gate_to_basis, run_mask_intervention, train_dbm
from addition_pipeline_utils import (
    count_layers, file_hash, handle_paths, load_checkpoint, parse_layers,
    read_json, write_csv, write_json,
)
from addition_pca import fit_dbm_pca, layer_pca
from addition_sae import DEFAULT_ID_TEMPLATE, DEFAULT_RELEASE, SaeSite, load_sae
from addition_plot import coarse_shortlist, fit_plot, plot_candidates, plot_cost
from addition_train_standard_grid import (
    METRIC_VERSION, build_factual_c_bank, fit_c_readout, free_y_accuracy,
)
from addition_train_t import fit_t_readout


SPLITS = ("train", "validation")
VARIABLES = ("C", "T")


def _controlled_cache(cache, sig):
    """Reuse exactly the baseline's filtered TRAIN/CAL files when available."""
    if not (cache / "manifest.json").exists():
        return None
    manifest = read_json(cache / "manifest.json")
    for key in ("cache_version", "model", "max_new_tokens"):
        if manifest.get(key) != sig[key]:
            return None
    rows = {}
    for split in SPLITS:
        if manifest.get("raw_files", {}).get(split) != sig["raw_files"][split]:
            return None
        rows[split] = {}
        for family in ("C_only", "T_only"):
            path = cache / f"{split}_{family}.jsonl"
            if not path.exists():
                return None
            rows[split][family] = read_jsonl(path)
    return rows


def controlled_data(model, tokenizer, args, *, reuse_dirs=()):
    """Use the standard correctness filter without reading test or C_T examples."""
    source = Path(args.data_dir)
    sig = {
        "cache_version": CACHE_VERSION, "model": str(model.config._name_or_path),
        "max_new_tokens": args.max_new_tokens,
        "raw_files": {split: file_hash(source / f"{split}.jsonl") for split in SPLITS},
    }
    # A separate train/CAL cache cannot invalidate the SDAS or TEST caches.
    path = Path(args.cache_dir) / "mask_controlled.json"
    for cache in (path.parent, *reuse_dirs):
        existing = Path(cache) / path.name
        if existing.exists():
            saved = read_json(existing)
            if saved["signature"] == sig:
                return saved["rows"], sig
        rows = _controlled_cache(Path(cache), sig)
        if rows is not None:
            return rows, sig

    rows = {}
    for split in SPLITS:
        raw = read_jsonl(source / f"{split}.jsonl")
        prompts = {}
        for row in raw:
            for item in (row["base"], row["C_only_counterfactual"]["source"],
                         row["T_only_counterfactual"]["source"]):
                target = int(item["Y"])
                if prompts.setdefault(item["prompt"], target) != target:
                    raise ValueError("Conflicting arithmetic targets for the same prompt")
        predictions = run_model_correctness(
            model, tokenizer, prompts, args.eval_batch_size, args.max_new_tokens)
        rows[split] = {}
        for var, build in (("C", build_c_only_pair), ("T", build_t_only_pair)):
            family = f"{var}_only"
            pairs = [
                build(row, predictions) for row in raw
                if predictions[row["base"]["prompt"]]["correct"]
                and predictions[row[family + "_counterfactual"]["source"]["prompt"]]["correct"]
            ]
            if not pairs:
                raise ValueError(f"Empty controlled bank: {split}/{family}")
            rows[split][family] = pairs
    write_json(path, {"signature": sig, "rows": rows})
    return rows, sig


def build_banks(tokenizer, rows):
    prefix = get_answer_prefix_ids(tokenizer)
    banks = {}
    for var in VARIABLES:
        factual = build_factual_c_bank if var == "C" else build_factual_t_bank
        banks[var], banks[var + "_factual"] = {}, {}
        for split in SPLITS:
            pairs = rows[split][var + "_only"]
            if not pairs or any(x["pair_type"] != var + "_only" for x in pairs):
                raise ValueError(f"Invalid controlled bank: {split}/{var}")
            banks[var][split] = build_pair_bank(tokenizer, pairs, var, prefix)
            banks[var + "_factual"][split] = factual(tokenizer, pairs, prefix)
    return banks, prefix


def digit_tokens(tokenizer, prefix):
    # Gemma emits the tens digit immediately after the common answer prefix.
    # Reject tokenizers where this projection would confound tens and units.
    digits = answer_content_ids(tokenizer, 10, prefix)[1:]
    if len(digits) != 1:
        raise ValueError("PLOT requires one token per digit")
    ids = [digits[0]] + [answer_content_ids(tokenizer, 10*i, prefix)[0] for i in range(1, 10)]
    if len(set(ids)) != 10 or any(
        answer_content_ids(tokenizer, i, prefix) != [ids[i // 10], ids[i % 10]]
        for i in range(10, 100)
    ):
        raise ValueError("PLOT requires a consistent digit-token mapping")
    return ids


def donors(model, bank, layer, batch_size):
    return collect_layer_states(model, bank["source_input_ids"], bank["source_attention_mask"],
                                bank["source_positions"], layer, batch_size)


@torch.no_grad()
def plot_inputs(model, tokenizer, rows, banks, prefix, layer, args, seed, components=None):
    """Use the same TRAIN examples and digit projection at both resolutions."""
    hidden = model.config.hidden_size if components is None else components.shape[1]
    device_components = None if components is None else components.to(model.device)
    bs = args.eval_batch_size
    digits = digit_tokens(tokenizer, prefix)
    labels, sources, indices = {}, {}, {}
    for var in VARIABLES:
        bank = banks[var]["train"]
        base = torch.tensor([x["base_T"] for x in rows["train"][var + "_only"]])
        idx = torch.arange(len(base))
        if args.plot_train_size:
            rng = torch.Generator().manual_seed(seed)
            idx = torch.randperm(len(base), generator=rng)[:args.plot_train_size]
        indices[var] = idx
        labels[var] = (base[idx], bank["target_t"][idx])
        sources[var] = donors(model, {k: v[idx] for k, v in bank.items()
                                      if k.startswith("source_")}, layer, bs)

    def logits_for(var, mask):
        # The signature uses only the first generated token. Never feed answer
        # tokens to this forward pass, even though training banks contain them.
        bank = banks[var]["train"]
        gate = torch.zeros(hidden) if mask is None else mask
        chunks = []
        for start in range(0, len(indices[var]), bs):
            ix = indices[var][start:start+bs]
            pos = bank["base_positions"][ix]
            mini = {"teacher_input_ids": bank["base_input_ids"][ix],
                    "teacher_attention_mask": bank["base_attention_mask"][ix],
                    "intervention_positions": pos, "label_positions": pos[:, None]}
            logits = run_mask_intervention(model, mini, sources[var][start:start+bs], gate, layer,
                                           device_components)
            chunks.append(logits[:, 0, digits].cpu())
        return torch.cat(chunks)

    return hidden, logits_for, labels, indices


@torch.no_grad()
def localize_layers(model, tokenizer, rows, banks, prefix, layers, args, seed):
    # Stage A always uses the entire residual stream, even for PCA runs.
    columns = []
    for layer in layers:
        hidden, logits_for, labels, _ = plot_inputs(
            model, tokenizer, rows, banks, prefix, layer, args, seed)
        columns.append(plot_cost(hidden, hidden, logits_for, labels, args.plot_signature_mode))
        del logits_for

    identity = torch.eye(model.config.hidden_size, device=model.device)
    def full_layer_iia(var, layer):
        bank = banks[var]["validation"]
        source = donors(model, bank, layer, args.eval_batch_size)
        return free_y_accuracy(model, tokenizer, bank, source, identity, layer,
                               args.eval_batch_size, args.generation_cap)

    return coarse_shortlist(layers, torch.cat(columns, dim=1), args.plot_layer_epsilon,
                            args.plot_layer_betas, args.plot_layer_top_k, full_layer_iia)


@torch.no_grad()
def train_plot(model, tokenizer, rows, banks, prefix, layer, args, seed, components=None,
               targets=VARIABLES):
    """Fit joint TRAIN block costs, calibrate only shortlisted variables."""
    bs = args.eval_batch_size
    hidden, logits_for, labels, indices = plot_inputs(
        model, tokenizer, rows, banks, prefix, layer, args, seed, components)
    widths = getattr(args, "plot_block_sizes", [args.plot_block_size])
    fits = [fit_plot(hidden, width, logits_for, labels,
                     epsilon=args.plot_epsilon, beta=args.plot_beta,
                     signature_mode=args.plot_signature_mode) for width in widths]
    for var in targets:
        bank = banks[var]["validation"]
        source = donors(model, bank, layer, bs)
        history = []
        best_iia = -1
        for fit in fits:
            for gate, meta in plot_candidates(fit, var, args.plot_top_k, args.plot_strengths):
                basis = gate_to_basis(gate, components)
                score = free_y_accuracy(model, tokenizer, bank, source, basis.to(model.device),
                                        layer, bs, args.generation_cap)
                if not 0 <= score <= 1:
                    raise ValueError(f"Invalid PLOT CAL IIA: {score}")
                meta = dict(meta, width=int((gate > 0).sum()))
                history.append(dict(meta, cal_iia=score))
                if score > best_iia:
                    best_iia, best_gate, best_meta, best_fit = score, gate, meta, fit
        print(f"[plot] {var} L{layer} CAL={best_iia:.4f} {best_meta}", flush=True)
        yield var, {
            "method": "plot", "variable": var, "layer": layer, "seed": seed,
            "token_position": "answer_start", "metric_version": METRIC_VERSION,
            "basis": gate_to_basis(best_gate, components), "gate": best_gate,
            "subspace_dim": int((best_gate > 0).sum()), "selected": best_meta,
            "fit": best_fit, "history": history, "train_indices": indices,
            "validation_iia": best_iia, "validation_direct_iia": best_iia,
        }


def save_tensor(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def reuse_coarse(previous, manifest):
    """Only Stage B settings may change when reusing a saved layer search."""
    def stage_a(settings):
        return dict(settings, params={k: v for k, v in settings["params"].items()
                                     if k.startswith("plot_layer_") or
                                     k in ("plot_train_size", "plot_signature_mode")})

    if stage_a(read_json(previous / "run_manifest.json")) != stage_a(manifest):
        raise ValueError(f"Incompatible Stage A manifest in {previous}")
    coarse = read_json(previous / "coarse_layers.json")
    layers, params = manifest["layers"], manifest["params"]
    n = min(len(layers), params["plot_layer_top_k"])
    if (coarse["layers"] != layers or coarse["epsilon"] != params["plot_layer_epsilon"]
            or [t["beta"] for t in coarse["trials"]] != params["plot_layer_betas"]
            or any(len(coarse["shortlist"][v]) != n or len(set(coarse["shortlist"][v])) != n
                   or not set(coarse["shortlist"][v]).issubset(layers) for v in VARIABLES)):
        raise ValueError(f"Incompatible Stage A shortlist in {previous}")
    return coarse


def train_run(model, tokenizer, args, root, method, seed, rows, sig, banks, prefix):
    set_seed(seed)
    layers = parse_layers(args.layers, count_layers(model))
    params = (["lr", "epochs", "train_batch_size", "dbm_regularization"] if method == "dbm"
              else [key for key in vars(args) if key.startswith("plot_")])
    manifest = {
        "method": method, "seed": seed, "data": sig, "layers": layers,
        "controlled_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest(),
        "generation_cap": args.generation_cap, "eval_batch_size": args.eval_batch_size,
        "metric_version": METRIC_VERSION, "params": {k: getattr(args, k) for k in params},
    }
    if args.feature_basis == "pca":
        manifest.update(feature_basis="pca", pca_rank=args.pca_rank,
                        pca_revision=getattr(model.config, "_commit_hash", None),
                        pca_train_sha256=hashlib.sha256(
                            json.dumps(rows["train"], sort_keys=True).encode()).hexdigest())
        if args.sdas27:
            manifest["pca_mode"] = "standardized_full"
    elif args.feature_basis == "sae":
        manifest.update(feature_basis="sae", sae_release=DEFAULT_RELEASE, sae_id_template=DEFAULT_ID_TEMPLATE)
    if args.sdas27:
        manifest["variable_layers"] = args.variable_layers
    path = root / "run_manifest.json"
    if not path.exists() and (root / "trained_handles").exists():
        raise ValueError(f"Missing manifest for existing handles in {root}")
    if path.exists() and read_json(path) != manifest:
        raise ValueError(f"Run settings changed for {root}. Choose another --result-root.")
    write_json(path, manifest)
    shortlist = args.variable_layers or {v: layers for v in VARIABLES}
    if method == "plot":
        coarse_path = root / "coarse_layers.json"
        if not coarse_path.exists():
            if args.reuse_coarse_root is None:
                coarse = localize_layers(model, tokenizer, rows, banks, prefix, layers, args, seed)
            else:
                coarse = reuse_coarse(args.reuse_coarse_root / root.name, manifest)
            write_json(coarse_path, coarse)
        shortlist = read_json(coarse_path)["shortlist"]
        print(f"[plot seed {seed}] Stage A UOT {shortlist}", flush=True)
    summary = []
    for layer in layers:
        targets = [v for v in VARIABLES if layer in shortlist[v]]
        if not targets:
            continue
        print(f"[{method} seed {seed}] layer {layer}", flush=True)
        paths = {v: handle_paths(root, v, layer) for v in targets}
        components = None
        basis_info = {"feature_basis": args.feature_basis}
        if args.feature_basis == "pca" and not args.sdas27:
            components, fingerprint = layer_pca(model, banks, layer, manifest, root)
            basis_info.update(pca_rank=args.pca_rank, pca_sha256=fingerprint)
        elif args.feature_basis == "sae":
            basis_info.update(sae_release=DEFAULT_RELEASE, sae_id=DEFAULT_ID_TEMPLATE.format(layer=layer))
            if any(not p[0].exists() for p in paths.values()):
                sae = load_sae(DEFAULT_RELEASE, basis_info["sae_id"], next(model.parameters()).device)
                components = SaeSite(sae, 1)
        if method == "plot" and not all(p[0].exists() for p in paths.values()):
            for var, ckpt in train_plot(model, tokenizer, rows, banks, prefix, layer, args,
                                        seed, components, targets):
                if not paths[var][0].exists():
                    save_tensor(paths[var][0], dict(ckpt, **basis_info))
        for var in targets:
            handle, probe = paths[var]
            if method == "dbm" and not handle.exists():
                if args.sdas27 and args.feature_basis == "pca":
                    components = fit_dbm_pca(model, banks[var]["train"], layer, args.eval_batch_size)
                ckpt = train_dbm(
                    model, tokenizer, banks[var]["train"], banks[var]["validation"],
                    layer, var, args.epochs, args.lr, args.train_batch_size, args.eval_batch_size,
                    args.generation_cap, seed, regularization_coefficient=args.dbm_regularization,
                    components=components)
                save_tensor(handle, dict(ckpt, **basis_info))
            ckpt = load_checkpoint(handle, var, layer, method)
            if (ckpt.get("feature_basis", "native") != args.feature_basis
                    or ckpt.get("sae_id") != basis_info.get("sae_id")
                    or ckpt.get("sae_release") != basis_info.get("sae_release")
                    or ckpt.get("pca_sha256") != basis_info.get("pca_sha256")):
                raise RuntimeError(f"Feature basis mismatch in {handle}")
            if args.sdas27 and (ckpt.get("dbm_lambda") != args.dbm_regularization
                                or not torch.equal(ckpt["gate"], ckpt["mask_logits"] > 0)
                                or int(ckpt["gate"].sum()) != ckpt["subspace_dim"]):
                raise RuntimeError(f"Incorrect DBM lambda or mask in {handle}")
            if not probe.exists():
                fit = fit_c_readout if var == "C" else fit_t_readout
                factual = banks[var + "_factual"]
                basis = load_handle(ckpt, next(model.parameters()).device)
                readout = fit(model, factual["train"], factual["validation"], basis,
                              layer, args.eval_batch_size, seed)
                if args.feature_basis == "sae":
                    readout.update(**basis_info, gate=ckpt["gate"])
                save_tensor(probe, readout)
            else:
                readout = torch.load(probe, map_location="cpu", weights_only=False)
            if (ckpt["seed"] != seed or readout["layer"] != layer
                    or not readout_matches(ckpt, readout)):
                raise RuntimeError(f"Mismatched checkpoint/readout in {handle.parent}")
            summary.append({
                "variable": var, "layer": layer, "seed": seed,
                "cal_iia": ckpt["validation_direct_iia" if var == "C" else "validation_iia"],
                "readout_cal_acc": readout["validation_accuracy"],
                "best_epoch": ckpt.get("best_epoch", ""), "width": ckpt["subspace_dim"],
            })
            if args.sdas27 or args.feature_basis == "sae":
                summary[-1].update(dbm_lambda=args.dbm_regularization, feature_dim=ckpt["mask_logits"].numel())
            if method == "plot":
                summary[-1].update({key: ckpt["selected"][key]
                                    for key in ("block_size", "top_k", "strength")})
        write_csv(root / "summary.csv", summary)
