"""Fit a conditional Addition C mask through an already fitted, frozen DBM T."""

import math

import torch
import torch.nn.functional as F

from addition_das import (
    collect_layer_states, run_das_intervention, sequence_cross_entropy, set_seed,
    slice_teacher_bank,
)
from addition_dbm import hard_mask_basis, run_mask_intervention


def _losses(model, mini, source, gate, c_layer, t_layer, frozen_t, replay, components=None):
    """Keep the induced T state connected to C during both auxiliary losses."""
    q_t, w_t, b_t = frozen_t
    positions = mini["intervention_positions"].to(gate.device)
    rows = torch.arange(len(positions), device=gate.device)
    induced = None

    def capture(_module, _inputs, output):
        nonlocal induced
        hidden = output[0] if isinstance(output, tuple) else output
        # Only the last prompt position, never a teacher-forced answer token.
        induced = hidden[rows, positions].float()

    hook = model.model.layers[t_layer].register_forward_hook(capture)
    try:
        logits = run_mask_intervention(model, mini, source, gate, c_layer, components)
    finally:
        hook.remove()

    targets = mini["target_answer_ids"], mini["target_answer_mask"]
    losses = {
        "direct": sequence_cross_entropy(logits, *targets),
        "readout_T": F.cross_entropy(F.linear(induced @ q_t, w_t, b_t),
                                     mini["target_t"].to(gate.device)),
    }
    if replay:
        # The C hook is gone. Replay only T's projection into a fresh base pass.
        replay_logits = run_das_intervention(model, mini, induced, q_t, t_layer,
                                             len(positions), require_grad=True)
        losses["replay_T"] = sequence_cross_entropy(replay_logits, *targets)
    return losses


def train_gdbm(model, tokenizer, train_bank, validation_bank, t_ckpt, t_readout,
               c_layer, args, components=None):
    """Train C on C_only pairs, calibrate hard masks by free numeric generation."""
    from addition_train_gradual_grid import METRIC_VERSION, evaluate_c_validation_free

    if args.variant not in ("gdbm_r", "gdbm_o") or args.coef not in (1, 2):
        raise ValueError("Expected gdbm_r or gdbm_o with coefficient 1 or 2")
    if min(args.epochs, args.train_batch_size, args.eval_batch_size, args.generation_cap) < 1:
        raise ValueError("Epochs, batch sizes and generation cap must be positive")
    if not 0 < args.lr < math.inf or not 0 <= args.dbm_regularization < math.inf:
        raise ValueError("Invalid GDBM learning rate or regularization")
    t_layer = int(t_ckpt["layer"])
    if not 0 <= c_layer < t_layer < len(model.model.layers):
        raise ValueError("GDBM requires C < T within the model layers")
    if (t_ckpt["method"] != "dbm" or t_ckpt["variable"] != "T"
            or t_ckpt["seed"] != args.seed or t_readout["layer"] != t_layer
            or not torch.equal(t_readout["basis"], t_ckpt["basis"])):
        raise ValueError("Expected matching DBM T checkpoint and probe for this seed")
    n = len(train_bank["teacher_input_ids"])
    if not n or not len(validation_bank["base_input_ids"]):
        raise ValueError("GDBM requires nonempty training and calibration banks")

    set_seed(args.seed)
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device
    frozen_t = tuple(x.detach().float().to(device) for x in
                     (t_ckpt["basis"], t_readout["W_T"], t_readout["b_T"]))
    q_t, w_t, b_t = frozen_t
    if components is not None:
        components = components.detach().float().to(device)
    train_source, cal_source = [
        collect_layer_states(model, bank["source_input_ids"], bank["source_attention_mask"],
                             bank["source_positions"], c_layer, args.eval_batch_size)
        for bank in (train_bank, validation_bank)
    ]
    width = train_source.shape[1] if components is None else components.shape[1]
    theta = torch.nn.Parameter(torch.zeros(width, device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW([theta], lr=args.lr, weight_decay=0.)
    replay = args.variant == "gdbm_o"
    weights = {"direct": 1., "readout_T": float(args.coef)}
    if replay:
        weights["replay_T"] = float(args.coef)
    total_steps = args.epochs * math.ceil(n / args.train_batch_size)
    step, best_score, history = 0, -1., []

    for epoch in range(args.epochs):
        # Match Addition DBM exactly, including shuffle and first schedule index.
        rng = torch.Generator().manual_seed(args.seed * 1009 + epoch)
        totals = dict.fromkeys(weights, 0.)
        total_loss = 0.
        for ix in torch.randperm(n, generator=rng).split(args.train_batch_size):
            step += 1
            fraction = step / total_steps
            temperature = (1 - fraction) + fraction * .01
            optimizer.zero_grad(set_to_none=True)
            gate = torch.sigmoid(theta / temperature)
            terms = _losses(model, slice_teacher_bank(train_bank, ix), train_source[ix],
                            gate, c_layer, t_layer, frozen_t, replay, components)
            loss = sum(weights[k] * value for k, value in terms.items())
            loss = loss + args.dbm_regularization * gate.abs().mean()
            loss.backward()
            optimizer.step()
            for k in terms:
                totals[k] += terms[k].item() * len(ix)
            total_loss += loss.item() * len(ix)
            del terms, loss
        if not math.isfinite(total_loss) or not torch.isfinite(theta).all():
            raise FloatingPointError(f"Nonfinite GDBM training C{c_layer}->T{t_layer}, epoch {epoch+1}")

        metrics = evaluate_c_validation_free(
            model, tokenizer, validation_bank, cal_source, hard_mask_basis(theta, components),
            c_layer, q_t, t_layer, w_t, b_t, args.eval_batch_size, args.generation_cap)
        iia = metrics["direct_numeric_iia"]
        readout = metrics["t_readout_acc"]
        replay_iia = metrics["mediator_numeric_iia"]
        if not all(0 <= x <= 1 for x in (iia, readout, replay_iia)):
            raise FloatingPointError(f"Invalid GDBM calibration: {metrics}")
        # Replay is reported for both variants but cannot select an R checkpoint.
        score = min(iia, readout, replay_iia) if replay else min(iia, readout)
        count = int((theta > 0).sum())
        history.append(dict(epoch=epoch + 1, temperature=temperature, loss=total_loss / n,
                            losses={k: v / n for k, v in totals.items()},
                            selected_feature_count=count, cal_iia=iia, cal_score=score,
                            cal_metrics=dict(iia=iia, readout_T=readout, replay_T=replay_iia)))
        print(f"[{args.variant} C{c_layer}->T{t_layer} epoch {epoch+1:02d}] "
              f"loss={total_loss/n:.4f} cal_iia={iia:.4f} readout_T={readout:.4f} "
              f"replay_T={replay_iia:.4f} score={score:.4f} width={count}", flush=True)
        if score > best_score:
            best_score = score
            best = history[-1]
            best_logits = theta.detach().cpu().clone()

    return dict(
        method=args.variant, variable="C", layer=c_layer, T_layer=t_layer,
        seed=args.seed, token_position="answer_start", metric_version=METRIC_VERSION,
        lambda_med=weights.get("replay_T", 0.), lambda_readout=weights["readout_T"],
        basis=hard_mask_basis(best_logits, components).cpu(), mask_logits=best_logits,
        selected_feature_count=best["selected_feature_count"], subspace_dim=best["selected_feature_count"],
        best_epoch=best["epoch"], history=history, validation_score=best_score,
        validation_iia=best["cal_iia"], validation_direct_iia=best["cal_iia"],
        validation_T_mediator_iia=best["cal_metrics"]["replay_T"],
        validation_T_readout_acc=best["cal_metrics"]["readout_T"],
    )
