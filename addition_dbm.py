"""Native, PCA or Gemma Scope feature desiderata-based masking (DBM) for Addition.

The mask, optimizer, temperature schedule and sparsity penalty follow
jchang153/causal-abstractions-ot, experiments/mcqa/mcqa_experiment/dbm.py
(a4d38e47eb1a06a0d8dbdf80d472ef91216c6499). Like the Addition SDAS pipeline,
we train on the full answer and select the best epoch by numeric CAL IIA.
"""

import math

import torch

from addition_das import (
    collect_layer_states,
    sequence_cross_entropy,
    sequence_logits,
    set_seed,
    slice_teacher_bank,
)
from addition_sae import SaeSite


def run_mask_intervention(model, bank, source_states, gate, layer, components=None):
    """Teacher-forced logits for one batch, differentiable in the mask.

    A gate can be shared ([hidden]) or different per example ([batch, hidden]).
    The teacher bank uses left padding and can have multi-token answers, so
    intervene at the saved prefix position, not at the last teacher token.
    """
    device = next(model.parameters()).device
    ids = bank["teacher_input_ids"].to(device)
    attention = bank["teacher_attention_mask"].to(device)
    positions = bank["intervention_positions"].to(device)
    rows = torch.arange(len(ids), device=device)
    donor = source_states.to(device=device, dtype=torch.float32)
    gate = gate.to(device=device, dtype=torch.float32)
    if donor.ndim != 2 or len(donor) != len(ids):
        raise ValueError("Expected donor [batch, hidden]")
    width = donor.shape[1]
    if isinstance(components, SaeSite):
        width = components.feature_dim
    elif components is not None:
        if components.ndim != 2 or components.shape[0] != width:
            raise ValueError("Expected PCA components [hidden, rank]")
        width = components.shape[1]
        components = components.to(device=device, dtype=torch.float32)
    if gate.shape not in ((width,), (len(ids), width)):
        raise ValueError("Expected gate [features] or [batch, features]")

    def patch(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        base = hidden[rows, positions].float()
        # The PCA mean cancels between donor and base. Only add the
        # selected change, preserving the residual outside the PCA span.
        if isinstance(components, SaeSite):
            delta = components.delta(base, donor, gate)
        elif components is None:
            delta = gate * (donor - base)
        else:
            delta = (((donor - base) @ components) * gate) @ components.T
        updated = hidden.clone()
        updated[rows, positions] = (base + delta).to(hidden.dtype)
        return (updated, *output[1:]) if isinstance(output, tuple) else updated

    handle = model.model.layers[layer].register_forward_hook(patch)
    try:
        outputs = model.model(
            input_ids=ids,
            attention_mask=attention,
            position_ids=(attention.long().cumsum(dim=-1) - 1).clamp(min=0),
            use_cache=False,
            return_dict=True,
        )
        return sequence_logits(model, outputs, bank["label_positions"])
    finally:
        handle.remove()


@torch.no_grad()
def gate_to_basis(gate, components=None):
    """Factor the mask as QQ^T = U diag(gate) U^T, with U=I for native.

    A fractional gate gives a factor of a soft mask, not an orthonormal basis.
    """
    gate = gate.float()
    if gate.ndim != 1 or not torch.isfinite(gate).all() or (gate < 0).any():
        raise ValueError("Expected a finite nonnegative 1D gate")
    selected = torch.where(gate > 0)[0]
    if components is not None:
        if components.ndim != 2 or components.shape[1] != gate.numel():
            raise ValueError("PCA components must match the gate width")
        if not len(selected):
            return gate.new_zeros((components.shape[0], 1))
        return components.to(gate)[:, selected] * gate[selected].sqrt()
    # A null column gives a no-op projection and a bias-only readout even
    # with implementations that don't support zero-width feature matrices.
    basis = gate.new_zeros((gate.numel(), max(1, len(selected))))
    basis[selected, torch.arange(len(selected), device=gate.device)] = gate[selected].sqrt()
    return basis


def hard_mask_basis(mask_logits, components=None):
    """Use a strict threshold so untouched logits are never selected."""
    if isinstance(components, SaeSite):
        return components.handle(mask_logits > 0)
    return gate_to_basis(mask_logits > 0, components)


def train_dbm(
    model, tokenizer, train_bank, validation_bank, layer, variable, epochs, lr,
    train_batch_size, eval_batch_size, generation_cap, seed, *,
    temperature_start=1.0, temperature_end=0.01, regularization_coefficient=0.0, components=None,
):
    """Fit one C_only or T_only handle and return its best hard CAL checkpoint."""
    from addition_train_standard_grid import METRIC_VERSION, free_y_accuracy

    if variable not in ("C", "T"):
        raise ValueError("Expected variable C or T")
    if min(epochs, train_batch_size, eval_batch_size, generation_cap) < 1:
        raise ValueError("Epochs, batch sizes and generation cap must be positive")
    if not all(math.isfinite(x) and x > 0 for x in (lr, temperature_start, temperature_end)):
        raise ValueError("Learning rate and temperatures must be finite and positive")
    if not math.isfinite(regularization_coefficient) or regularization_coefficient < 0:
        raise ValueError("DBM regularization must be finite and nonnegative")
    n = len(train_bank["teacher_input_ids"])
    if not n or not len(validation_bank["base_input_ids"]):
        raise ValueError("DBM requires nonempty train and calibration banks")

    set_seed(seed)
    model.eval().requires_grad_(False)
    device = next(model.parameters()).device

    def source_states(bank):
        return collect_layer_states(
            model, bank["source_input_ids"], bank["source_attention_mask"],
            bank["source_positions"], layer, eval_batch_size,
        )

    train_source = source_states(train_bank)
    cal_source = source_states(validation_bank)
    is_sae = isinstance(components, SaeSite)
    if is_sae:
        width = components.feature_dim
    elif components is not None:
        components = components.to(device)
        width = components.shape[1]
    else:
        width = model.config.hidden_size
    mask_logits = torch.nn.Parameter(torch.zeros(width, device=device, dtype=torch.float32))
    optimizer = torch.optim.AdamW([mask_logits], lr=lr, weight_decay=0.0)
    total_steps = epochs * math.ceil(n / train_batch_size)
    step = 0
    best_iia = -1.0
    history = []

    for epoch in range(epochs):
        rng = torch.Generator().manual_seed(seed * 1009 + epoch)
        order = torch.randperm(n, generator=rng)
        total_loss = 0.0
        for indices in order.split(train_batch_size):
            # MIB's first batch uses schedule index 1, the last uses total_steps.
            step += 1
            fraction = step / total_steps
            temperature = (1 - fraction) * temperature_start + fraction * temperature_end
            gate = torch.sigmoid(mask_logits / temperature)
            mini = slice_teacher_bank(train_bank, indices)
            optimizer.zero_grad(set_to_none=True)
            logits = run_mask_intervention(model, mini, train_source[indices], gate, layer, components)
            ce = sequence_cross_entropy(logits, mini["target_answer_ids"], mini["target_answer_mask"])
            loss = ce + regularization_coefficient * gate.abs().mean()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
            del logits

        if not math.isfinite(total_loss) or not torch.isfinite(mask_logits).all():
            raise FloatingPointError(f"Nonfinite DBM training at {variable} layer {layer}, epoch {epoch + 1}")
        basis = hard_mask_basis(mask_logits, components)
        iia = free_y_accuracy(
            model, tokenizer, validation_bank, cal_source, basis, layer, eval_batch_size, generation_cap
        )
        if not math.isfinite(iia):
            raise FloatingPointError("Nonfinite DBM calibration IIA")
        count = int((mask_logits > 0).sum().item())
        history.append({"epoch": epoch + 1, "loss": total_loss / n, "cal_iia": iia,
                        "selected_feature_count": count})
        print(f"[DBM {variable} layer {layer:02d} epoch {epoch + 1:02d}] "
              f"loss={total_loss / n:.4f} validation_free_Y={iia:.4f} selected={count}", flush=True)
        if iia > best_iia:
            best_iia = iia
            best_epoch = epoch + 1
            best_logits = mask_logits.detach().cpu().clone()

    return {
        "method": "dbm",
        "variable": variable,
        "layer": layer,
        "token_position": "answer_start",
        "metric_version": METRIC_VERSION,
        "basis": None if is_sae else hard_mask_basis(best_logits, components).cpu(),
        "gate": best_logits > 0,
        "dbm_lambda": regularization_coefficient,
        "subspace_dim": int((best_logits > 0).sum().item()),
        "selected_feature_count": int((best_logits > 0).sum().item()),
        "mask_logits": best_logits,
        "best_epoch": best_epoch,
        "validation_iia": best_iia,
        "validation_direct_iia": best_iia,
        "seed": seed,
        "history": history,
    }
