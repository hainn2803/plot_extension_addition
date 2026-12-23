"""Two-stage PLOT native or PCA support for the Addition controlled-pair pipeline.

Adapted from jchang153/causal-abstractions-ot, experiments/mcqa/mcqa_experiment/
{metrics,signatures,sites,ot}.py. We localize within each candidate layer at
the fixed answer-prefix token. The caller chooses layers by calibration IIA.
The gate multiplies the source-minus-base feature delta, including
the calibration strength. It is not a binary support or a projection.
"""

import math
import warnings

import torch
import torch.nn.functional as F


_VARIABLES = ("C", "T")


def _transport(cost, epsilon, beta):
    """Entropic OT on two variables, uniform marginals, optional neural KL penalty.

    Solve the Sinkhorn fixed point directly. Given the difference t between
    C and T log row scalings, the fraction of each column going to C is
    sigmoid(t + log K_C - log K_T). Balanced OT fixes column mass to 1/n.
    UOT instead scales columns by (q / (K.T @ u))**rho, rho=beta/(beta+eps).
    Thus their normalized masses are proportional to (K.T @ u)**(1-rho).
    Only one scalar remains: choose t to make each row sum to 1/2.
    """
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("PLOT epsilon must be positive and finite")
    if beta is not None and (not math.isfinite(beta) or beta <= 0):
        raise ValueError("PLOT beta must be positive and finite")
    c, t = -cost.double() / epsilon
    if not torch.isfinite(c).all() or not torch.isfinite(t).all():
        raise ValueError("Nonfinite PLOT log kernel")
    diff = t - c
    lo, hi = diff.min().item(), diff.max().item()
    column_mass = torch.full_like(diff, 1 / len(diff))
    for _ in range(100):
        shift = (lo + hi) / 2
        if beta is not None:
            log_mass = torch.logaddexp(c + shift, t) * (epsilon / (epsilon + beta))
            column_mass = log_mass.softmax(dim=0)
        c_mass = column_mass * (shift - diff).sigmoid()
        error = c_mass.sum().item() - 0.5
        if abs(error) < 1e-12:
            break
        if error > 0:
            hi = shift
        else:
            lo = shift
    else:
        raise ValueError("PLOT failed to match both abstract marginals")
    return torch.stack((c_mass, column_mass * (diff - shift).sigmoid()))


def _family_signature(delta, families, n_families):
    """Mean, center and normalize label changes per counterfactual family."""
    sums = delta.new_zeros(delta.shape[0], n_families, delta.shape[-1])
    sums.index_add_(1, families, delta)
    # Each family is normalized separately, so counts cancel.
    return F.normalize(sums - sums.mean(dim=-1, keepdim=True), dim=-1)


def _logits(value, shape):
    if tuple(value.shape) != shape:
        raise ValueError(f"Expected PLOT logits of shape {shape}, got {tuple(value.shape)}")
    value = value.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite PLOT logits")
    return value


@torch.no_grad()
def fit_plot(hidden_size, block_size, logits_for, labels, *,
             epsilon=1.0, beta=None, mask_batch_size=1,
             signature_mode="family_label_delta_norm"):
    """Fit joint C/T transport using controlled TRAIN pairs only.

    labels[var] = (base_tens, counterfactual_tens), integer vectors of length N
    from the corresponding controlled bank. logits_for(var, None) returns
    factual first-digit logits [N,10]. For single masks the callback takes
    [H] and returns [N,10]. If mask_batch_size > 1 it takes [K,H] and returns
    [K,N,10] even when the last chunk has just one site. Masks are CPU floats.
    """
    cost = plot_cost(hidden_size, block_size, logits_for, labels, signature_mode, mask_batch_size)
    return {
        "hidden_size": hidden_size, "block_size": block_size,
        "epsilon": epsilon, "beta": beta, "signature_mode": signature_mode,
        "cost": cost, "transport": _transport(cost, epsilon, beta),
    }


def plot_cost(hidden_size, block_size, logits_for, labels, signature_mode, mask_batch_size=1):
    """TRAIN signature costs for a full layer (one block) or its feature blocks."""
    if signature_mode not in ("family_label_delta_norm", "transition_label_delta_norm"):
        raise ValueError(f"Unknown PLOT signature mode: {signature_mode}")
    if min(hidden_size, block_size, mask_batch_size) < 1:
        raise ValueError("PLOT dimensions and mask batch size must be positive")
    n_sites = (hidden_size + block_size - 1) // block_size
    block_ids = torch.arange(hidden_size) // block_size
    cost = torch.zeros(2, n_sites)

    for row, var in enumerate(_VARIABLES):
        base, target = (torch.as_tensor(x, device="cpu") for x in labels[var])
        if (base.ndim != 1 or not base.numel() or base.shape != target.shape
                or any(x.is_floating_point() or x.min() < 0 or x.max() > 9 for x in (base, target))
                or (base == target).any()):
            raise ValueError(f"Expected changed digit labels for controlled {var}_only pairs")
        base, target = base.long(), target.long()
        if signature_mode == "family_label_delta_norm":
            # One family for each of the two controlled pair types.
            families = torch.zeros_like(base)
            n_families = 1
        else:
            # Optional subdivision avoids cancellation of opposite effects
            # (e.g. 3->4 and 4->3) on perfectly balanced training samples.
            transitions, families = torch.unique(10 * base + target, return_inverse=True)
            n_families = transitions.numel()
        abstract_delta = F.one_hot(target, 10) - F.one_hot(base, 10)
        abstract = _family_signature(abstract_delta.float()[None], families, n_families)
        if not abstract.any():
            warnings.warn(
                f"{var}_only PLOT mean label delta is zero. Consider "
                "signature_mode='transition_label_delta_norm'.", stacklevel=2,
            )
        factual = _logits(logits_for(var, None), (len(base), 10))

        for start in range(0, n_sites, mask_batch_size):
            stop = min(start + mask_batch_size, n_sites)
            masks = (torch.arange(start, stop)[:, None] == block_ids).float()
            if mask_batch_size == 1:
                patched = logits_for(var, masks[0]).unsqueeze(0)
            else:
                patched = logits_for(var, masks)
            delta = _logits(patched, (stop - start, len(base), 10)) - factual
            neural = _family_signature(delta, families, n_families)
            # C_only has identical source/base T; T_only has identical C.
            # The other abstract swap is a no-op in the current bank. Give
            # both banks equal weight despite different transition counts.
            cost[row, start:stop] += (neural - abstract).square().sum(-1).mean(-1)
            cost[1 - row, start:stop] += neural.square().sum(-1).mean(-1)

    return cost


def coarse_shortlist(layers, cost, epsilon, betas, top_k, full_layer_iia):
    """Choose one UOT beta by CAL, retaining its full top-k per row for Stage B."""
    if cost.shape != (2, len(layers)) or not layers or top_k < 1 or not betas:
        raise ValueError("Invalid coarse layer grid")
    scores, trials = {}, []
    for beta in betas:
        mass = _transport(cost, epsilon, beta)
        shortlist, best = {}, []
        for var, row in zip(_VARIABLES, mass):
            order = row.argsort(descending=True, stable=True)[:top_k]
            shortlist[var] = [layers[i] for i in order.tolist()]
            for layer in shortlist[var]:
                if (var, layer) not in scores:
                    score = float(full_layer_iia(var, layer))
                    if not 0 <= score <= 1:
                        raise ValueError("Invalid full-layer CAL IIA")
                    scores[var, layer] = score
            best.append(max(scores[var, layer] for layer in shortlist[var]))
        trials.append(dict(beta=beta, transport=mass.tolist(), shortlist=shortlist,
                           mean_best_cal_iia=sum(best) / len(best)))
    winner = max(trials, key=lambda t: t["mean_best_cal_iia"])
    return dict(layers=layers, cost=cost.tolist(), epsilon=epsilon, trials=trials,
                full_layer_cal=[dict(variable=v, layer=l, cal_iia=x)
                                for (v, l), x in scores.items()],
                selected_beta=winner["beta"], shortlist=winner["shortlist"])


def plot_candidates(fit, var, top_ks=(4,), strengths=(0.5, 1., 2., 4., 8., 16.)):
    """Yield soft feature gates for calibration, keeping transport ties stable."""
    mass = fit["transport"][_VARIABLES.index(var)]
    order = mass.argsort(descending=True, stable=True)
    width = fit["block_size"]
    seen = set()
    for requested in top_ks:
        if requested < 1:
            raise ValueError("PLOT top-k must be positive")
        k = min(requested, len(order))
        if k in seen:
            continue
        seen.add(k)
        selected = order[:k]
        weights = mass[selected]
        selected_mass = weights.sum().item()
        # Match MCQA PLOT: renormalize truncated balanced rows only.
        if fit["beta"] is None:
            weights = weights / selected_mass
        support = torch.zeros_like(mass, dtype=torch.float32)
        support[selected] = weights.float()
        gate = support[torch.arange(fit["hidden_size"]) // width]
        for strength in strengths:
            if not math.isfinite(strength) or strength <= 0:
                raise ValueError("PLOT strengths must be positive and finite")
            yield gate * strength, {
                "block_size": width, "top_k": k, "block_indices": selected.tolist(),
                "selected_mass": selected_mass, "strength": strength,
                "epsilon": fit["epsilon"], "beta": fit["beta"],
                "signature_mode": fit["signature_mode"],
            }
