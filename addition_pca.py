"""Shared, train-only PCA for Addition mask baselines."""

import hashlib
import json
from pathlib import Path
import tempfile

import torch

from addition_das import collect_layer_states


@torch.no_grad()
def fit_pca(observations, rank):
    """Centered SVD. Columns of components are ordered by decreasing variance."""
    n, hidden = observations.shape
    if not 1 <= rank <= min(n - 1, hidden):
        raise ValueError(f"PCA rank {rank} exceeds centered shape limit {min(n - 1, hidden)}")
    x = observations.cpu().double()
    mean = x.mean(0)
    _, values, vh = torch.linalg.svd(x - mean, full_matrices=False)
    if values[rank - 1] <= values[0] * max(n, hidden) * torch.finfo(x.dtype).eps:
        raise ValueError(f"Insufficient nonzero variance for PCA rank {rank}. Reduce --pca-rank.")
    return dict(mean=mean.float(), components=vh[:rank].T.float().contiguous(),
                singular_values=values[:rank].clone(), n_observations=n)


def layer_pca(model, banks, layer, manifest, root):
    """Share the same PCs across methods, C/T and seeds, including parallel Slurm tasks."""
    import fcntl
    rank = manifest["pca_rank"]
    key = dict(version=1, layer=layer, rank=rank, train_sha256=manifest["pca_train_sha256"],
               model=manifest["data"]["model"], revision=manifest["pca_revision"],
               hidden=model.config.hidden_size, batch_size=manifest["eval_batch_size"])
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    directory = Path(root).parent / "pca"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"L{layer}_{digest}.pt"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            observations = []
            for var in ("C", "T"):
                # The factual banks contain alternating base/source prompts.
                b = banks[var + "_factual"]["train"]
                observations.append(collect_layer_states(
                    model, b["input_ids"], b["attention_mask"], b["positions"],
                    layer, manifest["eval_batch_size"]))
            fit = fit_pca(torch.cat(observations), rank)
            with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
                tmp = Path(stream.name)
            try:
                torch.save(dict(fit, key=key), tmp)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        fit = torch.load(path, map_location="cpu", weights_only=True)
    u = fit["components"]
    if fit["key"] != key or u.shape != (key["hidden"], rank) or not torch.isfinite(u).all():
        raise RuntimeError(f"Invalid PCA cache: {path}")
    return u, hashlib.sha256(u.numpy().tobytes()).hexdigest()


@torch.no_grad()
def fit_dbm_pca(model, train_bank, layer, batch_size):
    """MCQA standardized full PCA, separately for each variable's controlled TRAIN pairs."""
    base, source = [
        collect_layer_states(model, train_bank[side + "_input_ids"],
                             train_bank[side + "_attention_mask"], train_bank[side + "_positions"],
                             layer, batch_size).cpu().float()
        for side in ("base", "source")
    ]
    if base.shape != source.shape or not len(base):
        raise ValueError("Expected nonempty paired TRAIN observations")
    x = torch.cat([part for pair in zip(base.split(batch_size), source.split(batch_size))
                   for part in pair])
    standardized = (x - x.mean(0)) / x.std(0, unbiased=True).clamp_min(1e-6)
    # Use the shape bound, including degenerate directions, as in MCQA.
    # Swaps operate on raw residual differences in the resulting directions.
    rank = min(len(x) - 1, x.size(1))
    return torch.linalg.svd(standardized, full_matrices=False).Vh[:rank].T.contiguous()
