"""Time-augmented Salient selection and a strictly selected-key DTW boundary.

Engineering adaptation, not a semantic classifier or an exact paper reproduction.
The selector minimizes the maximum perpendicular reconstruction error; the
matcher sees only selected vectors. No labels or action-specific rules enter it.
"""
from dataclasses import dataclass
import numpy as np
import torch

from src.event_retrieval.ivf_reference import IVFConfig, SphericalIVFFlat, row_unit

SELECTORS = ("uniform6", "salient6", "uniform_matched", "salient_adaptive")


@dataclass(frozen=True)
class SelectionConfig:
    minimum_keys: int = 6
    maximum_keys: int = 16
    residual_fraction: float = .25
    time_scale: float = 1.0


def selection_curve(sequences, time_scale=1.0):
    """Same 64-step retained raw representation on query/gallery; no reembedding.

    Positions are pelvis-relative already. Unit normalization removes frame body
    magnitude; the normalized time coordinate prevents a revisited pose from
    being treated as the same point in the selection curve. Time affects only
    selection, not the ANN or DTW feature dimensions.
    """
    values = np.asarray(sequences, dtype=np.float32)
    if values.ndim != 3 or values.shape[1] < 6 or values.shape[2] != 132 or not np.isfinite(values).all():
        raise ValueError("Expected finite (B,T>=6,132) retained raw sequences")
    pos = row_unit(values[..., :66])
    times = np.broadcast_to(np.linspace(0, time_scale, values.shape[1], dtype=np.float32)[None, :, None],
                            (len(values), values.shape[1], 1))
    return np.concatenate([times, pos], axis=-1)


def segment_errors(curves):
    """Batched high-dimensional perpendicular distances, max over interior time."""
    if curves.ndim != 3 or not torch.isfinite(curves).all():
        raise ValueError("Finite batched curves required")
    b, t, _ = curves.shape
    errors = torch.zeros((b, t, t), dtype=curves.dtype, device=curves.device)
    for start in range(t - 2):
        tail = curves[:, start + 1:] - curves[:, start:start + 1]
        squared = (tail * tail).sum(-1)
        gram = tail @ tail.transpose(1, 2)
        alpha = (gram / squared[:, None, :].clamp_min(1e-24)).clamp(0, 1)
        d2 = squared[:, :, None] - 2 * alpha * gram + alpha.square() * squared[:, None, :]
        offsets = torch.arange(t - start - 1, device=curves.device)
        interior = offsets[:, None] < offsets[None, :]
        errors[:, start, start + 1:] = torch.where(interior, d2.clamp_min(0).sqrt(), 0).amax(1)
    return errors


def bottleneck_tables(errors, maximum_keys):
    b, t, _ = errors.shape
    if not 2 <= maximum_keys <= t:
        raise ValueError("Invalid key count")
    cost = torch.full((b, maximum_keys + 1, t), torch.inf, dtype=errors.dtype, device=errors.device)
    back = torch.full((b, maximum_keys + 1, t), -1, dtype=torch.long, device=errors.device)
    cost[:, 2, 1:] = errors[:, 0, 1:]
    back[:, 2, 1:] = 0
    i = torch.arange(t, device=errors.device)
    for used in range(3, maximum_keys + 1):
        trial = torch.maximum(cost[:, used - 1, :, None], errors)
        valid = (i[:, None] >= used - 2) & (i[:, None] < i[None, :])
        values, nodes = torch.where(valid, trial, torch.inf).min(1)
        cost[:, used, used - 1:] = values[:, used - 1:]
        back[:, used, used - 1:] = nodes[:, used - 1:]
    return cost, back


def select_batch(sequences, config=SelectionConfig(), device="cuda"):
    curves = selection_curve(sequences, config.time_scale)
    e = segment_errors(torch.as_tensor(curves, device=device))
    max_k = min(config.maximum_keys, curves.shape[1])
    costs, backs = bottleneck_tables(e, max_k)
    terminal = costs[:, :, -1].cpu().numpy()
    back = backs.cpu().numpy()
    b, t, _ = curves.shape
    counts = np.full(b, max_k, dtype=np.int64)
    target = terminal[:, 2] * config.residual_fraction
    for row in range(b):
        eligible = np.flatnonzero(terminal[row, config.minimum_keys:max_k + 1] <= target[row] + 1e-6)
        if len(eligible):
            counts[row] = int(eligible[0]) + config.minimum_keys
    def path(row, k):
        result, node = [t - 1], t - 1
        for used in range(k, 2, -1):
            node = int(back[row, used, node])
            if node < 0:
                raise RuntimeError("Invalid predecessor")
            result.append(node)
        result.append(0)
        return np.array(sorted(result), dtype=np.int64)
    indices = {s: np.full((b, max_k), -1, dtype=np.int64) for s in SELECTORS}
    for row in range(b):
        n = int(counts[row])
        for s, frame_ids in (
            ("uniform6", np.rint(np.linspace(0, t - 1, 6)).astype(int)),
            ("salient6", path(row, 6)),
            ("uniform_matched", np.rint(np.linspace(0, t - 1, n)).astype(int)),
            ("salient_adaptive", path(row, n)),
        ):
            indices[s][row, :len(frame_ids)] = frame_ids
    achieved = terminal[np.arange(b), counts]
    return indices, {"counts": counts, "endpoint_error": terminal[:, 2], "achieved_error": achieved,
                     "target_error": target, "target_met": achieved <= target + 1e-6,
                     "salient6_error": terminal[:, 6], "error_curve": terminal[:, 2:]}


def gather_keys(sequences, indices):
    """Padding is explicit, never substituted with a real frame in matching."""
    a, ix = np.asarray(sequences), np.asarray(indices)
    if a.ndim != 3 or ix.ndim != 2 or len(a) != len(ix):
        raise ValueError("Batch shapes do not match")
    mask = ix >= 0
    if np.any(mask.sum(1) < 1) or np.any(ix[mask] >= a.shape[1]):
        raise ValueError("Invalid selected index")
    for row, valid in zip(ix, mask):
        if np.any(np.diff(row[valid]) <= 0):
            raise ValueError("Selected keys must be strictly time ordered")
    keys = a[np.arange(len(a))[:, None], ix.clip(0)].copy()
    keys[~mask] = 0
    return keys.astype(np.float32), mask


def key_dtw(query_keys, gallery_keys, gallery_mask, band=.15):
    """Cost of monotone alignment of SELECTED tokens, with ragged masking.

    Same cosine local cost and min-accumulated-path/post-hoc-length normalization
    as the legacy matcher. This does NOT optimize the minimum mean-cost path.
    Key times, full-motion frames, captions and query action IDs are not inputs.
    """
    q, g, mask = query_keys, gallery_keys, gallery_mask
    if q.ndim != 2 or g.ndim != 3 or q.shape[1] != g.shape[2] or mask.shape != g.shape[:2]:
        raise ValueError("Expected query(Kq,D), gallery(B,Kmax,D), mask(B,Kmax)")
    if not 0 < band <= 1 or not torch.isfinite(q).all() or not torch.isfinite(g[mask]).all():
        raise ValueError("Invalid values/band")
    lengths = mask.sum(1).long()
    if len(q) == 0 or torch.any(lengths < 1):
        raise ValueError("Empty selected-key sequence")
    prefix = torch.arange(g.shape[1], device=g.device)[None] < lengths[:, None]
    if not torch.equal(mask, prefix):
        raise ValueError("Keys must be compacted before padding")
    q = torch.nn.functional.normalize(q.float(), dim=-1)
    g = torch.nn.functional.normalize(torch.where(mask[..., None], g, 0).float(), dim=-1)
    costs = 1 - torch.einsum("id,bjd->bij", q, g)
    batch, tq, tg = costs.shape
    width = torch.maximum(torch.ceil(torch.maximum(lengths, torch.full_like(lengths, tq)) * band).long(),
                          (lengths - tq).abs()).clamp_min(1)
    previous = torch.full((batch, tg + 1), torch.inf, device=q.device)
    plen = torch.zeros((batch, tg + 1), dtype=torch.long, device=q.device)
    previous[:, 0] = 0
    for i in range(1, tq + 1):
        current = torch.full_like(previous, torch.inf)
        clen = torch.zeros_like(plen)
        for j in range(1, tg + 1):
            choices = torch.stack([previous[:, j], current[:, j - 1], previous[:, j - 1]], 1)
            values, chosen = choices.min(1)
            sizes = torch.stack([plen[:, j], clen[:, j - 1], plen[:, j - 1]], 1)
            valid = (j <= lengths) & (abs(i - j) <= width)
            current[:, j] = torch.where(valid, costs[:, i - 1, j - 1] + values, torch.inf)
            clen[:, j] = torch.where(valid, sizes.gather(1, chosen[:, None])[:, 0] + 1, 0)
        previous, plen = current, clen
    value = previous.gather(1, lengths[:, None])[:, 0] / plen.gather(1, lengths[:, None])[:, 0].clamp_min(1)
    if not torch.isfinite(value).all():
        raise RuntimeError("Unreachable/nonfinite DTW path")
    return value


class KeyANN:
    """Explicit token->motion mapping; never divide by a fixed K for ragged keys."""
    def __init__(self, keys, mask, device="cuda"):
        self.mask = np.asarray(mask, dtype=bool)
        self.tokens = row_unit(np.asarray(keys)[..., :66])
        self.owner = np.broadcast_to(np.arange(len(keys))[:, None], self.mask.shape)[self.mask]
        self.flat = self.tokens[self.mask]
        self.index = SphericalIVFFlat(IVFConfig()).fit(self.flat, device=torch.device(device))

    def candidates(self, query_keys, count=100):
        q = row_unit(np.asarray(query_keys)[..., :66])
        hits, _ = self.index.search(q)
        pool = np.unique(self.owner[hits])
        pairwise = q @ self.tokens.reshape(-1, 66).T
        pairwise = pairwise.reshape(len(q), len(self.tokens), self.tokens.shape[1])
        pairwise = np.where(self.mask[None], pairwise, -np.inf)
        dense = pairwise.max(2).mean(0).astype(np.float32)
        exact = np.argsort(-dense, kind="stable")[:count]
        fallback = len(pool) < count
        if fallback:
            pool = np.union1d(pool, exact)
        chosen = pool[np.argsort(-dense[pool], kind="stable")[:count]]
        return {"candidates": chosen, "dense_scores": dense, "exact_top100_overlap": len(set(chosen) & set(exact)) / count,
                "fallback": fallback, "pool_count": len(pool)}
