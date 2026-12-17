# model_hop_masked_light_v2.py
"""
Lightweight hop-masked multi-head transformer.

Core features:
- Hop-masked attention (contiguous/window/single/interleaved/alternating modes)
- Multi-hop attention (every head × every hop)
- Global heads (unrestricted attention)
- Adjacency-power walk-count blending
- Dynamic cross-hop mixer
- Block-diagonal output projection
- Edge features via BondEncoder
- Post-transformer GATv2 layers
"""

from __future__ import annotations

import json
import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch
from torch_geometric.nn import global_add_pool, global_mean_pool, GATv2Conv

from models import build_node_encoder, build_bond_encoder, LinearBondEncoder


_NEG_INF = float("-inf")


# ---------------------------------------------------------------------------
# Head-to-hop assignment.
# ---------------------------------------------------------------------------
def _split_contiguous(lst: Sequence[int], k: int) -> List[List[int]]:
    """Split ``lst`` into ``k`` roughly-equal contiguous chunks."""
    n = len(lst)
    sizes = [n // k + (1 if i < n % k else 0) for i in range(k)]
    out, i = [], 0
    for s in sizes:
        out.append(list(lst[i:i + s]))
        i += s
    return out


def build_head_hop_sets(
    max_hops: int,
    num_heads: int,
    mode: str = "contiguous",
    window: int = 1,
    include_self: bool = True,
    num_global_heads: int = 0,
    hop_file: Optional[str] = None,
) -> List[Optional[List[int]]]:
    """Assign a hop set to each attention head."""
    K = max_hops
    H_restricted = num_heads - num_global_heads
    if H_restricted < 0:
        raise ValueError(
            f"num_global_heads={num_global_heads} > num_heads={num_heads}"
        )

    if H_restricted == 0:
        return [None] * num_heads

    if mode == "contiguous":
        hops = list(range(1, K))
        sets = _split_contiguous(hops, H_restricted)
    elif mode == "window":
        if H_restricted == 1:
            centres = [(1 + K - 1) // 2]
        else:
            centres = [
                int(round(1 + i * (K - 2) / (H_restricted - 1)))
                for i in range(H_restricted)
            ]
        sets = [
            list(range(max(1, c - window), min(K, c + window + 1)))
            for c in centres
        ]
    elif mode == "single":
        if H_restricted != K - 1:
            raise ValueError(
                f"single mode requires num_heads-num_global_heads == K-1; "
                f"got {H_restricted} restricted heads vs K-1={K-1}"
            )
        sets = [[i + 1] for i in range(H_restricted)]
    elif mode == "interleaved":
        if H_restricted == 1:
            centres = [0]
        else:
            centres = [
                int(round(i * (K - 1) / (H_restricted - 1)))
                for i in range(H_restricted)
            ]
        sets = []
        for c in centres:
            hops = {c}
            n = 1
            while True:
                added = False
                lo = c - window * n
                hi = c + window * n
                if lo >= 0:
                    hops.add(lo)
                    added = True
                if hi < K:
                    hops.add(hi)
                    added = True
                if not added:
                    break
                n += 1
            sets.append(sorted(hops))
    elif mode == "alternating":
        even_hops = [k for k in range(0, K) if k % 2 == 0]
        sets = [even_hops] * H_restricted
    elif mode == "file":
        if hop_file is None:
            raise ValueError(
                "hop_mode='file' requires --hop_file to be specified"
            )
        with open(hop_file, "r") as f:
            raw = json.load(f)
        all_sets: List[Optional[List[int]]] = [None] * num_heads
        for key, hops in raw.items():
            head_idx = int(key) - 1
            if head_idx < 0 or head_idx >= num_heads:
                raise ValueError(
                    f"Head key {key} (0-indexed: {head_idx}) out of range "
                    f"for num_heads={num_heads}"
                )
            all_sets[head_idx] = sorted(int(h) for h in hops)
        if include_self:
            all_sets = [
                sorted(set([0] + s)) if s is not None else None
                for s in all_sets
            ]
        return all_sets
    else:
        raise ValueError(f"Unknown hop assignment mode: {mode}")

    if include_self:
        sets = [sorted(set([0] + s)) for s in sets]

    return sets + [None] * num_global_heads


def _build_alternating_hop_sets(
    max_hops: int,
    num_heads: int,
    include_self: bool = True,
    num_global_heads: int = 0,
) -> Tuple[List[Optional[List[int]]], List[Optional[List[int]]]]:
    """Build two hop-set lists for the 'alternating' mode."""
    K = max_hops
    H_restricted = num_heads - num_global_heads
    even_hops = [k for k in range(0, K) if k % 2 == 0]
    odd_hops  = [k for k in range(0, K) if k % 2 == 1]
    if include_self and 0 not in odd_hops:
        odd_hops = sorted([0] + odd_hops)
    even_sets = [[0, i] for i in even_hops[1:H_restricted+1]] + [None] * num_global_heads
    odd_sets  = [[0, i] for i in odd_hops[1:H_restricted+1]]  + [None] * num_global_heads
    return even_sets, odd_sets


# ---------------------------------------------------------------------------
# Block-diagonal linear: per-head projection with no cross-head mixing.
# ---------------------------------------------------------------------------
class BlockDiagLinear(nn.Module):
    """Block-diagonal linear projection — no cross-head mixing."""

    def __init__(self, num_heads: int, in_dim: int, out_dim: Optional[int] = None):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        self.num_heads = num_heads
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.Parameter(torch.empty(num_heads, in_dim, out_dim))
        self.bias = nn.Parameter(torch.zeros(num_heads, out_dim))
        for h in range(num_heads):
            nn.init.kaiming_uniform_(self.weight[h], a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, _ = x.shape
        H = self.num_heads
        x = x.view(B, N, H, self.in_dim)
        out = torch.einsum("bnhd,hde->bnhe", x, self.weight) + self.bias
        return out.reshape(B, N, H * self.out_dim)


# ---------------------------------------------------------------------------
# Normalization layers.
# ---------------------------------------------------------------------------
class LayerNormWrap(nn.Module):
    """nn.LayerNorm with a (x, node_mask) signature."""

    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, node_mask: Optional[torch.Tensor] = None):
        return self.norm(x)


class RMSNorm(nn.Module):
    """Root-mean-square layer norm."""

    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, node_mask: Optional[torch.Tensor] = None):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight


class GraphNorm(nn.Module):
    """Masked GraphNorm over the dense node tensor."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(dim))
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor, node_mask: Optional[torch.Tensor] = None):
        if node_mask is None:
            m = x.new_ones(x.shape[0], x.shape[1], 1)
        else:
            m = node_mask.unsqueeze(-1).to(x.dtype)
        cnt = m.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (x * m).sum(dim=1, keepdim=True) / cnt
        out = x - self.alpha * mean
        var = ((out * m) ** 2).sum(dim=1, keepdim=True) / cnt
        out = out / torch.sqrt(var + self.eps)
        out = self.gamma * out + self.beta
        return out * m


def build_norm(norm_type: str, dim: int) -> nn.Module:
    if norm_type == "layer":
        return LayerNormWrap(dim)
    if norm_type == "rms":
        return RMSNorm(dim)
    if norm_type == "graph":
        return GraphNorm(dim)
    raise ValueError(f"Unknown norm_type: {norm_type}")


# ---------------------------------------------------------------------------
# Attention-based graph readout (Set-Transformer PMA).
# ---------------------------------------------------------------------------
class AttentionReadout(nn.Module):
    """Pool node embeddings into one graph vector via learnable query."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim) * hidden_dim ** -0.5)
        self.attn = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )

    def forward(self, x: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
        """x: (B, N, d); node_mask: (B, N) bool True=real -> (B, d)."""
        B = x.shape[0]
        q = self.query.expand(B, 1, -1)
        out, _ = self.attn(q, x, x, key_padding_mask=~node_mask)
        return out.squeeze(1)


# ---------------------------------------------------------------------------
# Dynamic cross-hop mixer.
# ---------------------------------------------------------------------------
class DynamicCrossHopMixer(nn.Module):
    """Per-node attention across the H per-head outputs (each Dh slice is one
    head / hop set). Used inside the attention module, before out_proj."""

    def __init__(self, num_heads: int, head_dim: int, dropout: float = 0.0,
                 use_hop_embedding: bool = False, max_hops: Optional[int] = None,
                 hop_membership: Optional[torch.Tensor] = None,
                 one_linear: bool = False):
        super().__init__()
        self.H = num_heads
        self.Dh = head_dim
        # Output projection: Linear -> GELU -> Linear (default) or one Linear.
        self.out = (nn.Linear(head_dim, head_dim) if one_linear else
                    nn.Sequential(nn.Linear(head_dim, head_dim), nn.GELU(),
                                  nn.Linear(head_dim, head_dim)))
        self.drop = nn.Dropout(dropout)
        self.hop_tag_drop = nn.Dropout(dropout)
        self.scale = head_dim ** -0.5

        if not use_hop_embedding:
            self.hop_mode = "none"
        elif hop_membership is not None:
            self.hop_mode = "membership"
            self.hop_embedding = nn.Embedding(max_hops, head_dim)
            scaled_std = 0.02 * (head_dim ** -0.5)
            nn.init.normal_(self.hop_embedding.weight, mean=0.0, std=scaled_std)
            self.register_buffer("hop_membership", hop_membership.float())
        else:
            self.hop_mode = "head"
            self.hop_embedding = nn.Embedding(num_heads, head_dim)

        multiplier = 2 if self.hop_mode != "none" else 1
        self.q = nn.Linear(head_dim * multiplier, head_dim)
        self.k = nn.Linear(head_dim * multiplier, head_dim)
        self.v = nn.Linear(head_dim * multiplier, head_dim)

    def forward(self, x: torch.Tensor,
                head_valid_mask: Optional[torch.Tensor] = None,
                hop_tag: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, N, H*Dh) -> (B, N, H*Dh) with dynamic cross-hop mixing."""
        B, N, d = x.shape
        x = x.view(B, N, self.H, self.Dh)

        if self.hop_mode == "membership":
            tag = (self.hop_membership @ self.hop_embedding.weight)
            tag = self.hop_tag_drop(tag.view(1, 1, self.H, self.Dh).expand(B, N, self.H, self.Dh))
            x = torch.cat([x, tag], dim=-1)
        elif self.hop_mode == "head":
            tag = self.hop_tag_drop(self.hop_embedding.weight.view(1, 1, self.H, self.Dh).expand(B, N, self.H, self.Dh))
            x = torch.cat([x, tag], dim=-1)

        q = self.q(x)
        k = self.k(x)
        v = self.v(x)

        attn = torch.einsum('bnhd,bnkd->bnhk', q, k) * self.scale

        if head_valid_mask is None:
            attn = F.softmax(attn, dim=-1)
        elif head_valid_mask.ndim == 2:
            # Exact historical graph-level mixer mask.
            attn = attn.masked_fill(~head_valid_mask[:, None, None, :], _NEG_INF)
            attn = torch.nan_to_num(F.softmax(attn, dim=-1), nan=0.0)
        else:
            # B,N,H: missing sources cannot contribute to a mix.
            valid_keys = head_valid_mask[:, :, None, :]
            attn = attn.masked_fill(~valid_keys, torch.finfo(attn.dtype).min)
            attn = F.softmax(attn, dim=-1).masked_fill(~valid_keys, 0.0)
        attn = self.drop(attn)

        out = torch.einsum('bnhk,bnkd->bnhd', attn, v)
        out = self.out(out)
        if hop_tag is not None:  # (H, Dh)
            out = out + hop_tag.view(1, 1, self.H, self.Dh)

        if head_valid_mask is not None:
            mask = (head_valid_mask[:, None, :, None]
                    if head_valid_mask.ndim == 2 else head_valid_mask[..., None])
            out = out * mask.to(out.dtype)

        return out.reshape(B, N, d)


# ---------------------------------------------------------------------------
# Path-aware embeddings added to K and V.
# ---------------------------------------------------------------------------
def parse_path_node_terms(spec: str) -> frozenset:
    """'all' -> {edge, src, dst}; otherwise a comma list of edge, src, dst."""
    allowed = ("edge", "src", "dst")
    if spec.strip() == "all":
        return frozenset(allowed)
    terms = [t.strip() for t in spec.split(",") if t.strip()]
    bad = [t for t in terms if t not in allowed]
    if bad or not terms:
        raise ValueError(f"path_node_terms must be 'all' or a comma list of "
                         f"{allowed}; got {spec!r}")
    return frozenset(terms)


class PathEmbedder(nn.Module):
    """Dense (B, N, N, d) path embeddings, shared by all layers and heads.

    P[b,s,t] = LayerNorm( (1/sqrt(k)) * sum_{r=1..k, edge (u->v) at position r on SP(s,t)}
                   MLP([x_u ; BondEnc(e_uv) ; x_v ; pos_emb[r-1]])
             + hop_emb[d(s,t)] )
    The per-edge MLP binds endpoint nodes and edge content to their position
    before the sum (a plain sum of position-added terms is invariant to
    reordering the edges). Without edge features the BondEnc(e) input is 0.
    The MLP input depends only on (edge, r), so it is computed per level for
    all edges and gathered by edge id, not per (s, t) pair.
    one_linear=True drops the MLP's output layer: GELU(W[x_u ; e ; x_v ; pos]).
    path_node_terms selects the MLP inputs besides pos: 'all' or a comma list
    of edge, src, dst (an omitted input contributes 0).
    hop_emb rows: 0..K-1 = distance, K = beyond K-1 / unreachable,
    K+1 = global-head tag for the cross-hop mixer.
    Edge term is used whenever batch.edge_attr is present.
    """

    def __init__(self, hidden_dim: int, max_hops: int,
                 dataset_name: str = "Peptides-func",
                 edge_feat_dim: Optional[int] = None,
                 path_node_terms: str = "all",
                 one_linear: bool = False,
                 path_norm: str = "sum",
                 path_ties: str = "single",
                 path_pool: str = "sum",
                 path_attn_heads: int = 4):
        super().__init__()
        # 'sum': edges of a path weighted equally (sum / sqrt(k)).
        # 'attn': also a query-weighted summary A[s,t] = sum_r a_r v_r with
        # a_r = softmax_r(q_s . k_r) over the path's edges, query from the start
        # node s, computed level by level with a streaming softmax.
        if path_pool not in ("sum", "attn"):
            raise ValueError(f"path_pool must be 'sum' or 'attn', got {path_pool!r}")
        if path_pool == "attn" and hidden_dim % path_attn_heads:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by "
                             f"path_attn_heads={path_attn_heads}")
        self.path_pool = path_pool
        self.att_heads = path_attn_heads
        # 'single': one shortest path per pair (Floyd-Warshall pred).
        # 'uniform': average over all shortest paths (needs tie triples from
        # the collate, data._tie_triples).
        if path_ties not in ("single", "uniform"):
            raise ValueError(f"path_ties must be 'single' or 'uniform', got {path_ties!r}")
        self.path_ties = path_ties
        # Where the LayerNorm sits: "sum" (after the path sum; cancels the
        # 1/sqrt(k) scale), "term" (on each per-edge term before the sum) or "none".
        if path_norm not in ("sum", "term", "none"):
            raise ValueError(f"path_norm must be sum|term|none, got {path_norm!r}")
        self.path_norm = path_norm
        # Which inputs enter MLP([x_u ; e ; x_v ; pos]): "all" or a comma list of
        # edge, src, dst (pos is always used).
        self.terms = parse_path_node_terms(path_node_terms)
        d, std = hidden_dim, 0.02 * hidden_dim ** -0.5
        self.K = max_hops
        self.pos_emb = nn.Embedding(max_hops, d)
        self.hop_emb = nn.Embedding(max_hops + 2, d)
        nn.init.normal_(self.pos_emb.weight, std=std)
        nn.init.normal_(self.hop_emb.weight, std=std)
        # MLP([x_u ; e ; x_v ; pos_r]); first layer split per input block:
        # W1 [x_u; e; x_v; pos] = W_s x_u + W1_e e + W_t x_v + W1_p pos.
        self.W_s = nn.Linear(d, d, bias=False)
        self.W_t = nn.Linear(d, d)
        self.edge_pos_in_e = nn.Linear(d, d, bias=False)
        self.edge_pos_in_p = nn.Linear(d, d, bias=False)
        # one_linear: term = GELU(W[x_u ; e ; x_v ; pos]) (no output layer; the
        # GELU is kept so content stays bound to position).
        self.edge_pos_out = None if one_linear else nn.Linear(d, d)
        self.edge_enc = build_bond_encoder(d, dataset_name=dataset_name,
                                           edge_feat_dim=edge_feat_dim)
        self.norm = nn.LayerNorm(d)  # scale of P set here; per-layer gate in MHA
        if path_pool == "attn":
            self.att_q = nn.Linear(d, d)              # query from the start node
            self.att_k = nn.Linear(d, d, bias=False)  # key per (edge, position) term
            self.att_v = nn.Linear(d, d)              # value per (edge, position) term
            # P = sum part + att_mix(A); att_mix starts at 0, so training starts
            # from the 'sum' model.
            self.att_mix = nn.Linear(d, d)
            nn.init.zeros_(self.att_mix.weight)
            nn.init.zeros_(self.att_mix.bias)
        self._tag_cache = {}  # hop-set content -> (H, K+2) membership (not saved)
        # Continuous edge features: GELU after the Linear bond encoder.
        # Categorical encoders (embedding lookups) are used as is.
        self.edge_act = (nn.GELU() if isinstance(self.edge_enc, LinearBondEncoder)
                         else nn.Identity())

    def _edge_pos_terms(self, Ein: torch.Tensor, Pin: torch.Tensor, k: int):
        """MLP([x_u ; e ; x_v ; pos_{k-1}]) for every edge (E+1, d); Ein holds the
        first-layer edge + node blocks; last row (no edge) = 0."""
        h = F.gelu(Ein + Pin[k - 1])
        T = h if self.edge_pos_out is None else self.edge_pos_out(h)
        T = T.float()          # autocast returns bf16; the path sum stays fp32
        if self.path_norm == "term":
            T = self.norm(T)
        return torch.cat([T, T.new_zeros(1, T.shape[1])])

    def _att_scores(self, Q, T, b, s, eid):
        """Score z (n, h) and value v (n, h, dh) of the new edge for each pair."""
        h = self.att_heads
        dh = T.shape[1] // h
        # Keys / values once per edge (E+1 rows), then gathered per pair.
        kk = self.att_k(T)[eid].view(-1, h, dh)
        vv = self.att_v(T)[eid].view(-1, h, dh)
        z = (Q[b, s] * kk).sum(-1) * dh ** -0.5
        return z, vv

    @staticmethod
    def _att_extend(z, v, parent=None):
        """Streaming softmax: extend a parent state (M, D, N) by one edge.

        M: running max (n, h), detached (softmax is shift invariant);
        D: sum exp(z - M) (n, h);  N: sum exp(z - M) v (n, h, dh).
        """
        if parent is None:
            M = z.detach()
            e = torch.exp(z - M)
            return M, e, e[..., None] * v
        Mp, Dp, Np = parent
        M = torch.maximum(Mp, z.detach())
        a, e = torch.exp(Mp - M), torch.exp(z - M)
        return M, Dp * a + e, Np * a[..., None] + e[..., None] * v

    def hop_tags(self, hop_sets: List[Optional[List[int]]], H: int) -> torch.Tensor:
        """(H, Dh): mean hop_emb over each head's hop set, head-h slice.

        The (H, K+2) membership matrix is built once per distinct hop-set
        content and device (cache keyed by content, so lists rebuilt each
        forward still hit). Only the small einsum runs per forward.
        """
        W = self.hop_emb.weight
        Dh = W.shape[1] // H
        key = (tuple(None if hs is None else tuple(hs) for hs in hop_sets),
               H, str(W.device))
        M = self._tag_cache.get(key)
        if M is None:
            M = torch.zeros(H, self.K + 2)
            for h, hs in enumerate(hop_sets):
                idx = [k for k in hs if 0 <= k < self.K] if hs is not None else []
                if idx:
                    M[h, idx] = 1.0 / len(idx)
                else:
                    M[h, self.K + 1] = 1.0
            M = M.to(W.device)
            self._tag_cache[key] = M
        # tag_h = M[h] @ W[:, h*Dh:(h+1)*Dh]
        return torch.einsum("hk,khd->hd", M.to(W.dtype), W.view(-1, H, Dh))

    def forward(self, x, edge_attr, edge_map, dist_masks, pred, node_mask,
                levels=None, edge_coords=None):
        """levels: optional per-level index lists from data._path_levels.
        If given, no per-level nonzero() (GPU->CPU sync) is needed.
        edge_map: (B, N, N) edge id of (u->v), -1 if none.
        edge_coords: optional (g, u, v) dense coordinates of each edge id;
        derived from edge_map if omitted (one nonzero())."""
        B, N, d = x.shape
        dev = x.device

        K = dist_masks.shape[1]
        L = min(K - 1, self.pos_emb.num_embeddings)

        # First-layer input of MLP([x_u ; e ; x_v ; pos]) per edge (E, d); the
        # position block is added per level in _edge_pos_terms.
        if edge_coords is None:
            # Assumes no duplicate (u, v) edges (each edge id appears in edge_map).
            g, u, v = (edge_map >= 0).nonzero(as_tuple=True)
            order = edge_map[g, u, v].argsort()
            g, u, v = g[order], u[order], v[order]
        else:
            g, u, v = edge_coords
        Ein = self.W_t.bias.float().expand(g.numel(), d)   # first-layer bias
        if "src" in self.terms:
            Ein = Ein + F.linear(x[g, u], self.W_s.weight).float()
        if "dst" in self.terms:
            Ein = Ein + F.linear(x[g, v], self.W_t.weight).float()
        if "edge" in self.terms and edge_attr is not None:
            Ein = Ein + self.edge_pos_in_e(self.edge_act(self.edge_enc(edge_attr))).float()
        Pin = self.edge_pos_in_p(self.pos_emb.weight[:L]).float()
        out = x.new_zeros(B, N, N, d, dtype=torch.float32)
        prev = None
        attn = self.path_pool == "attn"
        if attn:
            if levels is None or levels["ptr"].numel() - 1 != L:
                raise ValueError("path_pool='attn' needs the per-level index lists "
                                 "from the collate (path_data['levels'])")
            Q = self.att_q(x.float()).float().view(B, N, self.att_heads, -1)
            outA = x.new_zeros(B, N, N, d, dtype=torch.float32)
            prevA = None
        if self.path_ties == "uniform":
            if levels is None or "tptr" not in levels or levels["ptr"].numel() - 1 != L:
                raise ValueError("path_ties='uniform' needs tie triples from the collate "
                                 "(collate_with_dist_masks(path_ties='uniform')) with "
                                 "max_hops matching the model")
            ptr, tptr = levels["ptr"].tolist(), levels["tptr"].tolist()
            lb, ls, lt = (levels[k].to(dev, non_blocking=True).long() for k in ("b", "s", "t"))
            tb, tp, tt, tch, tpar = (levels[k].to(dev, non_blocking=True).long()
                                     for k in ("tb", "tp", "tt", "tchild", "tparent"))
            tw = levels["tw"].to(dev, non_blocking=True).float()
            for k in range(1, L + 1):
                lo, hi = ptr[k - 1], ptr[k]
                if hi == lo:
                    break
                a, z = tptr[k - 1], tptr[k]
                # S_k[s,t] = sum_p w_p (S_{k-1}[s,p] + T(p->t)), w_p = c(s,p)/c(s,t):
                # the average over all shortest s->t paths.
                T = self._edge_pos_terms(Ein, Pin, k)
                eid = edge_map[tb[a:z], tp[a:z], tt[a:z]]
                C = T[eid]
                if k > 1:
                    C = C + prev[tpar[a:z]]
                S = C.new_zeros(hi - lo, d).index_add_(0, tch[a:z], C * tw[a:z, None])
                prev = S
                out[lb[lo:hi], ls[lo:hi], lt[lo:hi]] = S / math.sqrt(k)
                if attn:
                    # Extend each predecessor's state by its edge p->t, then merge
                    # the states of all tied predecessors with weights w_p:
                    # one softmax over every (shortest path, edge) of the pair.
                    ch = tch[a:z]
                    zt, vt = self._att_scores(Q, T, tb[a:z], ls[lo:hi][ch], eid)
                    par = None if k == 1 else tuple(st[tpar[a:z]] for st in prevA)
                    Mt, Dt, Nt = self._att_extend(zt, vt, par)
                    n, h = hi - lo, self.att_heads
                    Mc = Mt.new_full((n, h), float("-inf")).scatter_reduce(
                        0, ch[:, None].expand(-1, h), Mt, reduce="amax")
                    r = torch.exp(Mt - Mc[ch]) * tw[a:z, None]
                    Dc = Mt.new_zeros(n, h).index_add_(0, ch, r * Dt)
                    Nc = Nt.new_zeros(n, h, Nt.shape[-1]).index_add_(0, ch, r[..., None] * Nt)
                    prevA = (Mc, Dc, Nc)
                    outA[lb[lo:hi], ls[lo:hi], lt[lo:hi]] = (Nc / Dc[..., None]).reshape(n, d)
        elif levels is not None and levels["ptr"].numel() - 1 == L:
            ptr = levels["ptr"].tolist()                    # CPU tensor: no sync
            lb, ls, lt, lp = (levels[k].to(dev, non_blocking=True).long()
                              for k in ("b", "s", "t", "p"))
            lpar = levels["parent"].to(dev, non_blocking=True).long()
            for k in range(1, L + 1):
                lo, hi = ptr[k - 1], ptr[k]
                if hi == lo:
                    break
                b, s, t, p = lb[lo:hi], ls[lo:hi], lt[lo:hi], lp[lo:hi]
                T = self._edge_pos_terms(Ein, Pin, k)
                eid = edge_map[b, p, t]
                S = T[eid]
                if k > 1:
                    S = S + prev[lpar[lo:hi] - ptr[k - 2]]  # parent is in level k-1
                prev = S
                out[b, s, t] = S / math.sqrt(k)
                if attn:
                    za, va = self._att_scores(Q, T, b, s, eid)
                    par = None if k == 1 else tuple(
                        st[lpar[lo:hi] - ptr[k - 2]] for st in prevA)
                    prevA = self._att_extend(za, va, par)
                    Mx, Dn, Nm = prevA
                    outA[b, s, t] = (Nm / Dn[..., None]).reshape(hi - lo, d)
        else:
            pred = pred.to(dev).long()
            row_of = torch.full((B, N, N), -1, dtype=torch.long, device=dev)
            for k in range(1, L + 1):
                b, s, t = (dist_masks[:, k] > 0).nonzero(as_tuple=True)
                if b.numel() == 0:
                    break
                p = pred[b, s, t]
                S = self._edge_pos_terms(Ein, Pin, k)[edge_map[b, p, t]]
                if k > 1:
                    S = S + prev[row_of[b, s, p]]
                row_of[b, s, t] = torch.arange(b.numel(), device=dev)
                prev = S
                out[b, s, t] = S / math.sqrt(k)

        # Pair-distance embedding d(s,t); K = beyond K-1 / unreachable.
        has = dist_masks.bool().any(1)
        didx = dist_masks.float().argmax(1)
        didx[~has] = self.K
        if attn:
            out = out + self.att_mix(outA)
        out = out + self.hop_emb(didx)
        if self.path_norm == "sum":
            out = self.norm(out)
        pair = node_mask[:, :, None] & node_mask[:, None, :]
        return out * pair.unsqueeze(-1).to(out.dtype)


# ---------------------------------------------------------------------------
# Diagnostics: per-head ||k||, ||P||, output-norm share (eval only).
# ---------------------------------------------------------------------------
@torch.no_grad()
def _accumulate_attn_stats(mod, k, out, node_mask, pair_mask,
                           P_raw=None, path_v=None):
    """k, out, path_v: (B,H,N,Dh); P_raw: (B,N,N,H,Dh) before gate;
    pair_mask: (B,H|1,N,N) bool of attended pairs."""
    nm = node_mask[:, None, :].to(k.dtype)                       # (B,1,N)
    st = mod.stats
    st["n_nodes"] = st.get("n_nodes", 0.0) + nm.sum().item()
    def acc(key, val):
        st[key] = st.get(key, 0) + val.detach().float().cpu()
    acc("k_norm", (k.norm(dim=-1) * nm).sum((0, 2)))
    acc("out_norm", (out.norm(dim=-1) * nm).sum((0, 2)))
    if P_raw is not None:
        pm = pair_mask.expand(-1, k.shape[1], -1, -1).to(k.dtype)
        pn = P_raw.norm(dim=-1).permute(0, 3, 1, 2)              # (B,H,N,N)
        acc("p_norm", (pn * pm).sum((0, 2, 3)))
        acc("p_cnt", pm.sum((0, 2, 3)))
        acc("pv_norm", (path_v.norm(dim=-1) * nm).sum((0, 2)))


# ---------------------------------------------------------------------------
# Hop-masked multi-head attention.
# ---------------------------------------------------------------------------
def _mix_heads(mod, out: torch.Tensor, head_valid_mask=None, hop_tag=None) -> torch.Tensor:
    """out: (B, H, N, Dh) per-head outputs -> (B, N, H*Dh) for out_proj.

    With a head mixer (--dynamic_cross_hop): out + Dropout(mixer(out)), the
    per-node attention across the H head outputs, before out_proj.
    """
    B, H, N, Dh = out.shape
    out = out.transpose(1, 2).reshape(B, N, H * Dh)
    if getattr(mod, "head_mixer", None) is not None:
        out = out + mod.mix_drop(mod.head_mixer(out, head_valid_mask=head_valid_mask,
                                                hop_tag=hop_tag))
    return out


class HopMaskedMHA(nn.Module):
    """Standard multi-head self-attention with per-head hop masking."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0,
                 block_diag_out: bool = False, blend_adj_power: bool = False,
                 use_edge_bias: bool = False, use_path_gate: bool = False):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.block_diag_out = block_diag_out
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        if block_diag_out:
            self.out_proj = BlockDiagLinear(num_heads, self.head_dim, self.head_dim)
        else:
            self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)

        self.blend_adj_power = blend_adj_power
        if blend_adj_power:
            self.adj_blend_gamma = nn.Parameter(torch.zeros(num_heads))

        self.use_edge_bias = use_edge_bias

        # Per-layer gate on P, starts at 0 ("scale" -> excluded from weight decay).
        if use_path_gate:
            self.path_gate_scale = nn.Parameter(torch.zeros(1))
        self.path_channels = "kv"
        self.routing_observer = None
        self.collect_stats = False
        self.stats = {}

    def forward(
        self,
        x: torch.Tensor,
        per_head_mask: torch.Tensor,
        node_mask: torch.Tensor,
        adj_blend_bias: Optional[torch.Tensor] = None,
        edge_bias: Optional[torch.Tensor] = None,
        path_embeddings: Optional[torch.Tensor] = None,
        head_valid_mask: Optional[torch.Tensor] = None,
        hop_tag: Optional[torch.Tensor] = None,
        shell_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, d = x.shape
        H, Dh = self.num_heads, self.head_dim

        q = self.q_proj(x).view(B, N, H, Dh).transpose(1, 2)  # (B, H, N, Dh)
        k = self.k_proj(x).view(B, N, H, Dh).transpose(1, 2)  # (B, H, N, Dh)
        v = self.v_proj(x).view(B, N, H, Dh).transpose(1, 2)  # (B, H, N, Dh)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)

        scores = scores.masked_fill(~per_head_mask, _NEG_INF)

        if self.blend_adj_power and adj_blend_bias is not None:
            gamma = self.adj_blend_gamma.view(1, self.num_heads, 1, 1)
            scores = scores + gamma * adj_blend_bias

        if self.use_edge_bias and edge_bias is not None:
            scores = scores + edge_bias

        if shell_bias is not None:
            scores = scores + shell_bias.to(scores.dtype)

        # A reference to pre-path scores is kept ONLY during diagnostics.
        pre_path = scores if self.routing_observer is not None else None
        P_raw = None
        if path_embeddings is not None:
            P_raw = path_embeddings.view(B, N, N, H, Dh)
            if self.path_channels in ("kv", "k"):
                path_scores = torch.einsum("bhid,bijhd->bhij", q, P_raw) * (
                    self.path_gate_scale / math.sqrt(Dh))
                scores = scores + path_scores

        key_pad = (~node_mask).unsqueeze(1).unsqueeze(2)
        query_pad = (~node_mask).unsqueeze(1).unsqueeze(-1)
        scores = scores.masked_fill(key_pad, _NEG_INF)
        scores = scores.masked_fill(query_pad, _NEG_INF)

        attn = F.softmax(scores, dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)

        if self.routing_observer is not None:
            with torch.no_grad():
                valid = (per_head_mask & node_mask[:, None, :, None]
                         & node_mask[:, None, None, :])
                s0 = pre_path.masked_fill(~valid, _NEG_INF)
                base = torch.nan_to_num(F.softmax(s0, dim=-1), nan=0.0)
                self.routing_observer(attn.detach(), base, valid, node_mask)

        # Optional frozen attention intervention, evaluation only.
        # attn: B,H,N,N after softmax and before either value contraction.
        intervention = getattr(self, "frozen_attn_intervention", None)
        if intervention is not None:
            if self.training:
                raise RuntimeError("Frozen attention intervention is eval-only")
            attn = intervention(attn, per_head_mask, node_mask)

        if self.training and self.attn_drop.p > 0:
            p = self.attn_drop.p
            allowed = (per_head_mask
                       & node_mask[:, None, None, :]
                       & node_mask[:, None, :, None])
            keep = torch.rand_like(attn) >= p
            keep = keep | ~allowed
            attn = attn * keep.to(attn.dtype) / (1 - p)

        out = torch.matmul(attn, v)
        path_v = None
        if P_raw is not None and self.path_channels in ("kv", "v"):
            gv = getattr(self, "path_v_scale", self.path_gate_scale)
            path_v = torch.einsum('bhij,bijhd->bhid', attn, P_raw) * gv
            out = out + path_v
        if self.collect_stats:
            pairs = (per_head_mask & node_mask[:, None, None, :]
                     & node_mask[:, None, :, None])
            _accumulate_attn_stats(self, k, out, node_mask, pairs,
                                   P_raw, (torch.zeros_like(out) if P_raw is not None and path_v is None else path_v))
        return self.out_proj(_mix_heads(self, out, head_valid_mask, hop_tag))


# ---------------------------------------------------------------------------
# Multi-hop masked MHA: every head masked by every hop.
# ---------------------------------------------------------------------------
class MultiHopMaskedMHA(nn.Module):
    """Multi-head self-attention where EVERY head is masked by EVERY hop."""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.0,
                 block_diag_out: bool = False, readout: str = "sum",
                 include_global: bool = True, use_path_gate: bool = False,
                 grouped_softmax: bool = False):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )
        if readout not in ("sum", "mean"):
            raise ValueError(f"readout must be 'sum' or 'mean', got {readout!r}")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.readout = readout
        self.include_global = include_global
        self.block_diag_out = block_diag_out
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        if block_diag_out:
            self.out_proj = BlockDiagLinear(num_heads, self.head_dim, self.head_dim)
        else:
            self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)

        # Per-layer gate on P, starts at 0 ("scale" -> excluded from weight decay).
        if use_path_gate:
            self.path_gate_scale = nn.Parameter(torch.zeros(1))
        # One grouped softmax over (query, hop) groups instead of K masked
        # softmaxes. Exact only for disjoint hop masks (mask_type=shortest_path).
        self.grouped_softmax = grouped_softmax
        self.collect_stats = False
        self.stats = {}

    @staticmethod
    def _grouped_hop_softmax(scores: torch.Tensor, hop_index: torch.Tensor,
                             K: int) -> torch.Tensor:
        """Sum over hops k of softmax_j(scores_ij | d(i,j) = k).

        scores: (B, H, N, N); hop_index: (B, N, N) long, K = no hop view
        (padding, >= K, unreachable). Equals the per-hop masked-softmax sum:
        hop views are disjoint, so each pair is normalised within its own
        (query, hop) group only. Empty groups contribute 0.
        """
        B, H, N, _ = scores.shape
        valid = (hop_index < K).unsqueeze(1)                       # (B,1,N,N)
        g = hop_index.unsqueeze(1).expand(B, H, N, N)              # view, no copy
        s = scores.float().masked_fill(~valid, _NEG_INF)
        # Per-group max (stability); detached: softmax is shift-invariant.
        m = s.new_full((B, H, N, K + 1), _NEG_INF).scatter_reduce(
            -1, g, s, reduce="amax", include_self=True).detach()
        m = m.gather(-1, g).masked_fill(~valid, 0.0)               # invalid: exp(-inf)=0
        e = torch.exp(s - m)
        Z = s.new_zeros(B, H, N, K + 1).scatter_add(-1, g, e)
        # Valid groups have Z >= 1 (their max term is exp(0)); invalid e = 0.
        a = e / Z.gather(-1, g).clamp_min(1e-12)
        return a.to(scores.dtype)

    def forward(
        self,
        x: torch.Tensor,
        dist_masks: torch.Tensor,
        node_mask: torch.Tensor,
        path_embeddings: Optional[torch.Tensor] = None,
        hop_index: Optional[torch.Tensor] = None,
        hop_tag: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, d = x.shape
        H, Dh = self.num_heads, self.head_dim
        K = dist_masks.shape[1]

        q = self.q_proj(x).view(B, N, H, Dh).transpose(1, 2)
        k = self.k_proj(x).view(B, N, H, Dh).transpose(1, 2)
        v = self.v_proj(x).view(B, N, H, Dh).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(Dh)
        Ph = None
        if path_embeddings is not None:
            P_raw = path_embeddings.view(B, N, N, H, Dh)
            Ph = P_raw  # gate applied to einsum results (no (B, N, N, d) copy)
            scores = scores + torch.einsum('bhid,bijhd->bhij', q, Ph) * (
                self.path_gate_scale / math.sqrt(Dh))

        key_pad   = (~node_mask).unsqueeze(1).unsqueeze(2)
        query_pad = (~node_mask).unsqueeze(1).unsqueeze(-1)

        def _attend(hop_mask: Optional[torch.Tensor]) -> torch.Tensor:
            """One masked-attention view."""
            s = scores
            if hop_mask is not None:
                s = s.masked_fill(~hop_mask, _NEG_INF)
            s = s.masked_fill(key_pad, _NEG_INF)
            s = s.masked_fill(query_pad, _NEG_INF)
            a = F.softmax(s, dim=-1)
            a = torch.nan_to_num(a, nan=0.0)
            return self.attn_drop(a)

        # Sum attention weights over views; a@v and a.P are linear in a.
        if self.grouped_softmax:
            if hop_index is None:
                has = dist_masks.bool().any(1)
                hop_index = dist_masks.float().argmax(1)
                hop_index[~has] = K
            # Hop views are disjoint, so one dropout on the grouped weights has
            # the same distribution as independent per-hop dropout.
            a_sum = self.attn_drop(self._grouped_hop_softmax(scores, hop_index, K))
            # Number of non-empty hop groups per query (== per-hop any() count).
            present = scores.new_zeros(B, N, K + 1).scatter_(2, hop_index, 1.0)
            count = present[..., :K].sum(-1)
        else:
            a_sum = scores.new_zeros(B, H, N, N)
            count = scores.new_zeros(B, N)
            for hop in range(K):
                hop_mask = dist_masks[:, hop] > 0
                if not hop_mask.any():
                    continue
                a_sum = a_sum + _attend(hop_mask.unsqueeze(1))
                count = count + hop_mask.any(dim=-1).to(scores.dtype)

        if self.include_global:
            a_sum = a_sum + _attend(None)
            count = count + node_mask.to(scores.dtype)

        out_sum = torch.matmul(a_sum, v)
        path_v = None
        if Ph is not None:
            path_v = torch.einsum('bhij,bijhd->bhid', a_sum, Ph) * self.path_gate_scale
            out_sum = out_sum + path_v

        if self.readout == "mean":
            denom = count.clamp(min=1.0).view(B, 1, N, 1)
            out_sum = out_sum / denom
            if path_v is not None:
                path_v = path_v / denom

        if self.collect_stats:
            pairs = (node_mask[:, None, None, :] & node_mask[:, None, :, None])
            _accumulate_attn_stats(self, k, out_sum, node_mask, pairs,
                                   P_raw if path_v is not None else None, path_v)

        return self.out_proj(_mix_heads(self, out_sum, None, hop_tag))


# ---------------------------------------------------------------------------
# Pre-norm transformer encoder layer.
# ---------------------------------------------------------------------------
class HopMaskedTransformerLayer(nn.Module):
    """Pre-norm encoder layer with hop-masked attention."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
        block_diag_out: bool = False,
        dynamic_cross_hop: bool = False,
        norm_type: str = "layer",
        blend_adj_power: bool = False,
        use_edge_bias: bool = False,
        multihop_attn: bool = False,
        multihop_readout: str = "sum",
        multihop_include_global: bool = True,
        use_path_gate: bool = False,
        multihop_grouped: bool = False,
        one_linear: bool = False,
    ):
        super().__init__()
        self.multihop_attn = multihop_attn
        self.norm1 = build_norm(norm_type, hidden_dim)

        if multihop_attn:
            self.attn = MultiHopMaskedMHA(
                hidden_dim, num_heads, dropout,
                block_diag_out=block_diag_out,
                readout=multihop_readout, include_global=multihop_include_global,
                use_path_gate=use_path_gate, grouped_softmax=multihop_grouped,
            )
        else:
            self.attn = HopMaskedMHA(
                hidden_dim, num_heads, dropout, block_diag_out=block_diag_out,
                blend_adj_power=blend_adj_power, use_edge_bias=use_edge_bias,
                use_path_gate=use_path_gate,
            )
        self.drop1 = nn.Dropout(dropout)

        # Cross-hop mixing runs inside the attention module on the per-head
        # outputs (before out_proj), where each Dh slice is one head / hop set.
        self.use_cross_hop = dynamic_cross_hop
        if dynamic_cross_hop:
            self.attn.head_mixer = DynamicCrossHopMixer(
                num_heads=num_heads, head_dim=hidden_dim // num_heads, dropout=dropout,
                use_hop_embedding=False, one_linear=one_linear,
            )
            self.attn.mix_drop = nn.Dropout(dropout)

        self.norm2 = build_norm(norm_type, hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, per_head_mask_or_dist_masks, node_mask,
                adj_blend_bias: Optional[torch.Tensor] = None,
                edge_bias: Optional[torch.Tensor] = None,
                path_embeddings: Optional[torch.Tensor] = None,
                head_valid_mask: Optional[torch.Tensor] = None,
                hop_tag: Optional[torch.Tensor] = None,
                hop_index: Optional[torch.Tensor] = None,
                shell_bias: Optional[torch.Tensor] = None):
        """Forward pass."""
        normed = self.norm1(x, node_mask)
        if self.multihop_attn:
            attn_out = self.attn(normed, per_head_mask_or_dist_masks, node_mask,
                                 path_embeddings=path_embeddings,
                                 hop_index=hop_index, hop_tag=hop_tag)
            x = x + self.drop1(attn_out)
        else:
            attn_out = self.attn(normed, per_head_mask_or_dist_masks, node_mask,
                                 adj_blend_bias=adj_blend_bias, edge_bias=edge_bias,
                                 path_embeddings=path_embeddings,
                                 head_valid_mask=head_valid_mask, hop_tag=hop_tag, shell_bias=shell_bias)
            x = x + self.drop1(attn_out)
        x = x + self.drop2(self.ffn(self.norm2(x, node_mask)))
        return x


# ---------------------------------------------------------------------------
# Post-transformer GATv2 block.
# ---------------------------------------------------------------------------
class PostGATv2Block(nn.Module):
    """GATv2 layers applied after transformer stack."""

    def __init__(
        self,
        hidden_dim: int,
        num_gat_heads: int = 4,
        num_gat_layers: int = 1,
        dropout: float = 0.1,
        use_edge_features: bool = False,
        dataset_name: str = "Peptides-func",
        edge_feat_dim: Optional[int] = None,
    ):
        super().__init__()
        assert hidden_dim % num_gat_heads == 0, (
            f"hidden_dim={hidden_dim} must be divisible by num_gat_heads={num_gat_heads}"
        )
        self.num_gat_layers = num_gat_layers
        self.use_edge_features = use_edge_features
        if use_edge_features:
            self.bond_encoder = build_bond_encoder(
                hidden_dim, dataset_name=dataset_name, edge_feat_dim=edge_feat_dim,
            )
            edge_dim = hidden_dim
        else:
            edge_dim = None
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_gat_layers):
            self.convs.append(
                GATv2Conv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // num_gat_heads,
                    heads=num_gat_heads,
                    dropout=dropout,
                    edge_dim=edge_dim,
                    concat=True,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        edge_emb = None
        if self.use_edge_features and edge_attr is not None:
            edge_emb = self.bond_encoder(edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            out = conv(x, edge_index, edge_attr=edge_emb)
            out = self.drop(F.elu(out))
            x = norm(x + out)
        return x


# ---------------------------------------------------------------------------
# Top-level model.
# ---------------------------------------------------------------------------
class HopMaskedTransformerModel(nn.Module):
    """Encoder -> hop-masked transformer layers -> task head."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_heads: int = 8,
        ffn_ratio: float = 4.0,
        num_layers: int = 4,
        dropout: float = 0.2,
        max_hops: int = 40,
        hop_mode: str = "contiguous",
        hop_window: int = 1,
        hop_file: Optional[str] = None,
        num_global_heads: int = 0,
        output_dim: int = 10,
        graph_pool: str = "sum",
        task_level: str = "graph",
        dataset_name: str = "Peptides-func",
        node_feat_dim: Optional[int] = None,
        block_diag_out: bool = False,
        dynamic_cross_hop: bool = False,
        norm_type: str = "layer",
        mask_type: str = "shortest_path",
        adj_self_loops: bool = False,
        num_post_gat_layers: int = 0,
        num_gat_heads: int = 4,
        use_edge_features: bool = False,
        edge_feat_dim: Optional[int] = None,
        blend_adj_power: bool = False,
        use_edge_bias: bool = False,
        multihop_attn: bool = False,
        multihop_readout: str = "sum",
        multihop_include_global: bool = True,
        embed_dropout: float = 0.0,
        use_path_embeddings: bool = False,
        random_global_prob: Optional[float] = None,
        path_node_terms: str = "all",
        linear_head: bool = False,
        one_linear: bool = False,
        random_mask: str = "off",
        one_linear_path: bool = False,
        one_linear_crosshop: bool = False,
        head_dropout: Optional[float] = None,
        head_norm: str = "layer",
        final_norm: bool = False,
        path_norm: str = "sum",
        path_ties: str = "single",
        path_pool: str = "sum",
        path_attn_heads: int = 4,
        path_rebuild: str = "none",
        missing_shell: str = "self",
        shell_beta: float = 0.0,
        path_gates: str = "tied",
        path_channels: str = "kv",
        link_decoder: str = "dot",
    ):
        super().__init__()
        if path_rebuild not in ("none", "shared", "per_layer"):
            raise ValueError(f"path_rebuild must be none|shared|per_layer, got {path_rebuild!r}")
        # --one_linear sets both; the two specific flags set one each.
        one_linear_path = one_linear or one_linear_path
        one_linear_crosshop = one_linear or one_linear_crosshop
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}"
            )
        if multihop_attn and blend_adj_power:
            raise ValueError(
                "multihop_attn and blend_adj_power are mutually exclusive"
            )
        if random_mask not in ("off", "fixed", "resample"):
            raise ValueError(f"random_mask must be off|fixed|resample, got {random_mask!r}")
        if random_mask != "off" and (mask_type != "shortest_path" or blend_adj_power):
            raise ValueError("random_mask needs mask_type=shortest_path and no "
                             "blend_adj_power (both read the true adjacency)")
        # Ablation: build attention masks from key-shuffled hop masks (same number
        # of keys per head and query, keys drawn from any hop). Path embeddings,
        # hop tags and edge maps keep the true distances.
        self.random_mask = random_mask
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.max_hops = max_hops
        self.task_level = task_level
        self.graph_pool = graph_pool
        self.mask_type = mask_type
        self.adj_self_loops = adj_self_loops
        self.multihop_attn = multihop_attn
        self.use_alternating = (hop_mode == "alternating")
        self.blend_adj_power = blend_adj_power
        self.use_edge_bias = use_edge_bias
        self.embed_drop = nn.Dropout(embed_dropout)
        self.dropout = dropout
        self.random_global_prob = (0.0 if random_global_prob is None
                                   else float(random_global_prob))
        if not 0.0 <= self.random_global_prob <= 1.0:
            raise ValueError("random_global_prob must lie in [0,1]")
        if missing_shell not in ("self", "legacy_global"):
            raise ValueError("Unknown missing-shell policy")
        self.missing_shell = missing_shell
        self.shell_beta = float(shell_beta)

        if self.shell_beta and (multihop_attn or mask_type != "shortest_path"
                                or random_mask != "off" or missing_shell != "self"):
            raise ValueError("shell_beta needs unshuffled shortest-path union "
                             "heads with --missing_shell self")
        if multihop_attn and (path_gates != "tied" or path_channels != "kv"):
            raise ValueError("New K/V options are for ordinary hop attention")
        if link_decoder == "dot_path" and (
                task_level != "link" or not use_path_embeddings):
            raise ValueError("dot_path needs a link task with path embeddings")

        # Hop-to-head assignment
        if self.use_alternating:
            even_sets, odd_sets = _build_alternating_hop_sets(
                max_hops=max_hops,
                num_heads=num_heads,
                include_self=True,
                num_global_heads=num_global_heads,
            )
            self.per_layer_hop_sets = [
                even_sets if (i % 2 == 0) else odd_sets
                for i in range(num_layers)
            ]
            self.head_hop_sets = even_sets
        else:
            self.head_hop_sets = build_head_hop_sets(
                max_hops=max_hops,
                num_heads=num_heads,
                mode=hop_mode,
                window=hop_window,
                include_self=True,
                num_global_heads=num_global_heads,
                hop_file=hop_file,
            )
            self.per_layer_hop_sets = [self.head_hop_sets] * num_layers

        for hs in self.per_layer_hop_sets:
            if len(hs) != self.num_heads:
                raise ValueError(f"Got {len(hs)} hop sets for {self.num_heads} "
                                 "heads; check the assignment and max_hops")

        used = [
            k
            for hop_sets in self.per_layer_hop_sets
            for s in hop_sets if s is not None
            for k in s
        ]
        self._max_hop_index = max(used) if used else 0

        self.use_edge_features = use_edge_features
        self.encoder = build_node_encoder(
            hidden_dim=hidden_dim,
            lap_pe_dim=0,
            dataset_name=dataset_name,
            node_feat_dim=node_feat_dim,
            use_edge_features=use_edge_features,
            edge_feat_dim=edge_feat_dim,
        )

        # Edge bias
        if use_edge_bias:
            self.bond_encoder_attn = build_bond_encoder(
                hidden_dim, dataset_name=dataset_name, edge_feat_dim=edge_feat_dim
            )
            self.edge_bias_proj = nn.Linear(hidden_dim, num_heads, bias=False)
            if self.use_alternating:
                hop1_masks_per_layer = [
                    torch.tensor(
                        [1 in (hop_set or []) for hop_set in layer_sets],
                        dtype=torch.bool,
                    )
                    for layer_sets in self.per_layer_hop_sets
                ]
                self.register_buffer('_hop1_head_masks_per_layer',
                                    torch.stack(hop1_masks_per_layer))
            else:
                hop1_mask = torch.tensor(
                    [1 in (hop_set or []) for hop_set in self.head_hop_sets],
                    dtype=torch.bool,
                )
                self.register_buffer('_hop1_head_mask', hop1_mask)

        # Path-aware embeddings
        self.use_path_embeddings = use_path_embeddings
        self.path_embedder = None
        # path_rebuild: 'none' = P built once from the encoder output and shared
        # by all layers; 'shared' = P rebuilt before every layer from that
        # layer's input node states, same PathEmbedder weights; 'per_layer' =
        # rebuilt every layer, own PathEmbedder per layer (layer 0 uses
        # self.path_embedder, layers 1.. use self.path_embedders_extra).
        self.path_rebuild = path_rebuild if use_path_embeddings else "none"
        self.path_embedders_extra = None
        if use_path_embeddings:
            pe_kwargs = dict(
                hidden_dim=hidden_dim,
                max_hops=max_hops,
                dataset_name=dataset_name,
                edge_feat_dim=edge_feat_dim,
                path_node_terms=path_node_terms,
                one_linear=one_linear_path,
                path_norm=path_norm,
                path_ties=path_ties,
                path_pool=path_pool,
                path_attn_heads=path_attn_heads,
            )
            self.path_embedder = PathEmbedder(**pe_kwargs)
            if self.path_rebuild == "per_layer":
                self.path_embedders_extra = nn.ModuleList(
                    [PathEmbedder(**pe_kwargs) for _ in range(num_layers - 1)])

        self._use_cross_hop = dynamic_cross_hop
        self._member_cache = {}  # (hop-set content, K, device, excl) -> (M, glob)

        ffn_dim = int(hidden_dim * ffn_ratio)
        layers = []
        for layer_idx in range(num_layers):
            layers.append(
                HopMaskedTransformerLayer(
                    hidden_dim, num_heads, ffn_dim, dropout,
                    block_diag_out=block_diag_out,
                    dynamic_cross_hop=dynamic_cross_hop,
                    norm_type=norm_type,
                    blend_adj_power=blend_adj_power,
                    use_edge_bias=use_edge_bias,
                    multihop_attn=multihop_attn,
                    multihop_readout=multihop_readout,
                    multihop_include_global=multihop_include_global,
                    use_path_gate=use_path_embeddings,
                    multihop_grouped=(multihop_attn and mask_type == "shortest_path"),
                    one_linear=one_linear_crosshop,
                )
            )
        self.layers = nn.ModuleList(layers)
        if not multihop_attn:
            for layer in self.layers:
                layer.attn.path_channels = path_channels
                if use_path_embeddings and path_gates == "split":
                    layer.attn.path_v_scale = nn.Parameter(torch.zeros(1))

        self.readout = None
        if graph_pool == "attention":
            self.readout = AttentionReadout(hidden_dim, num_heads, dropout=dropout)

        # Link tasks (PCQM-Contact): the head decodes per-node embeddings
        # (hidden_dim) that the link epoch scores by dot product.
        head_out = hidden_dim if task_level == "link" else output_dim
        if head_norm not in ("layer", "none"):
            raise ValueError(f"head_norm must be layer|none, got {head_norm!r}")
        h_drop = dropout if head_dropout is None else head_dropout
        h_norm = nn.LayerNorm(hidden_dim) if head_norm == "layer" else nn.Identity()
        if linear_head:          # single linear layer (after norm + dropout)
            self.head = nn.Sequential(
                h_norm,
                nn.Dropout(h_drop),
                nn.Linear(hidden_dim, head_out),
            )
        else:
            self.head = nn.Sequential(
                h_norm,
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(h_drop),
                nn.Linear(hidden_dim, head_out),
            )
        # Optional LayerNorm on node embeddings after the (pre-norm) stack,
        # i.e. before pooling, so graph size stays in the pooled magnitude.
        self.final_norm = nn.LayerNorm(hidden_dim) if final_norm else None

        if num_post_gat_layers > 0:
            self.post_gat = PostGATv2Block(
                hidden_dim=hidden_dim,
                num_gat_heads=num_gat_heads,
                num_gat_layers=num_post_gat_layers,
                dropout=dropout,
                use_edge_features=use_edge_features,
                dataset_name=dataset_name,
                edge_feat_dim=edge_feat_dim,
            )
        else:
            self.post_gat = None

        self.path_pair_readout = None
        if link_decoder == "dot_path":
            self.path_pair_readout = nn.Linear(hidden_dim, 1, bias=False)
            nn.init.zeros_(self.path_pair_readout.weight)

    def _hop_membership(self, hop_sets, K: int, device, exclude_self: bool):
        """Cached (H, K) hop-count matrix and (H,) "attend everywhere" flags.

        M[h, k] = number of times hop k appears in head h's set (k < K, and
        k > 0 if exclude_self). glob[h] = set is None or has no hop < K.
        """
        # Keyed by content: an id() key can be reused by a new list after GC.
        key = (tuple(None if hs is None else tuple(hs) for hs in hop_sets),
               K, str(device), exclude_self)
        hit = self._member_cache.get(key)
        if hit is None:
            H = self.num_heads
            M = torch.zeros(H, K)
            glob = torch.zeros(H, dtype=torch.bool)
            lo = 1 if exclude_self else 0
            for h, hop_set in enumerate(hop_sets):
                idx = [] if hop_set is None else [k for k in hop_set if lo <= k < K]
                if not idx:
                    glob[h] = True
                for k in idx:
                    M[h, k] += 1.0
            hit = (M.to(device), glob.to(device))
            self._member_cache[key] = hit
        return hit

    def _build_adj_blend_bias(
        self,
        dist_masks: torch.Tensor,
        hop_sets: List[Optional[List[int]]],
    ) -> torch.Tensor:
        """Build (B, H, N, N) adj_power blend bias."""
        return self._build_adj_blend_bias_from_power(
            self._build_adj_power_masks(dist_masks), hop_sets)

    def _build_adj_blend_bias_from_power(
        self,
        adj_power: torch.Tensor,
        hop_sets: List[Optional[List[int]]],
    ) -> torch.Tensor:
        """blend_bias[:, h] = sum_{k in hop_set, 0 < k < K} adj_power[:, k]."""
        B, K, N, _ = adj_power.shape
        M, _ = self._hop_membership(hop_sets, K, adj_power.device, exclude_self=True)
        with torch.autocast(adj_power.device.type, enabled=False):
            out = torch.matmul(M, adj_power.float().reshape(B, K, N * N))
        return out.view(B, self.num_heads, N, N)

    def _build_edge_bias(
        self,
        batch,
        B: int,
        N_max: int,
        device: torch.device,
        layer_idx: Optional[int] = None,
    ) -> Optional[torch.Tensor]:
        """Build (B, H, N_max, N_max) edge attention bias."""
        edge_attr = getattr(batch, 'edge_attr', None)
        if edge_attr is None:
            return None

        edge_index = batch.edge_index
        batch_vec  = batch.batch

        bond_emb    = self.bond_encoder_attn(edge_attr)
        edge_scalars = self.edge_bias_proj(bond_emb)

        src_global = edge_index[0]
        dst_global = edge_index[1]
        edge_graph = batch_vec[src_global]

        counts  = torch.bincount(batch_vec, minlength=B)
        offsets = torch.zeros(B, dtype=torch.long, device=device)
        if B > 1:
            offsets[1:] = counts[:-1].cumsum(0)

        src_local = src_global - offsets[edge_graph]
        dst_local = dst_global - offsets[edge_graph]

        flat_idx = (
            edge_graph.long() * (N_max * N_max)
            + src_local.long() * N_max
            + dst_local.long()
        )

        H = self.num_heads
        edge_bias_flat = torch.zeros(B * N_max * N_max, H, device=device, dtype=bond_emb.dtype)
        edge_bias_flat.scatter_add_(
            0,
            flat_idx.unsqueeze(1).expand(-1, H),
            edge_scalars,
        )

        edge_bias = (
            edge_bias_flat
            .view(B, N_max, N_max, H)
            .permute(0, 3, 1, 2)
            .contiguous()
        )

        if self.use_alternating and layer_idx is not None:
            hop1_mask = self._hop1_head_masks_per_layer[layer_idx].to(device)
        else:
            hop1_mask = self._hop1_head_mask.to(device)
        edge_bias = edge_bias * hop1_mask.view(1, H, 1, 1).to(edge_bias.dtype)

        return edge_bias

    def _build_adj_power_masks(self, dist_masks: torch.Tensor) -> torch.Tensor:
        """Build hop masks from powers of the adjacency matrix."""
        B, K, N, _ = dist_masks.shape
        eye = torch.eye(N, device=dist_masks.device, dtype=torch.bool)

        out = dist_masks.new_zeros(B, K, N, N, dtype=torch.float32)
        out[:, 0] = eye.float().unsqueeze(0)
        if K <= 1:
            return out

        A = dist_masks[:, 1] > 0
        base = (A | eye.unsqueeze(0)) if self.adj_self_loops else A
        base_f = base.float()
        k_max = min(K - 1, self._max_hop_index)

        cur_f = base_f.clone()
        seen = eye.unsqueeze(0).expand(B, -1, -1).clone()
        reach_count = eye.unsqueeze(0).expand(B, -1, -1).float()
        for k in range(1, k_max + 1):
            cur_bool = cur_f > 0
            reach_count = reach_count + cur_bool.float()          # >= 1 everywhere
            new_mask = cur_bool & ~seen
            # new pairs -> 1, revisited pairs -> 1/reach_count, unreached -> 0
            out[:, k] = torch.where(
                new_mask, 1.0,
                torch.where(cur_bool, reach_count.reciprocal(), 0.0))
            seen = seen | cur_bool
            if k < k_max:
                with torch.autocast(dist_masks.device.type, enabled=False):
                    cur_f = torch.bmm(cur_f, base_f)
        return out

    def _build_hop_membership(
        self,
        hop_sets: List[Optional[List[int]]],
        max_hops: int,
    ) -> torch.Tensor:
        """Return a (H, max_hops) {0,1} matrix."""
        H = self.num_heads
        membership = torch.zeros(H, max_hops)
        for h, hop_set in enumerate(hop_sets):
            if hop_set is None:
                continue
            for k in hop_set:
                if 0 <= k < max_hops:
                    membership[h, k] = 1.0
        return membership

    def _build_per_head_mask(
        self,
        dist_masks: torch.Tensor,
        hop_sets: Optional[List[Optional[List[int]]]] = None,
    ) -> torch.Tensor:
        """Return (B, H, N, N) bool per-head mask.

        shortest_path: masks are one-hot over hops, so the mask is a lookup
        member[h, hop(i, j)] (no (B, H, N, N) float temporary).
        adj_power: masks are non-negative scores, so a pair is in head h's
        mask iff sum_k M[h, k] * dist_masks[:, k] > 0.
        """
        B, K_runtime, N, _ = dist_masks.shape
        if hop_sets is None:
            hop_sets = self.head_hop_sets
        M, glob = self._hop_membership(hop_sets, K_runtime, dist_masks.device,
                                       exclude_self=False)
        if self.mask_type == "shortest_path":
            has = dist_masks.bool().any(1)
            hop_index = dist_masks.argmax(1)
            hop_index[~has] = K_runtime                       # no hop -> False
            member = torch.cat([M > 0, M.new_zeros(M.shape[0], 1, dtype=torch.bool)], 1)
            out = member[:, hop_index].permute(1, 0, 2, 3).contiguous()
        else:
            with torch.autocast(dist_masks.device.type, enabled=False):
                hit = torch.matmul(M, dist_masks.float().reshape(B, K_runtime, N * N))
            out = (hit > 0).view(B, self.num_heads, N, N)
        out[:, glob] = True

        if self.missing_shell == "legacy_global":
            eye = torch.eye(N, device=out.device, dtype=torch.bool)
            has_nonself = (out & ~eye[None, None]).any(-1).any(-1)
            out[~has_nonself] = True

        return out

    @staticmethod
    def _dense_edge_coords(batch, B: int):
        """(graph, src_local, dst_local) of each edge in batch.edge_index."""
        bv, ei = batch.batch, batch.edge_index
        offsets = torch.zeros(B, dtype=torch.long, device=bv.device)
        if B > 1:
            offsets[1:] = torch.bincount(bv, minlength=B)[:-1].cumsum(0)
        g = bv[ei[0]]
        return g, ei[0] - offsets[g], ei[1] - offsets[g]

    def _shuffle_mask_keys(self, dist_masks, nm, batch):
        """Permute each query's keys (real, non-self nodes only) at random.

        Returns dist_masks[b, :, i, perm[b, i, j]]: every head keeps exactly its
        number of keys per query, but they are drawn from any hop; self and
        padding stay fixed. 'fixed': the permutation is a deterministic hash of
        the graph's structure (same masks every epoch and in eval);
        'resample': redrawn every forward pass.
        """
        B, K, N, _ = dist_masks.shape
        dev = dist_masks.device
        i = torch.arange(N, device=dev)
        if self.random_mask == "resample":
            r = torch.rand(B, N, N, device=dev, dtype=torch.float64)
        else:
            # Per-graph seed from node/edge counts and an order-free edge checksum.
            bv, ei = batch.batch, batch.edge_index
            n_b = torch.bincount(bv, minlength=B)
            off = torch.zeros(B, dtype=torch.long, device=dev)
            if B > 1:
                off[1:] = n_b[:-1].cumsum(0)
            g = bv[ei[0]]
            s, t = ei[0] - off[g], ei[1] - off[g]
            chk = torch.zeros(B, dtype=torch.long, device=dev).scatter_add_(
                0, g, (s * 7919 + t * 104729) % 1000003)
            e_b = torch.bincount(g, minlength=B)
            seed = ((n_b * 31 + e_b * 131 + chk) % 1048573).double()
            x = (seed.view(B, 1, 1) * 12.9898 + i.view(1, N, 1) * 78.233
                 + i.view(1, 1, N) * 37.719)
            r = torch.frac(torch.sin(x) * 43758.5453).abs()
        free = nm[:, None, :] & nm[:, :, None] & ~torch.eye(N, dtype=torch.bool, device=dev)
        rank = i.double().view(1, 1, N) / N
        nat = torch.where(free, rank, 2.0 + rank).argsort(-1)       # free keys first, in order
        rnd = torch.where(free, r, 2.0 + rank).argsort(-1)          # free keys first, shuffled
        perm = i.view(1, 1, N).expand(B, N, N).clone().scatter_(-1, nat, rnd)
        return dist_masks.gather(-1, perm.unsqueeze(1).expand(B, K, N, N))

    def _build_edge_map(self, batch, B: int, N: int) -> torch.Tensor:
        """(B, N, N) long: index of edge (u->v) in batch.edge_index, -1 if none."""
        g, u, v = self._dense_edge_coords(batch, B)
        m = torch.full((B, N, N), -1, dtype=torch.long, device=g.device)
        m[g, u, v] = torch.arange(g.numel(), device=g.device)
        return m

    def encode_dense(self, batch):
        h = self.encoder(batch.x, batch.edge_index, batch.edge_attr, lap_pe=None)
        return to_dense_batch(h, batch.batch)

    def _layer_path_embedder(self, layer_idx: int) -> "PathEmbedder":
        if self.path_embedders_extra is not None and layer_idx > 0:
            return self.path_embedders_extra[layer_idx - 1]
        return self.path_embedder

    def forward(self, batch, dist_masks, node_masks):
        """Forward pass. Returns (logits, node_emb, aux_loss, None)."""
        dense_x, dense_mask = self.encode_dense(batch)
        dense_x = self.embed_drop(dense_x)
        nm = node_masks if node_masks is not None else dense_mask

        mask_source = (
            self._build_adj_power_masks(dist_masks)
            if self.mask_type == "adj_power"
            else dist_masks
        )
        if self.random_mask != "off":
            mask_source = self._shuffle_mask_keys(dist_masks, nm, batch)

        B_orig, N_orig = dense_x.shape[:2]

        # adj_power matrices, built at most once. When mask_type == "adj_power"
        # mask_source already is them (rebuilding from mask_source[:, 1] gives
        # the same result, so reusing it is exact).
        adj_power_mats = None
        if self.blend_adj_power:
            adj_power_mats = (mask_source if self.mask_type == "adj_power"
                              else self._build_adj_power_masks(mask_source))

        adj_blend_bias = None
        if self.blend_adj_power and not self.use_alternating:
            adj_blend_bias = self._build_adj_blend_bias_from_power(
                adj_power_mats, self.head_hop_sets
            )

        edge_bias = None
        if self.use_edge_bias and not self.use_alternating:
            edge_bias = self._build_edge_bias(batch, B_orig, N_orig, dense_x.device)

        x = dense_x

        # Path embeddings: built from the encoder output before layer 0; with
        # path_rebuild != 'none', rebuilt before every later layer from that
        # layer's input node states (both attention modes).
        path_embeddings = None
        build_path = None
        hop_tags = [None] * len(self.layers)
        if self.use_path_embeddings:
            edge_attr = getattr(batch, "edge_attr", None)
            edge_map = self._build_edge_map(batch, B_orig, N_orig)
            pred = batch.path_data["pred"]
            levels = batch.path_data.get("levels")
            edge_coords = self._dense_edge_coords(batch, B_orig)
            amp_dtype = None
            if torch.is_autocast_enabled():
                # Cast once; otherwise every einsum would make its own bf16 copy.
                amp_dtype = (torch.get_autocast_dtype("cuda")
                             if hasattr(torch, "get_autocast_dtype")
                             else torch.get_autocast_gpu_dtype())

            def build_path(layer_idx, x_in):
                P = self._layer_path_embedder(layer_idx)(
                    x_in, edge_attr, edge_map, dist_masks, pred, nm,
                    levels=levels, edge_coords=edge_coords)
                return P if amp_dtype is None else P.to(amp_dtype)

            path_embeddings = build_path(0, dense_x)
            if self._use_cross_hop:
                if self.multihop_attn:
                    all_hops = [list(range(dist_masks.shape[1]))] * self.num_heads
                    hop_tags = [self._layer_path_embedder(i).hop_tags(all_hops, self.num_heads)
                                for i in range(len(self.layers))]
                else:
                    hop_tags = [self._layer_path_embedder(i).hop_tags(hs, self.num_heads)
                                for i, hs in enumerate(self.per_layer_hop_sets)]
        rebuild = self.path_rebuild != "none"

        if self.multihop_attn:
            hop_index = None
            if self.mask_type == "shortest_path":
                K_rt = mask_source.shape[1]          # mask_source (shuffled if random_mask)
                has = mask_source.bool().any(1)
                hop_index = mask_source.float().argmax(1)
                hop_index[~has] = K_rt
            for layer_idx, layer in enumerate(self.layers):
                if rebuild and layer_idx > 0:
                    path_embeddings = build_path(layer_idx, x)
                x = layer(x, mask_source, nm, path_embeddings=path_embeddings,
                          hop_tag=hop_tags[layer_idx], hop_index=hop_index)
            aux_loss = x.new_tensor(0.0)
        else:
            shell_cost = None
            if self.shell_beta:
                # For a restricted union head, each included shell is complete.
                # Therefore its log-count is shared across all restricted heads.
                log_counts = mask_source.sum(-1).clamp_min_(1).log_()  # B,K,N
                shell_index = mask_source.argmax(1)                   # B,N,N
                shell_cost = log_counts.transpose(1, 2).gather(2, shell_index)
                # All-zero pairs map to shell 0, but are never attended by a
                # restricted head. Global/promoted heads get zero correction.

            base_masks = {}
            for layer_idx, layer in enumerate(self.layers):
                # Build once per distinct hop-set list; layers share it.
                hs = self.per_layer_hop_sets[layer_idx]
                if id(hs) not in base_masks:
                    base_masks[id(hs)] = self._build_per_head_mask(mask_source, hs)
                per_head_mask = base_masks[id(hs)]

                random_global = None
                if self.training and self.random_global_prob > 0:
                    per_head_mask = per_head_mask.clone()  # modified in place below
                    B_cur = per_head_mask.shape[0]
                    random_global = torch.rand(
                        B_cur, self.num_heads, device=x.device,
                    ) < self.random_global_prob
                    per_head_mask[random_global] = True

                head_valid_mask = None
                if self._use_cross_hop:
                    eye = torch.eye(x.size(1), device=x.device, dtype=torch.bool)
                    nonself = per_head_mask & ~eye[None, None]
                    if self.missing_shell == "legacy_global":
                        # Preserve the original B,H mask exactly for old ckpts.
                        head_valid_mask = nonself.any(-1).any(-1)
                    else:
                        pair = nm[:, None, :, None] & nm[:, None, None, :]
                        has_other = (nonself & pair).any(-1).transpose(1, 2)
                        intentional = torch.tensor(
                            [s is None or set(s) == {0} for s in hs],
                            dtype=torch.bool, device=x.device,
                        )[None, None, :]
                        if random_global is not None:
                            intentional = intentional | random_global[:, None, :]
                        head_valid_mask = nm[:, :, None] & (has_other | intentional)

                shell_bias = None
                if shell_cost is not None:
                    restricted = torch.tensor([s is not None for s in hs],
                                              device=x.device, dtype=torch.bool)[None, :]
                    if random_global is not None:
                        restricted = restricted & ~random_global
                    shell_bias = (-self.shell_beta * shell_cost[:, None]
                                  * restricted[:, :, None, None])

                adj_blend_bias_layer = adj_blend_bias
                if self.use_alternating and self.blend_adj_power and adj_power_mats is not None:
                    adj_blend_bias_layer = self._build_adj_blend_bias_from_power(
                        adj_power_mats, self.per_layer_hop_sets[layer_idx]
                    )

                edge_bias_layer = edge_bias
                if self.use_alternating and self.use_edge_bias:
                    edge_bias_layer = self._build_edge_bias(
                        batch, B_orig, N_orig, dense_x.device, layer_idx=layer_idx
                    )

                if rebuild and layer_idx > 0:
                    path_embeddings = build_path(layer_idx, x)
                x = layer(x, per_head_mask, nm, adj_blend_bias=adj_blend_bias_layer,
                         edge_bias=edge_bias_layer, path_embeddings=path_embeddings,
                         head_valid_mask=head_valid_mask,
                         hop_tag=hop_tags[layer_idx], shell_bias=shell_bias)
            aux_loss = x.new_tensor(0.0)

        if self.final_norm is not None:
            x = self.final_norm(x)
        node_emb = x[nm]

        if self.post_gat is not None:
            edge_attr = getattr(batch, "edge_attr", None) if self.use_edge_features else None
            node_emb = self.post_gat(node_emb, batch.edge_index, edge_attr=edge_attr)

        if self.task_level in ("node", "link"):
            pair_bias = None
            if self.path_pair_readout is not None:
                b = self.path_pair_readout(path_embeddings).squeeze(-1).float()
                pair_bias = 0.5 * (b + b.transpose(1, 2))
            return self.head(node_emb), node_emb, aux_loss, pair_bias

        B = dense_x.shape[0]
        batch_vec_dense = (
            torch.arange(B, device=dense_x.device)
            .unsqueeze(1)
            .expand_as(nm)[nm]
        )
        if self.graph_pool == "attention":
            pooled = self.readout(x, nm)
        elif self.graph_pool == "mean":
            pooled = global_mean_pool(node_emb, batch_vec_dense)
        else:
            pooled = global_add_pool(node_emb, batch_vec_dense)
        return self.head(pooled), node_emb, aux_loss, None

