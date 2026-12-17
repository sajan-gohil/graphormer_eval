# train_hop_v2.py
"""
Training script for the lightweight hop-masked transformer model.

Features:
- Hop-masked attention with configurable modes
- Multi-hop attention (H × K views)
- Adjacency-power walk-count blending
- Dynamic cross-hop mixer
- Edge features and attention bias
- Post-transformer GATv2 layers
- Grouped optimizer + cosine warmup scheduler
- ReduceLROnPlateau for adaptive learning
- Checkpoint save/resume and early stopping
"""

from __future__ import annotations

import argparse
import os
import time
import numpy as np
import torch

from data import DATASET_CHOICES, get_loaders
from metrics_hop_v2 import build_task, compute_pos_weight, compute_class_weights
from model_hop_masked_light_v2 import HopMaskedTransformerModel
from optim_utils import build_grouped_optimizer_and_scheduler, WarmupOnlyScheduler

os.environ["PYTHON_HASH_SEED"] = "42"
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def _gather_train_labels(loader, num_classes):
    """Collect the (N, C) multi-label target matrix from a training loader."""
    ds = loader.dataset
    base = getattr(ds, "pyg_dataset", ds)
    rows = []
    for i in range(len(base)):
        g = base[i]
        y = g.y
        y = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
        rows.append(y.reshape(-1)[:num_classes])
    return np.stack(rows, axis=0)


def _gather_node_labels(loader, num_classes):
    """Collect all per-node class indices from a training loader."""
    ds = loader.dataset
    base = getattr(ds, "pyg_dataset", ds)
    rows = []
    for i in range(len(base)):
        g = base[i]
        y = g.y
        y = y.numpy() if hasattr(y, "numpy") else np.asarray(y)
        rows.append(y.reshape(-1))
    labels = np.concatenate(rows, axis=0)
    return labels[labels >= 0]


def build_pos_or_class_weight(args, dataset_info, train_loader, device):
    """Compute loss weights when --use_pos_weight is set."""
    if not args.use_pos_weight:
        return None
    if dataset_info.get("level") == "link":
        print("--use_pos_weight ignored: link tasks use BCE over sampled pairs.",
              flush=True)
        return None
    ttype = dataset_info["task_type"]
    C = dataset_info["output_dim"]
    if ttype == "multi_label":
        w = compute_pos_weight(_gather_train_labels(train_loader, C), C)
        print(f"pos_weight: {np.round(w, 3)}", flush=True)
    elif ttype == "multiclass":
        w = compute_class_weights(_gather_node_labels(train_loader, C), C)
        print(f"class_weight: {np.round(w, 3)}", flush=True)
    else:
        return None
    return torch.as_tensor(w, dtype=torch.float32, device=device)


def build_parser():
    p = argparse.ArgumentParser(description="Train lightweight hop-masked transformer")

    # Dataset
    p.add_argument("--dataset", type=str, default="Peptides-func",
                   choices=DATASET_CHOICES)
    p.add_argument("--max_hops", type=int, default=40,
                   help="K — total hop levels in the precomputed dist_masks.")

    # Model
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--num_heads", type=int, default=8)
    p.add_argument("--ffn_ratio", type=float, default=4.0)
    p.add_argument("--num_layers", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--graph_pool", type=str, default="sum",
                   choices=["sum", "mean", "attention"])
    p.add_argument("--norm_type", type=str, default="layer",
                   choices=["layer", "rms", "graph"])
    p.add_argument("--block_diag_out", action="store_true", default=False)
    p.add_argument("--dynamic_cross_hop", action="store_true", default=False)

    # Attention features
    p.add_argument("--blend_adj_power", action="store_true", default=False)
    p.add_argument("--use_edge_bias", action="store_true", default=False)
    p.add_argument("--use_edge_features", action="store_true", default=False)

    # Hop-to-head assignment
    p.add_argument("--hop_mode", type=str, default="contiguous",
                   choices=["contiguous", "window", "single", "interleaved",
                            "alternating", "file"])
    p.add_argument("--hop_window", type=int, default=1)
    p.add_argument("--num_global_heads", type=int, default=0)
    p.add_argument("--hop_file", type=str, default=None)

    # Multi-hop attention
    p.add_argument("--multihop_attn", action="store_true", default=False)
    p.add_argument("--multihop_readout", type=str, default="sum",
                   choices=["sum", "mean"])
    p.add_argument("--multihop_no_global", action="store_true", default=False)

    # Mask type
    p.add_argument("--mask_type", type=str, default="shortest_path",
                   choices=["shortest_path", "adj_power"])
    p.add_argument("--adj_self_loops", action="store_true", default=False)

    # Post-transformer GATv2
    p.add_argument("--num_post_gat_layers", type=int, default=0)
    p.add_argument("--num_gat_heads", type=int, default=4)

    # Loss
    p.add_argument("--use_pos_weight", action="store_true", default=False)

    # Path-aware embeddings
    p.add_argument("--use_path_embeddings", action="store_true", default=False,
                   help="Enable path-aware embeddings for K/V conditioning in attention.")
    p.add_argument("--path_node_terms", type=str, default="all",
                   help="Inputs of the per-edge path MLP besides position: 'all' "
                        "or a comma list of edge,src,dst (e.g. 'edge' or 'edge,dst').")
    p.add_argument("--path_ties", type=str, default="single",
                   choices=["single", "uniform"],
                   help="Path embedding over tied shortest paths: 'single' = one "
                        "Floyd-Warshall path; 'uniform' = average over all shortest paths.")
    p.add_argument("--path_pool", choices=["sum", "attn"], default="sum",
                   help="How edges along a path are weighted: 'sum' = equally; 'attn' "
                        "= also a query-weighted summary (softmax over the path's edges, "
                        "query from the start node), added to P.")
    p.add_argument("--path_attn_heads", type=int, default=4,
                   help="Query heads for --path_pool attn (must divide hidden_dim).")
    p.add_argument("--path_rebuild", choices=["none", "shared", "per_layer"], default="none",
                   help="'none' = P built once from encoder output; 'shared' = rebuilt "
                        "before every layer from that layer's input node states (same "
                        "weights); 'per_layer' = rebuilt every layer, own weights per layer.")
    p.add_argument("--linear_head", action="store_true", default=False,
                   help="Output head = LayerNorm -> Dropout -> one Linear "
                        "(default: 2-layer MLP head).")
    p.add_argument("--one_linear", action="store_true", default=False,
                   help="Single-layer intermediate MLPs: path term GELU(W[x_u;e;x_v;pos]) "
                        "and one Linear as the cross-hop mixer output "
                        "(default: 2 layers with GELU).")
    p.add_argument("--one_linear_path", action="store_true", default=False,
                   help="Single-layer path term only: GELU(W[x_u;e;x_v;pos]).")
    p.add_argument("--one_linear_crosshop", action="store_true", default=False,
                   help="Single Linear as the cross-hop mixer output only.")
    p.add_argument("--head_dropout", type=float, default=None,
                   help="Dropout inside the output head (default: --dropout).")
    p.add_argument("--head_norm", choices=["layer", "none"], default="layer",
                   help="Norm at the start of the output head (after pooling).")
    p.add_argument("--final_norm", action="store_true", default=False,
                   help="LayerNorm on node embeddings after the last layer "
                        "(before pooling).")
    p.add_argument("--path_norm", choices=["sum", "term", "none"], default="sum",
                   help="Path-embedding LayerNorm: after the path sum (default; "
                        "cancels the 1/sqrt(k) scale), on each edge term, or none.")
    p.add_argument("--random_mask", choices=["off", "fixed", "resample"], default="off",
                   help="Ablation: shuffle each query's keys before building hop masks, "
                        "so heads see the same number of nodes but from any hop. "
                        "fixed = same per graph every epoch; resample = new every pass.")

    # Training
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lr_min", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=3e-4)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_epochs", type=int, default=500)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--lr_scheduler", choices=["cosine", "plateau", "constant"],
                   default="cosine",
                   help="cosine: per-step warmup + cosine to lr_min over "
                        "--cosine_epochs. plateau: warmup, then ReduceLROnPlateau "
                        "(factor 0.5, --reduce_lr_patience). constant: warmup, then "
                        "constant lr. (Before this flag both cosine and plateau were "
                        "created; the cosine step overwrote the plateau cuts.)")
    p.add_argument("--cosine_epochs", type=int, default=None,
                   help="Cosine length in epochs. Default: the usual schedule length "
                        "for the dataset (DEFAULT_COSINE_EPOCHS, e.g. ZINC 2000, "
                        "Peptides 250, PascalVOC/COCO 200, PCQM-Contact 150), capped at "
                        "--max_epochs; other datasets use --max_epochs. After the "
                        "cosine ends the lr stays at --lr_min.")
    p.add_argument("--mrr_mode", choices=["raw", "filtered", "ext_filtered"],
                   default="raw",
                   help="Link-level MRR (PCQM-Contact): raw = LRGB/GraphGPS code "
                        "(other true tails and the self-loop stay candidates); filtered "
                        "removes other true tails; ext_filtered also removes the "
                        "self-loop (Tonshoff et al. 2023).")
    p.add_argument("--link_num_neg", type=int, default=1,
                   help="Training negatives per positive pair for link tasks "
                        "(random node of the same graph; reference uses 1).")
    p.add_argument("--reduce_lr_patience", type=int, default=10)
    p.add_argument("--warmup_ratio", type=float, default=0.01)
    p.add_argument("--grad_clip", type=float, default=5.0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--dist_mask_workers", type=int, default=8)

    # Misc
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--save_dir", type=str, default="checkpoints_hop_masked_light")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--random_global_prob", type=float, default=0.0,
                   help="Exact train-time probability of global promotion.")
    p.add_argument("--missing_shell", choices=["self", "legacy_global"],
                   default="self")
    p.add_argument("--shell_beta", type=float, default=0.0,
                   help="Subtract beta * log(shell size) in restricted heads.")
    p.add_argument("--path_gates", choices=["tied", "split"], default="tied")
    p.add_argument("--path_channels", choices=["kv", "k", "v", "off"],
                   default="kv")
    p.add_argument("--continuous_edge_width", choices=["legacy", "observed"],
                   default="legacy")
    p.add_argument("--link_decoder", choices=["dot", "dot_path"], default="dot")
    p.add_argument("--link_negatives", choices=["legacy", "clean"],
                   default="legacy")
    p.add_argument("--amp", action="store_true", default=False,
                   help="bf16 autocast for the forward pass (CUDA only).")
    return p


def parse_args():
    args, unknown = build_parser().parse_known_args()
    print(args.__dict__)
    print("Unknown args = ", unknown)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args


def _move_batch_to_device(batch, device, max_hops):
    # batch can be (pyg_batch, dist, node_masks) or
    #             (pyg_batch, dist, node_masks, path_data)
    # dist: int16 (B, N, N) distance index (-1 = none); the one-hot float
    # (B, K, N, N) hop masks are built on the device.
    if len(batch) == 4:
        pyg_batch, dist, node_masks, path_data = batch
    else:
        pyg_batch, dist, node_masks = batch
        path_data = None
    # path_data stays on CPU (the model moves what it needs); drop the copy the
    # collate attached to the batch so Batch.to() doesn't transfer it too.
    if getattr(pyg_batch, "path_data", None) is not None:
        del pyg_batch.path_data
    dist = dist.to(device, non_blocking=True)
    if dist.dim() == 3:
        hops = torch.arange(max_hops, device=device, dtype=dist.dtype)
        dist_masks = (dist.unsqueeze(1) == hops.view(1, -1, 1, 1)).float()
    else:
        dist_masks = dist
    return pyg_batch.to(device), dist_masks, node_masks.to(device), path_data


def _predict_on_device(task, logits):
    """Same output as task.predict, but stays on the device (no per-batch sync)."""
    logits = logits.detach()
    if task.task_type == "multi_label":
        return torch.sigmoid(logits)
    if task.task_type == "regression":
        return logits
    if task.task_type == "multiclass":
        return logits.argmax(dim=-1)
    raise ValueError(f"Unknown task_type: {task.task_type}")


def _run_link_epoch(model, loader, task, device, optimizer=None, scheduler=None,
                    grad_clip=1.0, amp=False):
    """Raw metric: mean of per-graph Exphormer-style raw MRR.

    Historical filtered/ext_filtered modes retain their original per-positive
    aggregation and are supported with the original dot decoder only.
    """
    from metrics_hop_v2 import (
        build_link_targets, build_clean_link_targets, pcqm_pair_logits,
        pcqm_graph_mrr, link_reciprocal_ranks,
    )

    is_train = optimizer is not None
    model.train(is_train)
    mode = getattr(task, "mrr_mode", "raw")
    num_neg = getattr(task, "link_num_neg", 1)
    sampler = getattr(task, "link_negatives", "legacy")
    build_pairs = (build_clean_link_targets if sampler == "clean"
                   else build_link_targets)

    losses = []
    rr_total = torch.zeros((), dtype=torch.float64, device=device)
    rr_count = 0
    for batch in loader:
        pyg, dm, nm, path_data = _move_batch_to_device(
            batch, device, model.max_hops
        )
        if path_data is not None:
            pyg.path_data = path_data
        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16,
                enabled=amp and str(device).startswith("cuda"),
            ):
                h, _, aux, pair_bias = model(pyg, dm, nm)

            h = h.float()
            edges, labels = build_pairs(pyg, num_neg_per_pos=num_neg)
            logits = pcqm_pair_logits(h, edges, pyg, pair_bias)
            loss = (task.loss_fn(logits, labels.float()) if labels.numel()
                    else logits.sum() * 0.0) + aux.float()

        if is_train:
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        losses.append(loss.detach())
        if mode == "raw":
            rr = pcqm_graph_mrr(h.detach(), pyg, pair_bias)
        elif pair_bias is None:
            rr = link_reciprocal_ranks(h.detach(), pyg, mode)
        else:
            raise ValueError("dot_path is implemented for raw MRR only")
        rr_total += rr.double().sum()
        rr_count += rr.numel()

    mean_loss = torch.stack(losses).mean().item() if losses else 0.0
    return mean_loss, (rr_total.item() / rr_count if rr_count else 0.0)


def run_epoch(model, loader, task, device, optimizer=None, scheduler=None,
              grad_clip=1.0, amp=False):
    """Run one epoch. Returns (loss, metric)."""
    if getattr(task, "level", None) == "link":
        return _run_link_epoch(model, loader, task, device, optimizer=optimizer,
                               scheduler=scheduler, grad_clip=grad_clip, amp=amp)
    is_train = optimizer is not None
    model.train(is_train)

    # Loss / predictions / labels stay on the device; one transfer per epoch.
    loss_sum, n_batches, preds_acc, labels_acc = None, 0, [], []
    for batch in loader:
        pyg_batch, dist_masks, node_masks, path_data = _move_batch_to_device(
            batch, device, model.max_hops)
        # Attach path_data to batch if present
        if path_data is not None:
            pyg_batch.path_data = path_data
        if is_train:
            optimizer.zero_grad()
        with torch.set_grad_enabled(is_train):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                                enabled=amp and str(device).startswith("cuda")):
                logits, _, aux_loss, _ = model(pyg_batch, dist_masks, node_masks)
            logits, aux_loss = logits.float(), aux_loss.float()
            task_loss = task.loss(logits, pyg_batch.y)
            loss = task_loss + aux_loss

        if is_train:
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        tl = task_loss.detach()
        loss_sum = tl if loss_sum is None else loss_sum + tl
        n_batches += 1
        preds_acc.append(_predict_on_device(task, logits))
        labels_acc.append(pyg_batch.y.detach())

    y_pred = torch.cat(preds_acc, dim=0).cpu().numpy()
    y_true = torch.cat(labels_acc, dim=0).cpu().numpy()
    metric = task.compute_metric(y_pred, y_true)
    return float(loss_sum.item() / max(n_batches, 1)), float(metric)


@torch.no_grad()
def attn_diagnostics(model, loader, device, tag, max_batches=10):
    """Per layer/head: ||k||, ||P|| (after LayerNorm), gate g, ||g*P||/||k||,
    head share of attention-output norm, and share of the V path term."""
    mods = [layer.attn for layer in model.layers]
    was_training = model.training
    model.eval()
    for m in mods:
        m.collect_stats, m.stats = True, {}
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        pyg_batch, dist_masks, node_masks, path_data = _move_batch_to_device(
            batch, device, model.max_hops)
        if path_data is not None:
            pyg_batch.path_data = path_data
        model(pyg_batch, dist_masks, node_masks)
    for m in mods:
        m.collect_stats = False
    model.train(was_training)

    print(f"\n=== attention diagnostics [{tag}] ({max_batches} batches) ===", flush=True)
    for li, m in enumerate(mods):
        st, n = m.stats, max(m.stats.get("n_nodes", 1.0), 1.0)
        k_n = st["k_norm"] / n
        out_n = st["out_norm"] / n
        share = out_n / out_n.sum().clamp_min(1e-12)
        has_p = "p_norm" in st
        g = m.path_gate_scale.item() if hasattr(m, "path_gate_scale") else None
        hdr = f"layer {li}" + (f" | gate g = {g:+.4f}" if g is not None else "")
        if hasattr(m, "path_v_scale"):
            hdr += f" | V gate = {m.path_v_scale.item():+.4f}"
        print(hdr, flush=True)
        print(f"  {'head':>4} {'hops':>14} {'|k|':>8} {'|P|':>8} {'|gP|/|k|':>9} "
              f"{'out share':>9} {'Pv/out':>7}", flush=True)
        hop_sets = (model.per_layer_hop_sets[li] if not model.multihop_attn
                    else ["all"] * len(k_n))
        for h in range(len(k_n)):
            hs = hop_sets[h]
            hs = "GLOBAL" if hs is None else str(hs)
            if has_p:
                p_n = (st["p_norm"][h] / st["p_cnt"][h].clamp_min(1.0)).item()
                ratio = abs(g) * p_n / max(k_n[h].item(), 1e-12)
                pv = (st["pv_norm"][h] / n / out_n[h].clamp_min(1e-12)).item()
                ptxt = f"{p_n:>8.3f} {ratio:>9.4f}"
                pvtxt = f"{pv:>7.3f}"
            else:
                ptxt, pvtxt = f"{'-':>8} {'-':>9}", f"{'-':>7}"
            print(f"  {h:>4} {hs[:14]:>14} {k_n[h].item():>8.3f} {ptxt} "
                  f"{share[h].item():>9.3f} {pvtxt}", flush=True)
    print(flush=True)


# Usual cosine schedule length (epochs) per dataset: GraphGPS / Tonshoff et al.
# 2023 settings. Used when --cosine_epochs is not given (capped at max_epochs),
# so long --max_epochs / --patience budgets don't stretch the cosine.
DEFAULT_COSINE_EPOCHS = {
    "ZINC12k": 2000, "Peptides-func": 250, "Peptides-struct": 250,
    "PascalVOC-SP": 200, "COCO-SP": 200, "PCQM-Contact": 150,
    "MNIST": 150, "CIFAR10": 150, "PATTERN": 100, "CLUSTER": 100,
    "ogbg-molhiv": 100, "ogbg-molpcba": 100,
}


def cosine_horizon(args):
    if args.cosine_epochs:
        return args.cosine_epochs
    name = args.dataset
    try:                                     # resolve aliases (e.g. "zinc12k")
        from data import canonicalize_dataset_name
        name = canonicalize_dataset_name(name)
    except Exception:
        pass
    return min(DEFAULT_COSINE_EPOCHS.get(name, args.max_epochs), args.max_epochs)


def build_optimizer_and_schedulers(model, args, steps_per_epoch, higher_is_better):
    """(optimizer, per-step scheduler, plateau scheduler or None) for
    --lr_scheduler cosine | plateau | constant. Only one scheduler sets the lr
    after warmup, so plateau cuts are not overwritten."""
    spe = max(steps_per_epoch, 1)
    horizon = cosine_horizon(args) if args.lr_scheduler == "cosine" else args.max_epochs
    total_steps = max(horizon * spe, 1)
    optimizer, scheduler = build_grouped_optimizer_and_scheduler(
        named_parameters=list(model.named_parameters()), lr_max=args.lr,
        lr_min=args.lr_min, weight_decay=args.weight_decay,
        total_steps=total_steps, warmup_ratio=args.warmup_ratio)
    plateau = None
    if args.lr_scheduler != "cosine":
        # Replace the cosine LambdaLR by a warmup that stops after warmup.
        for g in optimizer.param_groups:
            g["lr"] = g["initial_lr"]
        scheduler = WarmupOnlyScheduler(
            optimizer, warmup_steps=int(args.warmup_ratio * total_steps),
            lr_min=args.lr_min)
        if args.lr_scheduler == "plateau":
            plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="max" if higher_is_better else "min", factor=0.5,
                patience=args.reduce_lr_patience, min_lr=args.lr_min)
    return optimizer, scheduler, plateau


def build_data_task_model(args):
    """Loaders, task and model from parsed args (shared with the profiler)."""
    train_loader, val_loader, test_loader, _, _, _, dataset_info = get_loaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_dist_masks=True,
        max_hops=args.max_hops,
        dist_mask_workers=args.dist_mask_workers,
        use_lap_pe=False,
        lap_pe_dim=0,
        dataset_name=args.dataset,
        return_info=True,
        seed=args.seed,
        use_path_embeddings=args.use_path_embeddings,
        dist_as_index=True,
        path_ties=args.path_ties,
    )
    dataset_name = dataset_info["name"]

    pos_weight = build_pos_or_class_weight(args, dataset_info, train_loader, args.device)

    task = build_task(dataset_name, dataset_info=dataset_info, pos_weight=pos_weight,
                      focal_gamma=0.0, label_smoothing=0.0)
    task.loss_fn = task.loss_fn.to(args.device)
    task.mrr_mode = args.mrr_mode            # link-level tasks only
    task.link_num_neg = args.link_num_neg
    task.link_negatives = args.link_negatives
    if args.link_decoder == "dot_path" and args.mrr_mode != "raw":
        raise ValueError("--link_decoder dot_path requires --mrr_mode raw")

    print(f"[{dataset_name}] task={task.task_type} level={task.level} "
          f"metric={task.metric_name}",
          flush=True)

    edge_dim = dataset_info.get("edge_feat_dim")
    if (args.continuous_edge_width == "observed"
            and dataset_info["node_encoder"] == "linear"):
        ds = getattr(train_loader.dataset, "pyg_dataset", train_loader.dataset)
        e = getattr(ds[0], "edge_attr", None)
        if e is not None:
            edge_dim = 1 if e.ndim == 1 else int(e.shape[-1])

    model = HopMaskedTransformerModel(
        hidden_dim=args.hidden_dim,
        num_heads=args.num_heads,
        ffn_ratio=args.ffn_ratio,
        num_layers=args.num_layers,
        dropout=args.dropout,
        max_hops=args.max_hops,
        hop_mode=args.hop_mode,
        hop_window=args.hop_window,
        hop_file=args.hop_file,
        num_global_heads=args.num_global_heads,
        output_dim=task.output_dim,
        graph_pool=args.graph_pool,
        task_level=task.level,
        dataset_name=dataset_name,
        node_feat_dim=dataset_info.get("node_feat_dim"),
        block_diag_out=args.block_diag_out,
        dynamic_cross_hop=args.dynamic_cross_hop,
        norm_type=args.norm_type,
        mask_type=args.mask_type,
        adj_self_loops=args.adj_self_loops,
        num_post_gat_layers=args.num_post_gat_layers,
        num_gat_heads=args.num_gat_heads,
        use_edge_features=args.use_edge_features,
        edge_feat_dim=edge_dim,
        blend_adj_power=args.blend_adj_power,
        use_edge_bias=args.use_edge_bias,
        multihop_attn=args.multihop_attn,
        multihop_readout=args.multihop_readout,
        multihop_include_global=not args.multihop_no_global,
        use_path_embeddings=args.use_path_embeddings,
        random_global_prob=args.random_global_prob,
        missing_shell=args.missing_shell,
        shell_beta=args.shell_beta,
        path_gates=args.path_gates,
        path_channels=args.path_channels,
        link_decoder=args.link_decoder,
        path_node_terms=args.path_node_terms,
        linear_head=args.linear_head,
        one_linear=args.one_linear,
        random_mask=args.random_mask,
        one_linear_path=args.one_linear_path,
        one_linear_crosshop=args.one_linear_crosshop,
        head_dropout=args.head_dropout,
        head_norm=args.head_norm,
        final_norm=args.final_norm,
        path_norm=args.path_norm,
        path_ties=args.path_ties,
        path_pool=args.path_pool,
        path_attn_heads=args.path_attn_heads,
        path_rebuild=args.path_rebuild,
    ).to(args.device)
    return train_loader, val_loader, test_loader, dataset_info, task, model


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    os.makedirs(args.save_dir, exist_ok=True)
    (train_loader, val_loader, test_loader, dataset_info, task,
     model) = build_data_task_model(args)
    dataset_name = dataset_info["name"]

    if args.multihop_attn:
        print(f"Multi-hop attention: H×K views, readout={args.multihop_readout}",
              flush=True)
    else:
        print("Head -> hop set assignment:", flush=True)
        for h, s in enumerate(model.head_hop_sets):
            print(f"  head {h}: {'GLOBAL' if s is None else s}", flush=True)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable params: {n_params/1e6:.3f}M", flush=True)

    optimizer, scheduler, plateau_scheduler = build_optimizer_and_schedulers(
        model, args, len(train_loader), task.higher_is_better)
    print(f"lr scheduler: {args.lr_scheduler}"
          + (f" (cosine over {cosine_horizon(args)} epochs, then lr_min)"
             if args.lr_scheduler == "cosine" else ""), flush=True)

    best_val = -float("inf") if task.higher_is_better else float("inf")
    best_test = None
    best_epoch = -1
    epochs_since_improve = 0
    start_epoch = 0

    # Resume from checkpoint
    if args.checkpoint is not None:
        print(f"Loading checkpoint from: {args.checkpoint}", flush=True)
        ckpt = torch.load(args.checkpoint, map_location=args.device)

        model.load_state_dict(ckpt["model"])
        print("  ✓ model weights loaded", flush=True)

        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
            print("  ✓ optimizer state loaded", flush=True)

        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
            print("  ✓ step-scheduler state loaded", flush=True)
        elif "epoch" in ckpt:
            completed_steps = ckpt["epoch"] * len(train_loader)
            for _ in range(completed_steps):
                scheduler.step()
            print(f"  ✓ step-scheduler fast-forwarded ({completed_steps} steps)",
                  flush=True)

        if plateau_scheduler is not None and ckpt.get("plateau_scheduler"):
            plateau_scheduler.load_state_dict(ckpt["plateau_scheduler"])
            print("  ✓ plateau-scheduler state loaded", flush=True)

        if "best_val" in ckpt:
            best_val = ckpt["best_val"]
        if "best_test" in ckpt:
            best_test = ckpt["best_test"]
        if "best_epoch" in ckpt:
            best_epoch = ckpt["best_epoch"]
        if "epochs_since_improve" in ckpt:
            epochs_since_improve = ckpt["epochs_since_improve"]
        if "epoch" in ckpt:
            start_epoch = ckpt["epoch"] + 1

        print(f"  Resuming from epoch {start_epoch} "
              f"(best_val={best_val:.4f} at epoch {best_epoch})", flush=True)

    attn_diagnostics(model, val_loader, args.device, tag=f"start (epoch {start_epoch})")

    for epoch in range(start_epoch, args.max_epochs):
        t0 = time.time()
        tr_loss, tr_metric = run_epoch(
            model, train_loader, task, args.device,
            optimizer=optimizer, scheduler=scheduler, grad_clip=args.grad_clip,
            amp=args.amp,
        )
        va_loss, va_metric = run_epoch(model, val_loader, task, args.device,
                                       amp=args.amp)
        if plateau_scheduler is not None:
            plateau_scheduler.step(va_metric)
        te_loss, te_metric = run_epoch(model, test_loader, task, args.device,
                                       amp=args.amp)
        dt = time.time() - t0

        improved = (
            va_metric > best_val if task.higher_is_better else va_metric < best_val
        )
        if improved:
            best_val = va_metric
            best_test = te_metric
            best_epoch = epoch
            epochs_since_improve = 0
            ckpt_path = os.path.join(args.save_dir, f"best_{dataset_name}.pt")
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "plateau_scheduler": (plateau_scheduler.state_dict()
                                          if plateau_scheduler is not None else None),
                    "args": vars(args),
                    "epoch": epoch,
                    "best_val": best_val,
                    "best_test": best_test,
                    "best_epoch": best_epoch,
                    "epochs_since_improve": epochs_since_improve,
                },
                ckpt_path,
            )
        else:
            epochs_since_improve += 1

        ml = task.metric_label
        print(
            f"epoch {epoch:03d} | {dt:5.1f}s | lr {optimizer.param_groups[0]['lr']:.2e} | "
            f"train loss {tr_loss:.4f} {ml} {tr_metric:.4f} | "
            f"val loss {va_loss:.4f} {ml} {va_metric:.4f} | "
            f"test loss {te_loss:.4f} {ml} {te_metric:.4f} | "
            f"best val {best_val:.4f} (epoch {best_epoch}, test {best_test})",
            flush=True,
        )

        if epochs_since_improve >= args.patience:
            print(f"early stopping at epoch {epoch} "
                  f"(no val improvement in {args.patience} epochs)", flush=True)
            break

    print(f"BEST: val {ml} {best_val:.4f} | test {ml} {best_test:.4f} "
          f"(epoch {best_epoch})", flush=True)

    best_path = os.path.join(args.save_dir, f"best_{dataset_name}.pt")
    if os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=args.device)["model"])
        attn_diagnostics(model, val_loader, args.device, tag=f"best (epoch {best_epoch})")


if __name__ == "__main__":
    main()

