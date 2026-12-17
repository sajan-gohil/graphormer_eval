# inspect_hop_v2.py
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict

import torch
from torch_geometric.datasets import LRGBDataset

import train_hop_v2 as tr
from metrics_hop_v2 import (
    build_link_targets,
    build_clean_link_targets,
    pcqm_pair_logits,
    pcqm_graph_mrr,
)


def load_checkpoint(path, device):
    ck = torch.load(path, map_location="cpu")
    saved = ck["args"]
    args = tr.build_parser().parse_args([])
    vars(args).update(saved)
    args.device = device

    # Old checkpoints had graph-global fallback and graph-level mixer validity.
    if "missing_shell" not in saved:
        args.missing_shell = "legacy_global"

    train, val, test, info, task, model = tr.build_data_task_model(args)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    return args, train, val, test, info, task, model


def move(batch, model, device):
    pyg, dm, nm, pd = tr._move_batch_to_device(batch, device, model.max_hops)
    if pd is not None:
        pyg.path_data = pd
    return pyg, dm, nm


def labels():
    for split in ("train", "val", "test"):
        ds = LRGBDataset(root="./data", name="PCQM-Contact", split=split)
        c = Counter()
        for g in ds:
            vals, nums = g.edge_label.reshape(-1).unique(return_counts=True)
            c.update(dict(zip(vals.tolist(), nums.tolist())))
        print(split, dict(sorted(c.items())))


def smoke(argv):
    args = tr.build_parser().parse_args(argv)
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(args.seed)
    train, _, _, _, task, model = tr.build_data_task_model(args)
    pyg, dm, nm = move(next(iter(train)), model, args.device)
    model.train()
    with torch.autocast(
        device_type="cuda", dtype=torch.bfloat16,
        enabled=args.amp and str(args.device).startswith("cuda"),
    ):
        pred, _, aux, pair_bias = model(pyg, dm, nm)
    pred = pred.float()

    if task.level == "link":
        sampler = (build_clean_link_targets if args.link_negatives == "clean"
                   else build_link_targets)
        edges, y = sampler(pyg, args.link_num_neg)
        logits = pcqm_pair_logits(pred, edges, pyg, pair_bias)

        if pair_bias is not None:
            # Fresh dot_path must initially be exactly the dot model's scorer.
            assert torch.count_nonzero(pair_bias).item() == 0
            torch.testing.assert_close(
                logits, pcqm_pair_logits(pred, edges, pyg), rtol=0, atol=0
            )
        if args.link_negatives == "clean":
            n = pyg.num_nodes
            pos = pyg.edge_label_index[:, pyg.edge_label.reshape(-1) == 1]
            neg = edges[:, y == 0]
            known = torch.cat((pos[0] * n + pos[1], pos[1] * n + pos[0]))
            assert not (neg[0] == neg[1]).any().item()
            assert not torch.isin(neg[0] * n + neg[1], known).any().item()
            assert torch.equal(pyg.batch[neg[0]], pyg.batch[neg[1]])

        rr = pcqm_graph_mrr(pred.detach(), pyg, pair_bias)
        assert rr.shape == (pyg.num_graphs,)
        assert ((rr >= 0) & (rr <= 1)).all().item()
        base_loss = (task.loss_fn(logits, y.float()) if y.numel()
                     else logits.sum() * 0.0)
    else:
        base_loss = task.loss(pred, pyg.y)

    loss = base_loss + aux.float()
    assert torch.isfinite(loss).item(), f"Nonfinite loss: {loss.item()}"
    loss.backward()
    bad = [name for name, p in model.named_parameters()
           if p.grad is not None and not torch.isfinite(p.grad).all().item()]
    assert not bad, f"Nonfinite gradients: {bad}"
    nparam = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"PASS: {args.dataset}, params={nparam:,}, loss={loss.item():.6f}")


@torch.no_grad()
def routing(cli):
    args, _, val, _, _, _, model = load_checkpoint(cli.checkpoint, cli.device)
    if model.multihop_attn or model.mask_type != "shortest_path":
        raise ValueError("routing is for ordinary shortest-path heads")
    if model.random_mask != "off":
        raise ValueError("routing occupancy below assumes unshuffled distances")

    # Each entry: [real queries, missing queries, graphs, missing graphs,
    #              choice rows, changed top keys, sum TV on choice rows].
    stats = defaultdict(lambda: torch.zeros(7, dtype=torch.float64))

    def observer(li):
        def record(attn, base, valid, nm):
            choice = valid.sum(-1) >= 2
            changed = (attn.argmax(-1) != base.argmax(-1)) & choice
            tv = 0.5 * (attn.float() - base.float()).abs().sum(-1)
            vals = torch.stack((
                choice.sum((0, 2)), changed.sum((0, 2)),
                (tv * choice).sum((0, 2)),
            ), dim=-1).double().cpu()
            for h, row in enumerate(vals):
                stats[li, h][4:] += row
        return record

    for li, layer in enumerate(model.layers):
        layer.attn.routing_observer = observer(li)

    for bi, batch in enumerate(val):
        if bi >= cli.batches:
            break
        pyg, dm, nm = move(batch, model, cli.device)
        # B,K,N: does this query have at least one key in each shell?
        present = dm.bool().any(-1)
        for li, sets in enumerate(model.per_layer_hop_sets):
            for h, hs in enumerate(sets):
                row = stats[li, h]
                idx = [] if hs is None else [k for k in hs if 0 < k < present.size(1)]
                if idx:
                    avail = present[:, idx].any(1) & nm
                    row[:4] += torch.stack((
                        nm.sum(), (nm & ~avail).sum(),
                        nm.any(-1).sum(), (nm.any(-1) & ~avail.any(-1)).sum(),
                    )).double().cpu()
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16,
            enabled=args.amp and str(cli.device).startswith("cuda"),
        ):
            model(pyg, dm, nm)

    for layer in model.layers:
        layer.attn.routing_observer = None

    for (li, h), r in sorted(stats.items()):
        nq, mq, ng, mg, choices, changed, tv = r.tolist()
        occ = (f"missing_queries={mq/nq:.3f} missing_graphs={mg/ng:.3f}"
               if nq else "global/self-only assignment")
        route = (f"top_changed={changed/choices:.3f} mean_TV={tv/choices:.4f}"
                 if choices else "no rows with a routing choice")
        print(f"L{li} H{h}: {occ} | {route}")


@torch.no_grad()
def score(cli):
    args, _, val, test, _, task, model = load_checkpoint(cli.checkpoint, cli.device)
    loader = test if cli.split == "test" else val
    if cli.raw:
        task.mrr_mode = "raw"
    if cli.channels and (model.multihop_attn or not model.use_path_embeddings):
        raise ValueError("Channel ablation requires ordinary attention with paths")

    for channels in cli.channels or [args.path_channels]:
        if not model.multihop_attn:
            for layer in model.layers:
                layer.attn.path_channels = channels
        loss, metric = tr.run_epoch(model, loader, task, cli.device, amp=args.amp)
        print(f"{cli.split} channels={channels} loss={loss:.6f} "
              f"{task.metric_label}={metric:.6f}")


def main():
    # Forward all flags after "smoke" to the actual trainer's parser.
    if sys.argv[1:2] == ["smoke"]:
        smoke(sys.argv[2:])
        return

    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("labels")
    r = sub.add_parser("routing")
    r.add_argument("checkpoint")
    r.add_argument("--device", default=default_device)
    r.add_argument("--batches", type=int, default=10)
    s = sub.add_parser("score")
    s.add_argument("checkpoint")
    s.add_argument("--device", default=default_device)
    s.add_argument("--split", choices=["val", "test"], default="val")
    s.add_argument("--raw", action="store_true")
    s.add_argument("--channels", choices=["kv", "k", "v", "off"], nargs="+")
    cli = ap.parse_args()
    if cli.cmd == "labels":
        labels()
    elif cli.cmd == "routing":
        routing(cli)
    else:
        score(cli)


if __name__ == "__main__":
    main()


