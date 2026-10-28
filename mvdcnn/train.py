"""Training loop (Sec. 4.4, Appendix A Tables 2-5).

Adam(lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5),
BCEWithLogitsLoss, ReduceLROnPlateau on validation loss (factor 0.5,
patience 10, min_lr 1e-7), early stopping on validation AUC (patience 25,
min_delta 0, best weights restored), up to 80 epochs, batch size 16,
shuffled training data with drop_last, pinned memory, persistent workers.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .dataset import MultiViewMammoDataset, build_augmentation
from .metrics import compute_metrics
from .model import build_model, count_parameters


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _worker_init(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    import random
    random.seed(seed)


def make_loader(df: pd.DataFrame, cfg: dict, train: bool) -> DataLoader:
    tc = cfg["train"]
    aug = build_augmentation(cfg["augment"]) if train else None
    ds = MultiViewMammoDataset(df, cfg["views"], cfg["preprocess"]["image_size"], aug)
    nw = int(tc["num_workers"])
    g = torch.Generator()
    g.manual_seed(cfg["seed"])
    return DataLoader(
        ds,
        batch_size=tc["batch_size"],
        shuffle=train,
        drop_last=train and len(ds) > tc["batch_size"],
        num_workers=nw,
        pin_memory=tc["pin_memory"] and torch.cuda.is_available(),
        persistent_workers=tc["persistent_workers"] and nw > 0,
        worker_init_fn=_worker_init,
        generator=g,
    )


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp=False):
    """One pass over `loader`. Trains if `optimizer` is given. Returns (loss, y_true, y_prob, idx)."""
    train = optimizer is not None
    model.train(train)
    total, n = 0.0, 0
    ys, ps, ids = [], [], []
    with torch.set_grad_enabled(train):
        for x, y, i in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(x)
                loss = criterion(logits.float(), y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total += loss.item() * len(y)
            n += len(y)
            ys.append(y.detach().cpu().numpy())
            ps.append(torch.sigmoid(logits.detach().float()).cpu().numpy())
            ids.append(i.numpy())
    return total / max(n, 1), np.concatenate(ys), np.concatenate(ps), np.concatenate(ids)


def fit(cfg: dict, train_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: Path) -> tuple[nn.Module, pd.DataFrame]:
    tc = cfg["train"]
    device = get_device()
    model = build_model(cfg).to(device)
    print(f"[train] device={device}  params={count_parameters(model):,}  "
          f"train={len(train_df)}  val={len(val_df)}")

    pos_weight = torch.tensor([tc["pos_weight"]], device=device) if tc.get("pos_weight") else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=tc["lr"], betas=tuple(tc["betas"]),
                                 eps=tc["eps"], weight_decay=tc["weight_decay"])
    sc = tc["scheduler"]
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=sc["factor"],
                                                           patience=sc["patience"], min_lr=sc["min_lr"])
    amp = bool(tc.get("amp")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if amp else None

    train_loader, val_loader = make_loader(train_df, cfg, True), make_loader(val_df, cfg, False)
    es = tc["early_stopping"]
    best_auc, best_state, best_epoch, bad = -np.inf, None, 0, 0
    history = []
    thr = tc["threshold"]

    for epoch in range(1, tc["epochs"] + 1):
        t0 = time.time()
        tl, ty, tp, _ = run_epoch(model, train_loader, criterion, device, optimizer, scaler, amp)
        vl, vy, vp, _ = run_epoch(model, val_loader, criterion, device, amp=amp)
        tm, vm = compute_metrics(ty, tp, thr), compute_metrics(vy, vp, thr)
        scheduler.step(vl)
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_loss": tl, "train_acc": tm["accuracy"], "train_auc": tm["auc"],
                        "val_loss": vl, "val_acc": vm["accuracy"], "val_auc": vm["auc"],
                        "val_recall": vm["recall"], "val_specificity": vm["specificity"], "lr": lr})
        print(f"[train] ep {epoch:3d}/{tc['epochs']}  loss {tl:.4f}/{vl:.4f}  acc {tm['accuracy']:.3f}/"
              f"{vm['accuracy']:.3f}  auc {tm['auc']:.3f}/{vm['auc']:.3f}  lr {lr:.1e}  {time.time() - t0:.0f}s")

        val_auc = vm["auc"] if np.isfinite(vm["auc"]) else -vl
        if val_auc > best_auc + es["min_delta"]:
            best_auc, best_epoch, bad = val_auc, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"model": best_state, "epoch": epoch, "val_auc": best_auc, "config": cfg},
                       out_dir / "best_model.pt")
        else:
            bad += 1
            if bad >= es["patience"]:
                print(f"[train] early stopping at epoch {epoch} (best val AUC {best_auc:.4f} @ epoch {best_epoch})")
                break
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)

    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    if best_state is not None:                       # restore best weights
        model.load_state_dict(best_state)
    with open(out_dir / "train_summary.json", "w") as f:
        json.dump({"best_epoch": best_epoch, "best_val_auc": best_auc, "epochs_run": len(history)}, f, indent=2)
    return model, pd.DataFrame(history)
