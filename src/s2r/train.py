"""Fixed-step training harness. Same optimizer, schedule, batch size and step count for every variant
at a given backbone x level. Keeps the checkpoint with the best clean validation accuracy."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from s2r.config import RunConfig, dump_config, git_state, to_dict
from s2r.data.mixed import ArrayDataset, BatchStream, PooledStream
from s2r.data.splits import load_train_val
from s2r.data.store import real_train, split_dir
from s2r.data.transforms import BatchMix, norm_stats, train_transform
from s2r.evaluate import predict
from s2r.models import build_model
from s2r.pseudo.filter import load_student_pool
from s2r.seed import seed_all


# ---------- losses (soft targets, so MixUp/CutMix work with both) ----------
def soft_ce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * F.log_softmax(logits, 1)).sum(1).mean()


def symmetric_ce(logits: torch.Tensor, target: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
    """SCE (Wang et al. 2019): alpha*CE + beta*RCE, RCE = -sum p * log(clamp(target, 1e-4))."""
    p = F.softmax(logits, 1).clamp(min=1e-7, max=1.0)
    rce = -(p * torch.log(target.clamp(min=1e-4, max=1.0))).sum(1).mean()
    return alpha * soft_ce(logits, target) + beta * rce


def lr_lambda(total: int, warmup: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return f


def train(cfg: RunConfig) -> Path:
    device = cfg.device if torch.cuda.is_available() else "cpu"
    gen = seed_all(cfg.seed)
    run_dir = cfg.run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, run_dir / "config.yaml")
    (run_dir / "git.txt").write_text(git_state() + "\n")

    # data: real subset (fold-train part of the level) + optional pseudo-labelled FAKE set, pooled
    x_all, y_all = real_train(cfg)
    tr, va = load_train_val(split_dir(cfg), cfg.level, cfg.fold)
    synth_ds, pool_info, xs = None, {}, None
    if cfg.synth:
        xs, ys, pool_info = load_student_pool(cfg)
    # normalisation from the training images only (real subset + FAKE set)
    mean, std = norm_stats(np.concatenate([x_all[tr], xs]) if xs is not None else x_all[tr])  # uint8 concat
    tf = train_transform(mean, std, cfg.augment, cfg.randaugment_n, cfg.randaugment_m)
    if cfg.synth:
        real_ds = ArrayDataset(x_all[tr], y_all[tr], tf, synth_flag=False) if len(tr) else None
        synth_ds = ArrayDataset(xs, ys, tf, synth_flag=True)
        stream = PooledStream(real_ds, synth_ds, cfg.batch_size, gen, cfg.num_workers)
    else:
        stream = BatchStream(ArrayDataset(x_all[tr], y_all[tr], tf), None, cfg.batch_size, 0, gen, cfg.num_workers)
    mixer = BatchMix(cfg.mix_prob, cfg.mixup_alpha, cfg.cutmix_alpha, enabled=cfg.augment)
    x_val, y_val = x_all[va], y_all[va]

    model = build_model(cfg.backbone).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=cfg.base_lr, momentum=cfg.momentum,
                          nesterov=True, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cfg.total_steps, cfg.warmup_steps))
    use_amp = cfg.amp and device.startswith("cuda")

    best_acc, best_step, t0 = -1.0, -1, time.time()
    log = open(run_dir / "metrics.jsonl", "w")
    for step in range(1, cfg.total_steps + 1):
        model.train()
        x, y, _ = next(stream)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        x, target = mixer(x, y)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(x.contiguous(memory_format=torch.channels_last))
        logits = logits.float()
        loss = symmetric_ce(logits, target, cfg.sce_alpha, cfg.sce_beta) if cfg.loss == "sce" else soft_ce(logits, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"loss is {loss.item()} at step {step}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

        if step % cfg.eval_every == 0 or step == cfg.total_steps:
            probs = predict(model, x_val, mean, std, device, amp=cfg.amp)
            val_acc = float((probs.argmax(1) == y_val).mean())
            rec = {"step": step, "loss": round(loss.item(), 5), "lr": sched.get_last_lr()[0],
                   "val_acc": round(val_acc, 5), "seen_real": stream.seen_real, "seen_synth": stream.seen_synth,
                   "time_s": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
            if val_acc > best_acc:
                best_acc, best_step = val_acc, step
                torch.save({"model": model.state_dict(), "cfg": to_dict(cfg), "mean": mean, "std": std,
                            "step": step}, run_dir / "best.pt")
    log.close()

    summary = {"run": cfg.name(), "best_val_acc": best_acc, "best_step": best_step,
               "total_steps": cfg.total_steps, "seen_real": stream.seen_real, "seen_synth": stream.seen_synth,
               "n_train_real": int(len(tr)), "n_val": int(len(va)), "n_train_synth": int(len(synth_ds) if synth_ds else 0),
               "synth_share_of_set": round(len(synth_ds) / (len(synth_ds) + len(tr)), 4) if synth_ds else 0.0,
               "mean": mean, "std": std,
               "train_time_s": round(time.time() - t0, 1), "pool": pool_info, "git": git_state()}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return run_dir
