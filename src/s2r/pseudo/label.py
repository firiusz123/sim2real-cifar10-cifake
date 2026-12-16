"""Teacher (UB = 100 % real data, one fold) labels the FAKE pool. Saves softmax + Section 6.3 diagnostics in the teacher's run dir."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from s2r.config import from_dict
from s2r.data.cifake import load_pool
from s2r.data.splits import load_fold
from s2r.data.store import real_train, split_dir
from s2r.evaluate import load_checkpoint, predict
from s2r.pseudo.filter import class_counts, select

POOL_FILE = "pseudo_pool.npz"
DIAG_FILE = "pseudo_diagnostics.json"


def label_pool(teacher_run: str | Path, device: str = "cuda", tau: float = 0.90) -> dict:
    teacher_run = Path(teacher_run)
    model, ck = load_checkpoint(teacher_run, device)
    cfg = from_dict(ck["cfg"])
    if cfg.variant != "UB":
        print(f"warning: teacher run variant is {cfg.variant}, plan says teachers are UB (100 % real data)")

    x_fake, ids = load_pool(cfg.paths.artifacts, drop_flagged=True)
    p_fake = predict(model, x_fake, ck["mean"], ck["std"], device, amp=cfg.amp)
    np.savez_compressed(teacher_run / POOL_FILE, probs=p_fake.astype(np.float32), pred=p_fake.argmax(1),
                        conf=p_fake.max(1), ids=ids)

    # teacher on its own real val fold (exact quality numbers)
    x_all, y_all = real_train(cfg)
    _, va = load_fold(split_dir(cfg), cfg.level, cfg.fold)
    p_val = predict(model, x_all[va], ck["mean"], ck["std"], device, amp=cfg.amp)
    diag = diagnostics(p_val, y_all[va], p_fake, tau, seed=cfg.seed)
    diag["teacher_run"] = str(teacher_run)
    (teacher_run / DIAG_FILE).write_text(json.dumps(diag, indent=2))
    return diag


def diagnostics(p_val: np.ndarray, y_val: np.ndarray, p_fake: np.ndarray, tau: float, seed: int) -> dict:
    conf_v, pred_v = p_val.max(1), p_val.argmax(1)
    hi_v = conf_v >= tau
    conf_f, pred_f = p_fake.max(1), p_fake.argmax(1)
    keep_tau = select(conf_f, pred_f, tau, cap=False, seed=seed)
    try:
        keep_cap = select(conf_f, pred_f, tau, cap=True, seed=seed)
        cap_err = None
    except ValueError as e:
        keep_cap, cap_err = np.array([], dtype=np.int64), str(e)
    return {
        "tau": tau,
        "teacher_val_acc": float((pred_v == y_val).mean()),
        "teacher_val_acc_at_tau": float((pred_v[hi_v] == y_val[hi_v]).mean()) if hi_v.any() else None,
        "val_share_at_tau": float(hi_v.mean()),
        "fake_share_at_tau": float((conf_f >= tau).mean()),
        "fake_mean_conf": float(conf_f.mean()),
        "val_mean_conf": float(conf_v.mean()),
        "fake_pool_size": int(len(p_fake)),
        "fake_class_counts_all": class_counts(pred_f),
        "fake_class_counts_tau": class_counts(pred_f[keep_tau]),
        "fake_class_counts_tau_cap": class_counts(pred_f[keep_cap]),
        "cap_error": cap_err,
    }
