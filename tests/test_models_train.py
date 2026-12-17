import numpy as np
import pytest
import torch

from s2r.data.mixed import ArrayDataset, PooledStream
from s2r.evaluate import ece, metrics
from s2r.models import build_model
from s2r.pseudo.filter import select
from s2r.stats import gap_closed, paired_bootstrap, verdict
from s2r.train import soft_ce, symmetric_ce

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.parametrize("bb", ["cnn", "resnet18"])
def test_shape_dtype(bb):
    m = build_model(bb, pretrained=False).to(DEV).eval()
    with torch.no_grad():
        out = m(torch.randn(4, 3, 32, 32, device=DEV))
    assert out.shape == (4, 10) and out.dtype == torch.float32


def test_resnet_stem():
    m = build_model("resnet18", pretrained=False)
    assert m.conv1.kernel_size == (3, 3) and m.conv1.stride == (1, 1)
    assert isinstance(m.maxpool, torch.nn.Identity)
    feats = {}
    m.layer4.register_forward_hook(lambda _m, _i, o: feats.update(l4=o.shape))  # hook must return None
    m(torch.randn(1, 3, 32, 32))
    assert feats["l4"][-2:] == (4, 4)          # 32 -> 4 with 3 stride-2 stages, no stem downsampling


@pytest.mark.parametrize("bb", ["cnn", "resnet18"])
def test_single_batch_overfit(bb):
    torch.manual_seed(0)
    m = build_model(bb, pretrained=False).to(DEV)
    x = torch.randn(32, 3, 32, 32, device=DEV)
    y = torch.arange(32, device=DEV) % 10
    t = torch.nn.functional.one_hot(y, 10).float()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(300):
        loss = soft_ce(m(x), t)
        opt.zero_grad(); loss.backward(); opt.step()
        if loss.item() < 0.05:
            break
    assert loss.item() < 0.05, f"{bb} cannot overfit one batch: loss {loss.item():.3f}"


def test_sce_finite_and_ce_matches_torch():
    logits = torch.randn(8, 10)
    y = torch.randint(0, 10, (8,))
    t = torch.nn.functional.one_hot(y, 10).float()
    assert torch.allclose(soft_ce(logits, t), torch.nn.functional.cross_entropy(logits, y), atol=1e-6)
    assert torch.isfinite(symmetric_ce(logits, t, 0.1, 1.0))


def test_metrics_toy():
    y = np.arange(20) % 10
    pred = y.copy()
    pred[15:] = (y[15:] + 1) % 10                  # last 5 wrong -> acc 0.75
    probs = np.full((20, 10), 0.1 / 9)
    probs[np.arange(20), pred] = 0.9
    m = metrics(probs, y)
    assert abs(m["acc"] - 0.75) < 1e-9 and 0 < m["macro_f1"] < 1 and 0.5 < m["macro_auc"] <= 1
    # ECE by hand: 4 samples, each alone in its bin -> mean |correct - conf|
    p2 = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    y2 = np.array([0, 1, 1, 1])
    assert abs(ece(p2, y2) - (0.1 + 0.2 + 0.6 + 0.3) / 4) < 1e-9


def test_filter_cap_equal_counts():
    rng = np.random.default_rng(0)
    pred = rng.integers(0, 10, 5000)
    conf = rng.random(5000)
    keep = select(conf, pred, 0.9, cap=True, seed=0)
    counts = np.bincount(pred[keep], minlength=10)
    assert (conf[keep] >= 0.9).all() and len(set(counts)) == 1 and counts[0] > 0
    assert np.array_equal(keep, select(conf, pred, 0.9, cap=True, seed=0))
    with pytest.raises(ValueError):
        select(conf, np.zeros_like(pred), 0.9, cap=True, seed=0)


def test_filter_tau0_cap_keeps_balanced_all():
    rng = np.random.default_rng(1)
    pred = rng.integers(0, 10, 3000)
    conf = rng.random(3000)
    keep = select(conf, pred, 0.0, cap=True, seed=0)
    counts = np.bincount(pred[keep], minlength=10)
    assert len(set(counts)) == 1 and counts[0] == np.bincount(pred, minlength=10).min()
    assert len(select(conf, pred, 0.0, cap=False, seed=0)) == 3000


def _ds(n, flag, label):
    return ArrayDataset(np.zeros((n, 32, 32, 3), np.uint8), np.full(n, label), lambda t: t.float(), synth_flag=flag)


@pytest.mark.parametrize("n_real", [0, 64, 300])
def test_pooled_stream_counts(n_real):
    real = _ds(n_real, False, 1) if n_real else None
    synth = _ds(200, True, 2)
    st = PooledStream(real, synth, 32, torch.Generator().manual_seed(0), workers=0)
    for _ in range(20):
        x, y, flag = next(st)
        assert x.shape == (32, 3, 32, 32) and flag.dtype == torch.bool
        assert torch.equal(flag, y == 2)                              # flag marks exactly the FAKE images
    assert st.seen_real + st.seen_synth == 20 * 32
    if n_real == 0:
        assert st.seen_real == 0
    else:                                                             # share follows set sizes
        share = st.seen_synth / (20 * 32)
        assert abs(share - 200 / (200 + n_real)) < 0.12


def test_bootstrap_and_verdict():
    rng = np.random.default_rng(0)
    b = rng.random(5000) < 0.80
    a = b.copy()
    flip = rng.choice(np.flatnonzero(~b), 250, replace=False)          # a gets +5 pp on the same images
    a[flip] = True
    r = paired_bootstrap(a, b, n_boot=500, seed=0)
    assert abs(r["diff"] - 0.05) < 1e-9 and r["ci_low"] > 0.03 and r["ci_high"] < 0.07
    assert verdict(r["diff"], r["ci_low"], r["ci_high"]) == "rescue"
    assert verdict(-0.02, -0.03, -0.01) == "trap" and verdict(0.02, -0.001, 0.04) == "no effect"
    assert gap_closed(0.85, 0.80, 0.90) == pytest.approx(0.5) and gap_closed(0.9, 0.9, 0.9) is None
