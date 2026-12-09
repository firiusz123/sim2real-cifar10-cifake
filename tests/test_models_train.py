import numpy as np
import pytest
import torch

from s2r.evaluate import ece, metrics
from s2r.models import build_model
from s2r.pseudo.filter import select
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
