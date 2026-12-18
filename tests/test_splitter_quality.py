import json

import numpy as np
import pytest
import torch

from s2r.data import quality as Q
from s2r.data.splitter import DataSplitter, SplitError

Y = np.repeat(np.arange(10), 5000)
YT = np.repeat(np.arange(10), 1000)


@pytest.fixture
def sp(tmp_path):
    s = DataSplitter(tmp_path / "splits", Y, YT, n_folds=5, seed=1234)
    s.build()
    return s


def test_build_verifies_spec(sp):
    r = sp.verify()
    assert r["ok"] and r["levels"]["p20"]["per_class"] == 1000 and r["levels"]["p100"]["n"] == 50000
    assert r["levels"]["p0"]["n"] == 0
    assert r["test"] == {"test_a": 5000, "test_b": 5000}


def test_fold_indices_disjoint_tensors(sp):
    tr, va = sp.fold_indices(20, 2)                 # train: 4/5 of p20; val: fold 2 of p100
    assert tr.dtype == torch.long and len(tr) == 8000 and len(va) == 10000
    assert not set(tr.tolist()) & set(va.tolist())


def test_verify_catches_hand_edit(sp):
    p = sp.dir / "p20.json"
    d = json.loads(p.read_text())
    d["fold"][0], d["fold"][1] = d["fold"][1], d["fold"][0]
    d["indices"][0] = d["indices"][1]               # repeated index
    p.write_text(json.dumps(d))
    with pytest.raises(SplitError, match="repeated indices"):
        sp.verify()


def test_verify_catches_test_overlap(sp):
    p = sp.dir / "test_ab.json"
    d = json.loads(p.read_text())
    d["test_b"][0] = d["test_a"][0]
    p.write_text(json.dumps(d))
    with pytest.raises(SplitError, match="overlap"):
        sp.verify()


def test_datasets(sp):
    x = np.zeros((50000, 32, 32, 3), np.uint8)
    xt = np.zeros((10000, 32, 32, 3), np.uint8)
    ds = sp.datasets(20, 0, x_train=x, x_test=xt)
    assert ds.sizes() == {"train": 8000, "val": 10000, "test_a": 5000, "test_b": 5000}
    assert sp.datasets(0, 0, x_train=x, x_test=xt).sizes()["train"] == 0
    img, y = ds.val[0]
    assert img.shape == (3, 32, 32) and 0 <= y < 10


def _imgs(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 32, 32, 3), dtype=np.uint8)


def test_exact_groups_and_cross():
    x = _imgs(6)
    x[4] = x[1]
    x[5] = x[1]
    h = Q.pixel_hashes(x)
    g = Q.exact_groups(h)
    assert len(g) == 1 and g[0].tolist() == [1, 4, 5]
    assert Q.exact_cross(h[:2], h[4:]).tolist() == [1]


def test_label_conflicts():
    g = [np.array([0, 3]), np.array([1, 2])]
    assert len(Q.label_conflicts(g, np.array([0, 5, 5, 1]))) == 1


def test_near_duplicates_survive_brightness_and_jpeg_noise():
    x = np.stack([np.kron(np.random.default_rng(i).integers(0, 256, (8, 8, 3)), np.ones((4, 4, 1)))
                  for i in range(50)]).astype(np.uint8)          # blocky = natural-image-like smoothness
    twin = np.clip(x[7].astype(int) * 0.9 + 10 + np.random.default_rng(9).normal(0, 3, x[7].shape), 0, 255)
    x = np.concatenate([x, twin[None].astype(np.uint8)])
    f = Q.thumb_features(x)
    s, j = Q.nearest_neighbour(f)
    p = Q.near_pairs(s, j, 0.98)
    assert p.tolist() == [[7, 50]]


def test_degenerate():
    x = _imgs(4)
    x[1] = 128
    x[2] = 0
    st = Q.image_stats(x)
    r = Q.degenerate_reasons(st)
    assert r["low_contrast"].tolist() == [False, True, True, False]
    assert r["too_dark"][2] and r["few_colours"][1]


def test_split_leaks():
    pairs = np.array([[0, 5], [1, 2]])
    assert Q.split_leaks(pairs, np.array([0, 1, 2]), np.array([5, 6])) == 1


def test_leakage_flag_both_references():
    from s2r.audit.leakage import flag
    ids = np.array(["a.jpg", "b (2).jpg", "c.jpg"])
    nn = {"test": (np.array([0.97, 0.10, 0.50]), np.array([4, 0, 0])),
          "train": (np.array([0.99, 0.96, 0.20]), np.array([7, 8, 0]))}
    out = flag(nn, ids, 0.95)
    assert [i for i, _ in out] == ["a.jpg", "b (2).jpg"]            # a counted once, test hit first
    assert out[0][1].startswith("test[4]") and out[1][1].startswith("train[8]")
