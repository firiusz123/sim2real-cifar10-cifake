import numpy as np
import pytest
from PIL import Image

from s2r.data import corruptions as C
from s2r.data.cifake import assert_not_real, list_fake
from s2r.data.jpeg import estimate_quality, reencode
from s2r.data.splits import assign_folds, level_subset, split_test_halves

Y = np.repeat(np.arange(10), 5000)          # CIFAR-10 train label layout
YT = np.repeat(np.arange(10), 1000)


@pytest.mark.parametrize("level,per_class", [(5, 250), (10, 500), (25, 1250), (100, 5000)])
def test_level_subset_stratified(level, per_class):
    idx = level_subset(Y, level, seed=1234)
    assert np.bincount(Y[idx]).tolist() == [per_class] * 10
    assert np.array_equal(idx, level_subset(Y, level, seed=1234))   # deterministic


def test_subsets_nested():
    s5, s10, s25 = (set(level_subset(Y, lv, 1234)) for lv in (5, 10, 25))
    assert s5 <= s10 <= s25


def test_folds_stratified_disjoint_cover():
    idx = level_subset(Y, 5, 1234)
    f = assign_folds(Y, idx, 5, 1234)
    assert sorted(set(f)) == [0, 1, 2, 3, 4]
    for k in range(5):
        assert np.bincount(Y[idx[f == k]], minlength=10).tolist() == [50] * 10   # 250/class / 5 folds
    assert len(idx) == sum((f == k).sum() for k in range(5))


def test_test_halves():
    a, b = split_test_halves(YT, 1234)
    assert len(set(a) & set(b)) == 0 and len(a) + len(b) == 10000
    assert np.bincount(YT[a]).tolist() == [500] * 10 == np.bincount(YT[b]).tolist()


def test_real_assert(tmp_path):
    with pytest.raises(AssertionError):
        assert_not_real("dataset/cifake/train/REAL/1.jpg")
    assert_not_real("dataset/cifake/train/FAKE/1.jpg")
    for split in ("train", "test"):
        (tmp_path / split / "FAKE").mkdir(parents=True)
        (tmp_path / split / "REAL").mkdir(parents=True)
        Image.new("RGB", (32, 32)).save(tmp_path / split / "FAKE" / "1 (2).jpg")
        Image.new("RGB", (32, 32)).save(tmp_path / split / "REAL" / "1.jpg")
    files = list_fake(tmp_path)
    assert len(files) == 2 and all("REAL" not in f.parts for f in files)


@pytest.mark.parametrize("q", [30, 75, 90, 95])
def test_jpeg_quality_roundtrip(tmp_path, q):
    p = tmp_path / "x.jpg"
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(p, quality=q)
    est, exact, _ = estimate_quality(p)
    assert est == q and exact


def test_reencode_shape():
    x = np.random.default_rng(0).integers(0, 255, (4, 32, 32, 3), dtype=np.uint8)
    y = reencode(x, 80)
    assert y.shape == x.shape and y.dtype == np.uint8


def test_corruptions_deterministic_and_index_based():
    x = np.random.default_rng(0).integers(0, 255, (6, 32, 32, 3), dtype=np.uint8)
    idx = np.arange(100, 106)
    for cond in C.conditions():
        a, b = C.corrupt(x, idx, cond), C.corrupt(x, idx, cond)
        assert a.shape == x.shape and a.dtype == np.uint8 and np.array_equal(a, b), cond
    # noise for image 103 does not depend on which other images are in the batch
    full = C.corrupt(x, idx, "noise_0.1")
    one = C.corrupt(x[3:4], idx[3:4], "noise_0.1")
    assert np.array_equal(full[3], one[0])
    assert len(C.conditions()) == 10
