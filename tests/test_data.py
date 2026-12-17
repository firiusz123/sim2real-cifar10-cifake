import numpy as np
import pytest
from PIL import Image

from s2r.data import corruptions as C
from s2r.data.cifake import assert_not_real, list_fake
from s2r.data.jpeg import estimate_quality, reencode
from s2r.data.splits import assign_folds, nested_splits, split_test_halves

Y = np.repeat(np.arange(10), 5000)          # CIFAR-10 train label layout
YT = np.repeat(np.arange(10), 1000)
LV = (5, 10, 25, 100)
SPLITS = nested_splits(Y, LV, 3, 1234)


@pytest.mark.parametrize("level,per_class", [(5, 250), (10, 500), (25, 1250), (100, 5000)])
def test_level_subset_stratified(level, per_class):
    idx, _ = SPLITS[level]
    assert np.bincount(Y[idx]).tolist() == [per_class] * 10
    again, _ = nested_splits(Y, LV, 3, 1234)[level]
    assert np.array_equal(idx, again)                                   # deterministic


def test_subsets_nested():
    s5, s10, s25, s100 = (set(SPLITS[lv][0].tolist()) for lv in LV)
    assert s5 <= s10 <= s25 <= s100


@pytest.mark.parametrize("level", LV)
def test_folds_stratified_disjoint_cover(level):
    idx, f = SPLITS[level]
    assert sorted(set(f.tolist())) == [0, 1, 2]
    fc = np.stack([np.bincount(Y[idx[f == k]], minlength=10) for k in range(3)])
    assert (fc.max(0) - fc.min(0)).max() <= 1                          # per-class fold sizes differ by <= 1
    assert len(idx) == sum((f == k).sum() for k in range(3))


def test_100_matches_teacher_folds():
    """p100 must stay what the UB teachers were trained on: assign_folds over the full set."""
    idx, f = SPLITS[100]
    assert np.array_equal(idx, np.arange(len(Y)))
    assert np.array_equal(f, assign_folds(Y, idx, 3, 1234))


@pytest.mark.parametrize("level", (5, 10, 25))
def test_student_val_unseen_by_teacher(level):
    """Fold-k val of a level must not be in the fold-k UB teacher's training data."""
    top_idx, top_f = SPLITS[100]
    idx, f = SPLITS[level]
    for k in range(3):
        assert not np.isin(idx[f == k], top_idx[top_f != k]).any()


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
