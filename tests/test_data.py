import numpy as np
import pytest
from PIL import Image

from s2r.data import corruptions as C
from s2r.data.cifake import assert_not_real, list_fake
from s2r.data.jpeg import estimate_quality, reencode
from s2r.config import LEVELS
from s2r.data.splits import assign_folds, load_train_val, make_all, nested_splits, split_test_halves

Y = np.repeat(np.arange(10), 5000)          # CIFAR-10 train label layout
YT = np.repeat(np.arange(10), 1000)
LV = LEVELS                                  # 0, 20, ..., 100
SPLITS = nested_splits(Y, LV, 3, 1234)


@pytest.mark.parametrize("level,per_class", [(0, 0), (20, 1000), (40, 2000), (60, 3000), (80, 4000), (100, 5000)])
def test_level_subset_stratified(level, per_class):
    idx, _ = SPLITS[level]
    assert np.bincount(Y[idx], minlength=10).tolist() == [per_class] * 10
    again, _ = nested_splits(Y, LV, 3, 1234)[level]
    assert np.array_equal(idx, again)                                   # deterministic


def test_subsets_nested():
    sets = [set(SPLITS[lv][0].tolist()) for lv in LV]
    assert all(a <= b for a, b in zip(sets, sets[1:]))


@pytest.mark.parametrize("level", [lv for lv in LV if lv > 0])
def test_folds_stratified_disjoint_cover(level):
    idx, f = SPLITS[level]
    assert sorted(set(f.tolist())) == [0, 1, 2]
    fc = np.stack([np.bincount(Y[idx[f == k]], minlength=10) for k in range(3)])
    assert (fc.max(0) - fc.min(0)).max() <= 1                          # per-class fold sizes differ by <= 1
    assert len(idx) == sum((f == k).sum() for k in range(3))


def test_100_matches_teacher_folds():
    """p100 must stay what the UB teachers were trained on: assign_folds over the full set,
    whatever other levels are in the design."""
    idx, f = SPLITS[100]
    assert np.array_equal(idx, np.arange(len(Y)))
    assert np.array_equal(f, assign_folds(Y, idx, 3, 1234))
    old_idx, old_f = nested_splits(Y, (5, 10, 25, 100), 3, 1234)[100]
    assert np.array_equal(idx, old_idx) and np.array_equal(f, old_f)


@pytest.mark.parametrize("level", LV)
def test_student_train_val(tmp_path, level):
    """Student val = fold-k val of p100 (the fold-k teacher never trained on it); never in the student's train;
    student train = fold-k train part of its level, so it lies inside the teacher's train."""
    make_all(Y, YT, tmp_path, LV, 3, 1234)
    top_idx, top_f = SPLITS[100]
    for k in range(3):
        tr, va = load_train_val(tmp_path, level, k)
        assert np.array_equal(np.sort(va), np.sort(top_idx[top_f == k]))
        assert not np.isin(tr, va).any()
        assert np.isin(tr, top_idx[top_f != k]).all()
        assert len(tr) == (0 if level == 0 else len(SPLITS[level][0]) - (SPLITS[level][1] == k).sum())


@pytest.mark.parametrize("level", [lv for lv in LV if 0 < lv < 100])
def test_control_teacher_is_student_real_set(tmp_path, level):
    """Leakage control: teacher = V1 at the student's level, same fold -> it trained on exactly the student's real
    images, and never on the student's val."""
    make_all(Y, YT, tmp_path, LV, 3, 1234)
    for k in range(3):
        t_tr, t_va = load_train_val(tmp_path, level, k)
        s_tr, s_va = load_train_val(tmp_path, level, k)
        assert np.array_equal(t_tr, s_tr) and np.array_equal(t_va, s_va)
        assert not np.isin(t_tr, s_va).any()


def test_make_all_removes_old_levels(tmp_path):
    (tmp_path / "p5.json").write_text("{}")
    make_all(Y, YT, tmp_path, LV, 3, 1234)
    assert sorted(p.name for p in tmp_path.glob("p*.json")) == sorted(f"p{lv}.json" for lv in LV)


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
