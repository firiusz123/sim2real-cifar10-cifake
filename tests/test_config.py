import pytest

from s2r.config import from_dict, load_config, to_dict


def test_student_config_with_overrides():
    c = load_config("configs/s.yaml", ["backbone=resnet18", "level=40", "fold=2", "tau=0.7", "teacher_run=runs/x"])
    assert (c.variant, c.synth, c.backbone, c.level, c.fold, c.seed, c.tau, c.class_cap, c.loss) == \
        ("S", True, "resnet18", 40, 2, 2, 0.7, True, "ce")
    assert c.total_steps == 20000 and c.name() == "resnet18_p40_S_t70_f2"
    c = load_config("configs/s.yaml", ["level=20", "fold=1", "teacher_run=runs/cnn_p20_V1_f1",
                                       "run_name=cnn_p20_S_t00_f1_T20"])   # leakage control (run_control.py)
    assert c.name() == "cnn_p20_S_t00_f1_T20" and c.run_dir().name == c.name()
    r = load_config("configs/v1.yaml", ["level=60", "fold=1"])
    assert r.name() == "cnn_p60_V1_f1" and not r.synth


def test_bad_key_missing_teacher_and_level0():
    with pytest.raises(KeyError):
        load_config("configs/base.yaml", ["nope=1"])
    with pytest.raises(AssertionError):
        load_config("configs/s.yaml")                                   # student without teacher
    with pytest.raises(AssertionError):
        load_config("configs/v1.yaml", ["level=0"])                     # 0 % real needs FAKE data
    with pytest.raises(AssertionError):
        load_config("configs/v1.yaml", ["level=5"])                     # old level


def test_legacy_run_config_loads():
    """Teacher checkpoints were saved before rev. 4 (synth_ratio, no synth)."""
    d = to_dict(load_config("configs/ub.yaml"))
    d.pop("synth")
    d["synth_ratio"] = 0
    c = from_dict(d)
    assert c.variant == "UB" and not c.synth and c.name() == "cnn_p100_UB_f0"
