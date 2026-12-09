import pytest

from s2r.config import load_config


def test_load_variant_with_overrides():
    c = load_config("configs/v3.yaml", ["backbone=resnet18", "level=10", "fold=2", "teacher_run=runs/x"])
    assert (c.variant, c.backbone, c.level, c.fold, c.seed, c.tau) == ("V3", "resnet18", 10, 2, 2, 0.9)
    assert c.total_steps == 6000 and c.name() == "resnet18_p10_V3_f2"


def test_bad_key_and_missing_teacher():
    with pytest.raises(KeyError):
        load_config("configs/base.yaml", ["nope=1"])
    with pytest.raises(AssertionError):
        load_config("configs/v2.yaml")    # synthetic run without teacher
