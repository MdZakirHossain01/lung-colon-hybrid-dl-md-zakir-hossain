import pytest
import torch

from lung_colon_hybrid.transforms import augment, normalize, to_float

CFG = {
    "rotation_degrees": 25,
    "translation": 0.1,
    "zoom": 0.1,
    "shear_degrees": 8,
    "horizontal_flip": True,
    "vertical_flip": True,
    "brightness": 0.15,
    "contrast": 0.15,
}


def batch():
    return torch.randint(0, 256, (4, 32, 32, 3), dtype=torch.uint8)


def test_minmax_is_deterministic_and_bounded():
    raw = batch()
    out = normalize(to_float(raw), "minmax")
    assert out.shape == (4, 3, 32, 32) and out.min() >= 0 and out.max() <= 1
    assert torch.equal(out, normalize(to_float(raw), "minmax"))


def test_augmentation_is_seeded_and_leaves_input_untouched():
    x = to_float(batch())
    original = x.clone()
    a = augment(x, CFG, torch.Generator().manual_seed(3))
    b = augment(x, CFG, torch.Generator().manual_seed(3))
    assert torch.equal(a, b) and torch.equal(x, original) and not torch.allclose(a, x)


def test_identity_settings_change_nothing():
    off = {k: (False if "flip" in k else 0) for k in CFG}
    x = to_float(batch())
    assert torch.allclose(augment(x, off, torch.Generator()), x, atol=1e-4)


def test_zscore_needs_statistics():
    with pytest.raises(ValueError):
        normalize(to_float(batch()), "zscore")
