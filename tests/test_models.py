import pytest
import torch

from lung_colon_hybrid.explain import grad_cam
from lung_colon_hybrid.models import BASELINES, DualCNN, build_baseline


def test_dual_cnn_outputs_five_logits_and_branch_maps():
    model = DualCNN()
    x = torch.rand(2, 3, 224, 224)
    assert model(x).shape == (2, 5)
    maps = model.feature_maps(x)
    assert maps["3x3"].shape == maps["5x5"].shape == (2, 128, 28, 28)
    assert model.embed(x).shape == (2, 256)


@pytest.mark.parametrize("branches,width", [("a", 128), ("b", 128)])
def test_single_branch_ablations(branches, width):
    model = DualCNN(branches=branches)
    assert model.embed(torch.rand(1, 3, 64, 64)).shape == (1, width)


def test_two_class_output_is_rejected():
    with pytest.raises(ValueError, match="five-class"):
        DualCNN(num_classes=2)


@pytest.mark.parametrize("name", BASELINES)
def test_baseline_forward(name):
    model = build_baseline(name, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.rand(1, 3, 224, 224)).shape == (1, 5)


def test_grad_cam_maps_are_normalised():
    heat, target = grad_cam(DualCNN(), torch.rand(1, 3, 64, 64))
    assert set(heat) == {"3x3", "5x5"} and 0 <= target < 5
    for cam in heat.values():
        assert cam.shape == (64, 64) and cam.min() >= 0 and cam.max() <= 1
