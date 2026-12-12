import math

import pytest
import torch


@pytest.fixture
def nms():
    return pytest.importorskip("torchvision").ops.nms


@pytest.mark.no_fallback
def test_nms_greedy_order_with_ties_and_a_noncontiguous_input(nms):
    # The middle box overlaps both neighbors, but only a kept box can suppress.
    boxes = torch.tensor([[0., 0., 2., 2.], [1., 0., 3., 2.], [2., 0., 4., 2.]])
    scores = torch.tensor([0.9, 0.9, 0.8])
    gpu_boxes = boxes.T.contiguous().to("webgpu").T

    kept = nms(gpu_boxes, scores.to("webgpu"), 0.25)

    assert kept.device.type == "webgpu"
    assert kept.dtype == torch.int64
    assert kept.cpu().tolist() == [0, 2]
    torch.testing.assert_close(kept.cpu(), nms(boxes, scores, 0.25))


@pytest.mark.no_fallback
def test_nms_strict_threshold_with_offset_boxes(nms):
    boxes = torch.tensor([[0., 0., 1., 1.], [0., 0., 2., 1.]])
    scores = torch.tensor([0.9, 0.8])
    padded = torch.cat((torch.zeros(1, 4), boxes)).to("webgpu")
    gpu_boxes = padded[1:]
    gpu_scores = scores.to("webgpu")

    at_threshold = nms(gpu_boxes, gpu_scores, 0.5)
    below_threshold = nms(gpu_boxes, gpu_scores, math.nextafter(0.5, 0.0))

    assert at_threshold.cpu().tolist() == [0, 1]
    assert below_threshold.cpu().tolist() == [0]


@pytest.mark.no_fallback
def test_nms_preserves_suppression_between_mask_passes(nms):
    # The duplicate at the end must stay suppressed across the scratch-buffer boundary.
    boxes = torch.tensor([[0., 0., 1., 1.]]).repeat(9000, 1)
    boxes[-2] = torch.tensor([2., 2., 3., 3.])
    scores = torch.linspace(1., 0., len(boxes))

    kept = nms(boxes.to("webgpu"), scores.to("webgpu"), 0.5)

    assert kept.cpu().tolist() == [0, len(boxes) - 2]
    torch.testing.assert_close(kept.cpu(), nms(boxes, scores, 0.5))


@pytest.mark.no_fallback
def test_nms_empty_input(nms):
    boxes = torch.empty((0, 4), device="webgpu")
    scores = torch.empty(0, device="webgpu")

    kept = nms(boxes, scores, 0.5)

    assert kept.shape == (0,)
    assert kept.dtype == torch.int64
    assert kept.device == boxes.device
