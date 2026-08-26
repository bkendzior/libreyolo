from __future__ import annotations

import torch
from types import SimpleNamespace

import pytest

from libreyolo.models.rfdetr.model import LibreRFDETR

pytestmark = pytest.mark.unit


def test_postprocess_excludes_background_channel_for_detect_task():
    """class_embed always emits one extra background/no-object channel
    (RF-DETR class_embed has (num_classes + 1) outputs), and _postprocess only
    stripped it for pose tasks. Every other task read topk over the raw,
    unstripped logits, so a query whose background-channel score won top-k
    surfaced as a real "detection" one class index past every class the model
    declares. With one real class, that phantom channel is index 1: exactly
    the class_id an undertrained model's noisy queries land on.
    """
    # (1, 4, 2) logits: [real-class, background] per query. Query 1's
    # background logit (8.0) dominates its real-class logit (-8.0); query 3's
    # background logit (1.5) also edges out its real-class logit (1.0).
    pred_logits = torch.tensor(
        [[[8.0, -8.0], [-8.0, 8.0], [-3.0, -3.0], [1.0, 1.5]]]
    )
    pred_boxes = torch.tensor(
        [
            [
                [0.2, 0.2, 0.1, 0.1],
                [0.5, 0.5, 0.1, 0.1],
                [0.7, 0.7, 0.1, 0.1],
                [0.9, 0.9, 0.05, 0.05],
            ]
        ]
    )
    output = {"pred_logits": pred_logits, "pred_boxes": pred_boxes}
    fake_self = SimpleNamespace(_is_pose=False, nb_classes=1, model=None, device="cpu")

    result = LibreRFDETR._postprocess(
        fake_self, output, conf_thres=0.5, iou_thres=0.5, original_size=(64, 64)
    )

    assert result["num_detections"] > 0
    assert all(cls == 0 for cls in result["classes"]), (
        f"background channel (index 1) leaked through as a real detection: {result['classes']}"
    )


def test_postprocess_still_strips_background_channel_for_pose_task():
    """Regression guard: pose already relied on this stripping before the fix
    (the condition used to be `self._is_pose and ...`), so it must keep working
    identically now that the guard also covers detect/obb/segment."""
    pred_logits = torch.tensor([[[8.0, -8.0], [-8.0, 8.0]]])
    pred_boxes = torch.tensor([[[0.2, 0.2, 0.1, 0.1], [0.5, 0.5, 0.1, 0.1]]])
    output = {"pred_logits": pred_logits, "pred_boxes": pred_boxes}
    fake_self = SimpleNamespace(_is_pose=True, nb_classes=1, model=None, device="cpu")

    result = LibreRFDETR._postprocess(
        fake_self, output, conf_thres=0.5, iou_thres=0.5, original_size=(64, 64)
    )

    assert all(cls == 0 for cls in result["classes"])
