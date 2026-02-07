import torch
import torch.nn as nn

from src.object_focus_loss import ObjectFocusLoss
from src.rpn_centerness_head import CenternessHead
from src.centerness_targets import compute_centerness_targets


class RPNWithObjectFocus(nn.Module):
    """
    Wrapper around torchvision RPN with Object Focus Loss
    -----------------------------------------------------
    Paper:
      - Section 3.4
      - Eq. (6), Eq. (7)

    IMPORTANT:
    - We do NOT subclass RegionProposalNetwork
    - We wrap an existing RPN instance
    """

    def __init__(self, base_rpn):
        super().__init__()
        self.rpn = base_rpn

        # 1×1 centerness head (Section 3.4)
        self.centerness_head = CenternessHead(
            self.rpn.head.conv[0].out_channels
        )

        # Object Focus Loss (Eq. 6–7)
        self.object_focus_loss = ObjectFocusLoss()
        print("Object Focus Loss active")

    def forward(self, images, features, targets=None):
        """
        Delegate proposal generation to base RPN,
        but replace objectness loss with Object Focus Loss.
        """
        # --- Call original RPN forward ---
        boxes, losses = self.rpn(images, features, targets)

        if self.training:
            # Extract standard RPN losses
            objectness_loss = losses.pop("loss_objectness")
            box_loss = losses.pop("loss_rpn_box_reg")

            # --- Centerness logits ---
            feature_map = list(features.values())[0]
            centerness_logits = self.centerness_head(feature_map).reshape(-1)

            # --- Centerness targets ---
            anchors = self.rpn.anchor_generator(images, list(features.values()))

            flat_anchors = torch.cat(anchors, dim=0)

            matched_gt_indices = self.rpn._cached_gt_indices
            gt_boxes = torch.cat([t["boxes"] for t in targets], dim=0)

            centerness_targets = compute_centerness_targets(
                flat_anchors,
                gt_boxes,
                matched_gt_indices,
            )

            # --- Object Focus Loss (Eq. 7) ---
            obj_focus_loss = self.object_focus_loss(
                objectness_loss,
                centerness_logits,
                centerness_targets,
            )

            losses = {
                "loss_rpn_object_focus": obj_focus_loss,
                "loss_rpn_box_reg": box_loss,
            }

        return boxes, losses
