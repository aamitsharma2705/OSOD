import torch
import torch.nn as nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from src.rpn_with_object_focus import RPNWithObjectFocus



# -------------------------------------------------------
# ConvNet-small backbone (as used in the paper)
# -------------------------------------------------------
class ConvNetSmall(nn.Module):
    """
    ConvNet-small backbone as used in the paper
    Output: single feature map (C=256)
    """
    def __init__(self):
        super().__init__()

        self.body = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )

        self.out_channels = 256

    def forward(self, x):
        return self.body(x)


# -------------------------------------------------------
# Faster R-CNN with ConvNet-small backbone
# -------------------------------------------------------
def build_faster_rcnn(num_classes: int):
    backbone = ConvNetSmall()

    # Anchor generator (default Faster R-CNN settings)
    anchor_generator = AnchorGenerator(
        sizes=((32, 64, 128, 256, 512),),
        aspect_ratios=((0.5, 1.0, 2.0),)
    )

    roi_pooler = MultiScaleRoIAlign(
        featmap_names=["0"],
        output_size=7,
        sampling_ratio=2
    )

    model = FasterRCNN(
        backbone=backbone,
        num_classes=num_classes,
        rpn_anchor_generator=anchor_generator,
        box_roi_pool=roi_pooler,
    )

    # Replace RPN with Object Focus RPN
    # old_rpn = model.rpn

    model.rpn = RPNWithObjectFocus(model.rpn)
    return model
