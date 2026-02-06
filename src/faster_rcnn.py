import torchvision
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone

def build_faster_rcnn(num_classes):
    backbone = resnet_fpn_backbone(
        backbone_name="resnet50",
        weights=None
    )

    model = FasterRCNN(
        backbone=backbone,
        num_classes=num_classes
    )

    return model
