import torch
import torch.nn as nn


class CenternessHead(nn.Module):
    """
    Centerness prediction head
    --------------------------
    Paper: Section 3.4
    Single 1x1 convolution added after RPN
    """

    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1, stride=1)

    def forward(self, features):
        """
        Parameters
        ----------
        features : Tensor
            RPN feature map (B, C, H, W)

        Returns
        -------
        Tensor
            Centerness logits (B, H*W)
        """
        x = self.conv(features)
        return x.flatten(start_dim=1)
