import torch
import torch.nn as nn


class ObjectFocusLoss(nn.Module):
    """
    Object Focus Loss
    -----------------
    Paper: Open-Set Object Detection by Aligning Known Class Representations
    Section: 3.4
    Eq. (6): Centerness Loss
    Eq. (7): Object Focus Loss

    L_C          = |C_logits - C_targets|_1
    L_Obj-Focus  = sqrt(L_C * L_Obj)
    """

    def __init__(self):
        super().__init__()
        # Eq. (6): L1 loss for centerness
        self.l1_loss = nn.L1Loss(reduction="mean")

    def forward(
        self,
        objectness_loss: torch.Tensor,
        centerness_logits: torch.Tensor,
        centerness_targets: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        objectness_loss : torch.Tensor
            Standard RPN objectness loss (L_Obj)
            Scalar tensor (already computed by RPN)

        centerness_logits : torch.Tensor
            Predicted centerness logits from 1x1 conv
            Shape: (N,)

        centerness_targets : torch.Tensor
            Centerness targets
            Shape: (N,)

        Returns
        -------
        torch.Tensor
            Object Focus Loss (L_Obj-Focus), Eq. (7)
        """

        # -------------------------
        # Eq. (6): Centerness loss
        # -------------------------
        L_C = self.l1_loss(centerness_logits, centerness_targets)

        # -------------------------
        # Eq. (7): Object Focus loss
        # -------------------------
        # NOTE:
        # - Exact geometric mean
        # - No epsilon added
        # - No weighting
        L_obj_focus = torch.sqrt(L_C * objectness_loss)

        return L_obj_focus



if __name__ == "__main__":
    # Dummy values for sanity check
    objectness_loss = torch.tensor(1.5)
    centerness_logits = torch.tensor([0.6, 0.7, 0.9])
    centerness_targets = torch.tensor([0.5, 0.8, 1.0])

    loss_fn = ObjectFocusLoss()
    loss = loss_fn(objectness_loss, centerness_logits, centerness_targets)

    print("Object Focus Loss:", loss.item())
