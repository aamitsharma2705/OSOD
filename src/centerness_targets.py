import torch


def compute_centerness_targets(
    proposals: torch.Tensor,
    gt_boxes: torch.Tensor,
    matched_gt_indices: torch.Tensor,
) -> torch.Tensor:
    """
    Compute centerness targets for Object Focus Loss
    ------------------------------------------------
    Paper: Section 3.4
    Inspired by: FCOS [20], OpenSet RCNN [29]
    Used in: Eq. (6), Eq. (7)

    Parameters
    ----------
    proposals : Tensor
        Proposal boxes (N, 4) in (x1, y1, x2, y2)

    gt_boxes : Tensor
        Ground-truth boxes (M, 4) in (x1, y1, x2, y2)

    matched_gt_indices : Tensor
        Index of matched GT for each proposal (N,)
        (-1 indicates background / no match)

    Returns
    -------
    Tensor
        Centerness targets (N,)
    """

    device = proposals.device
    N = proposals.size(0)

    centerness = torch.zeros(N, device=device)

    # Only compute for foreground proposals
    fg_mask = matched_gt_indices >= 0
    if fg_mask.sum() == 0:
        return centerness

    # Select foreground proposals and GTs
    fg_proposals = proposals[fg_mask]
    fg_gt = gt_boxes[matched_gt_indices[fg_mask]]

    # Proposal centers
    px = (fg_proposals[:, 0] + fg_proposals[:, 2]) / 2.0
    py = (fg_proposals[:, 1] + fg_proposals[:, 3]) / 2.0

    # Distances to GT edges
    l = px - fg_gt[:, 0]
    r = fg_gt[:, 2] - px
    t = py - fg_gt[:, 1]
    b = fg_gt[:, 3] - py

    # Avoid invalid boxes
    eps = 1e-6
    l = torch.clamp(l, min=eps)
    r = torch.clamp(r, min=eps)
    t = torch.clamp(t, min=eps)
    b = torch.clamp(b, min=eps)

    # FCOS-style centerness (paper-inspired)
    centerness_fg = torch.sqrt(
        (torch.min(l, r) / torch.max(l, r)) *
        (torch.min(t, b) / torch.max(t, b))
    )

    centerness[fg_mask] = centerness_fg
    return centerness


if __name__ == "__main__":
    proposals = torch.tensor([
        [10., 10., 50., 50.],
        [20., 20., 40., 40.],
    ])

    gt_boxes = torch.tensor([
        [10., 10., 50., 50.],
    ])

    matched_gt_indices = torch.tensor([0, 0])

    targets = compute_centerness_targets(
        proposals, gt_boxes, matched_gt_indices
    )

    print("Centerness targets:", targets)
