from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.transforms import functional as F

from src.faster_rcnn import build_faster_rcnn
from src.voc import VOCDataset

# ----------------------------
# Config (LOCKED for baseline)
# ----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 2        # as per paper (ConvNet config)
LR = 1e-4             # AdamW baseline sanity
NUM_ITERS = 2         # ultra-short sanity on CPU
MAX_SAMPLES = 2      # subset size for quick check; 0 = use all

# ----------------------------
# Collate function (REQUIRED)
# ----------------------------
def collate_fn(batch):
    return tuple(zip(*batch))

# ----------------------------
# Dataset (VOC only)
# ----------------------------
voc_root = Path("data/VOC")

train_2007 = VOCDataset(voc_root, year="2007", image_set="trainval")
train_2012 = VOCDataset(voc_root, year="2012", image_set="trainval")

train_dataset = torch.utils.data.ConcatDataset([train_2007, train_2012])

def main() -> None:
    if MAX_SAMPLES and MAX_SAMPLES > 0:
        dataset_for_loader = torch.utils.data.Subset(
            train_dataset, range(min(MAX_SAMPLES, len(train_dataset)))
        )
    else:
        dataset_for_loader = train_dataset
    train_loader = DataLoader(
        dataset_for_loader,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,  # safer on macOS/Windows to avoid spawn issues
        collate_fn=collate_fn,
    )

    num_classes = 21  # 20 VOC classes + background
    model = build_faster_rcnn(num_classes)
    print("RPN type:", type(model.rpn))
    model.to(DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    print("Starting baseline sanity training...")

    iteration = 0
    for images, targets in train_loader:
        images = [F.to_tensor(img).to(DEVICE) for img in images]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        print("Loss keys:", loss_dict.keys())
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        iteration += 1

        # Always log each step for tiny sanity runs.
        print(f"Iter {iteration} | Total Loss: {losses.item():.4f}")

        if iteration >= NUM_ITERS:
            break

    print("Baseline sanity check completed successfully.")


if __name__ == "__main__":
    main()
