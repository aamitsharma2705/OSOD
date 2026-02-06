"""
Entrypoint scaffold for OSOD (Open-Set Object Detection).

Targets (per spec):
- Faster R-CNN backbone/head only.
- Implement modules matching Sections 3.2, 3.3, 3.4.
- Losses: Eq. (2), (5), (7), (8).
- CLIP: text encoder only (frozen), class names only, 1024-D.
- Splits: VOC–COCO T1 and T2.
- Eval: paper metrics + entropy threshold = 0.85.
"""


def main() -> None:
    # TODO: wire up data loading for VOC–COCO T1/T2 splits.
    # TODO: build Faster R-CNN with CLIP text encoder branch (frozen).
    # TODO: implement losses Eq. (2), (5), (7), (8) and evaluation with entropy threshold 0.85.
    print("OSOD scaffold ready. Implement model/data/training per spec.")


if __name__ == "__main__":
    main()
