
import argparse
import numpy as np
import torch

from torch.utils.data import DataLoader

from src.config import (
    NUM_WORKERS,
    PIN_MEMORY,
    SEED,
)

from src.data import make_train_val_datasets
from src.model import MobileNetV3UNet


def calculate_metrics(probs, targets, threshold):
    """
    Calculate mean per-image Dice and IoU.

    probs:   [N, 1, H, W]
    targets: [N, 1, H, W]
    """

    preds = probs >= threshold
    targets = targets >= 0.5

    dims = (1, 2, 3)

    intersection = (
        (preds & targets).sum(dim=dims).float()
    )

    pred_sum = preds.sum(dim=dims).float()
    target_sum = targets.sum(dim=dims).float()

    eps = 1e-7

    dice = (
        2 * intersection + eps
    ) / (
        pred_sum + target_sum + eps
    )

    union = pred_sum + target_sum - intersection

    iou = (
        intersection + eps
    ) / (
        union + eps
    )

    return dice.mean().item(), iou.mean().item()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_mobilenetv3_unet.pt",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    torch.manual_seed(SEED)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # --------------------------------------------------
    # 1. Load checkpoint
    # --------------------------------------------------

    ckpt = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    model = MobileNetV3UNet(
        pretrained=False
    )

    model.load_state_dict(
        ckpt["model_state"]
    )

    model = model.to(device).eval()

    if device.type == "cuda":
        model = model.to(
            memory_format=torch.channels_last
        )

    print("Architecture: MobileNetV3UNet")
    print("Device:", device)
    print("Checkpoint:", args.checkpoint)

    # --------------------------------------------------
    # 2. Load validation dataset
    # --------------------------------------------------

    _, val_ds = make_train_val_datasets()

    loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            PIN_MEMORY and device.type == "cuda"
        ),
        persistent_workers=(
            NUM_WORKERS > 0
        ),
    )

    # --------------------------------------------------
    # 3. Collect predictions
    # --------------------------------------------------

    all_probs = []
    all_targets = []

    with torch.inference_mode():

        for images, masks in loader:

            images = images.to(
                device,
                non_blocking=True,
            )

            if device.type == "cuda":
                images = images.contiguous(
                    memory_format=torch.channels_last
                )

            masks = masks.to(
                device,
                non_blocking=True,
            )

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=(device.type == "cuda"),
            ):

                logits = model(images)

            probs = torch.sigmoid(logits.float())

            all_probs.append(
                probs.cpu()
            )

            all_targets.append(
                masks.cpu()
            )

    all_probs = torch.cat(all_probs, dim=0)
    all_targets = torch.cat(all_targets, dim=0)

    print("Validation samples:", len(all_probs))

    # --------------------------------------------------
    # 4. Threshold search
    # --------------------------------------------------

    thresholds = np.arange(
        0.30,
        0.701,
        0.025,
    )

    results = []

    print("\n========== THRESHOLD SEARCH ==========")

    print(
        f"{'Threshold':<12}"
        f"{'Dice':<12}"
        f"{'IoU':<12}"
    )

    for threshold in thresholds:

        dice, iou = calculate_metrics(
            all_probs,
            all_targets,
            float(threshold),
        )

        results.append(
            {
                "threshold": float(threshold),
                "dice": dice,
                "iou": iou,
            }
        )

        print(
            f"{threshold:<12.3f}"
            f"{dice:<12.4f}"
            f"{iou:<12.4f}"
        )

    # --------------------------------------------------
    # 5. Find best threshold
    # --------------------------------------------------

    best = max(
        results,
        key=lambda item: item["dice"],
    )

    baseline = min(
        results,
        key=lambda item: abs(
            item["threshold"] - 0.5
        ),
    )

    print("\n========== BEST RESULT ==========")

    print(
        f"Default threshold: "
        f"{baseline['threshold']:.3f}"
    )

    print(
        f"Default Dice: "
        f"{baseline['dice']:.4f}"
    )

    print(
        f"Best threshold: "
        f"{best['threshold']:.3f}"
    )

    print(
        f"Best Dice: "
        f"{best['dice']:.4f}"
    )

    print(
        f"Best IoU: "
        f"{best['iou']:.4f}"
    )

    print(
        f"Dice improvement: "
        f"{best['dice'] - baseline['dice']:+.4f}"
    )


if __name__ == "__main__":
    main()
