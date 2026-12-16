
import argparse
import torch
from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    NUM_WORKERS,
    PIN_MEMORY,
    BASE_CHANNELS,
)

from src.data import make_test_dataset
from src.model import UNet, MobileNetV3UNet
from src.engine import run_epoch
from src.losses import BCEDiceLoss


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate a segmentation model on the official test split"
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_unet.pt",
        help="Path to model checkpoint",
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # 1. Load checkpoint
    ckpt = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=False,
    )

    # 2. Identify architecture and preprocessing
    model_name = str(
        ckpt.get("model_name", "unet")
    ).lower()

    use_imagenet_norm = (
        "imagenet_mean" in ckpt
        and "imagenet_std" in ckpt
    )

    if "mobilenet" in model_name:
        print("Architecture: MobileNetV3UNet")

        # Checkpoint already contains pretrained encoder weights.
        # No need to download pretrained weights again.
        model = MobileNetV3UNet(
            pretrained=False
        )

    else:
        print("Architecture: UNet")

        model = UNet(
            base=ckpt.get(
                "base_channels",
                BASE_CHANNELS,
            )
        )

    # 3. Restore trained parameters
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()

    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"ImageNet normalization: {use_imagenet_norm}")

    # 4. Create test dataset with matching preprocessing
    ds = make_test_dataset(
        normalize=use_imagenet_norm
    )

    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            PIN_MEMORY and device.type == "cuda"
        ),
        persistent_workers=(
            NUM_WORKERS > 0
        ),
    )

    # 5. Evaluate
    metrics = run_epoch(
        model,
        loader,
        BCEDiceLoss(),
        None,
        device,
        train=False,
        use_amp=True,
    )

    print("\nOfficial test split:")

    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
