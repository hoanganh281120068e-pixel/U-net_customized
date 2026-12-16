
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import (
    IMAGE_SIZE,
    BATCH_SIZE,
    WEIGHT_DECAY,
    NUM_WORKERS,
    PIN_MEMORY,
    USE_AMP,
    SEED,
    CHECKPOINT_DIR,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

from src.data import make_train_val_datasets
from src.engine import run_epoch
from src.losses import BCEDiceLoss
from src.model import MobileNetV3UNet


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_checkpoint(
    model,
    output_path,
    source_checkpoint,
    source_epoch,
    epoch,
    best_dice,
    encoder_lr,
    decoder_lr,
):
    """Save the best fine-tuned model."""

    checkpoint = {
        "model_state": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "model_name": "MobileNetV3UNet",
        "image_size": IMAGE_SIZE,
        "pretrained": True,
        "encoder_lr": encoder_lr,
        "decoder_lr": decoder_lr,
        "weight_decay": WEIGHT_DECAY,
        "imagenet_mean": IMAGENET_MEAN,
        "imagenet_std": IMAGENET_STD,
        "best_val_dice": best_dice,
        "epoch": epoch,
        "source_epoch": source_epoch,
        "source_checkpoint": str(source_checkpoint),
        "fine_tuned": True,
        "threshold": 0.5,
    }

    torch.save(checkpoint, output_path)


def main():

    parser = argparse.ArgumentParser(
        description="Fine-tune MobileNetV3-U-Net from D224"
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_mobilenetv3_unet_224.pt",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="checkpoints/best_mobilenetv3_unet_224_ft.pt",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--encoder-lr",
        type=float,
        default=3e-5,
    )

    parser.add_argument(
        "--decoder-lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # 1. Seed và device
    # --------------------------------------------------

    seed_everything(SEED)

    torch.backends.cudnn.benchmark = True

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------
    # 2. Kiểm tra checkpoint và cấu hình
    # --------------------------------------------------

    source_path = Path(args.checkpoint)
    output_path = Path(args.output)

    if not source_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {source_path}"
        )

    if source_path.resolve() == output_path.resolve():
        raise ValueError(
            "Input checkpoint and output checkpoint must be different."
        )

    if output_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "Choose another output path or use --overwrite."
        )

    checkpoint = torch.load(
        source_path,
        map_location=device,
        weights_only=False,
    )

    if "model_state" not in checkpoint:
        raise KeyError("Checkpoint does not contain model_state.")

    checkpoint_size = int(
        checkpoint.get("image_size", -1)
    )

    if checkpoint_size != IMAGE_SIZE:
        raise ValueError(
            f"Image size mismatch: checkpoint={checkpoint_size}, "
            f"config={IMAGE_SIZE}. Set IMAGE_SIZE correctly."
        )

    if tuple(checkpoint.get("imagenet_mean", ())) != tuple(IMAGENET_MEAN):
        raise ValueError("ImageNet mean does not match the checkpoint.")

    if tuple(checkpoint.get("imagenet_std", ())) != tuple(IMAGENET_STD):
        raise ValueError("ImageNet std does not match the checkpoint.")

    print("\n========== D4 FINE-TUNING ==========")
    print("Source checkpoint:", source_path)
    print("Source epoch:", checkpoint.get("epoch"))
    print("Recorded Dice:", checkpoint.get("best_val_dice"))
    print("Image size:", IMAGE_SIZE)

    # --------------------------------------------------
    # 3. Dataset và DataLoader
    # --------------------------------------------------

    train_ds, val_ds = make_train_val_datasets()

    sample_image, sample_mask = val_ds[0]

    if sample_image.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Unexpected image shape: {sample_image.shape}"
        )

    if sample_mask.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(
            f"Unexpected mask shape: {sample_mask.shape}"
        )

    common = dict(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        pin_memory=(PIN_MEMORY and device.type == "cuda"),
        persistent_workers=(NUM_WORKERS > 0),
    )

    train_loader = DataLoader(
        train_ds,
        shuffle=True,
        drop_last=False,
        **common,
    )

    val_loader = DataLoader(
        val_ds,
        shuffle=False,
        drop_last=False,
        **common,
    )

    print("Train samples:", len(train_ds))
    print("Validation samples:", len(val_ds))

    # --------------------------------------------------
    # 4. Load D224 model
    # --------------------------------------------------

    model = MobileNetV3UNet(
        pretrained=False
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state"]
    )

    if device.type == "cuda":
        model = model.to(
            memory_format=torch.channels_last
        )

    print("\nD224 checkpoint loaded successfully.")

    # --------------------------------------------------
    # 5. Loss và baseline validation
    # --------------------------------------------------

    criterion = BCEDiceLoss()

    baseline_metrics = run_epoch(
        model,
        val_loader,
        criterion,
        None,
        device,
        train=False,
        use_amp=USE_AMP,
    )

    best_dice = baseline_metrics["dice"]
    best_epoch = 0

    print("\n========== BASELINE ==========")
    print(
        f"Recorded checkpoint Dice: "
        f"{checkpoint.get('best_val_dice', -1):.4f}"
    )
    print(
        f"Re-evaluated Val Dice: "
        f"{baseline_metrics['dice']:.4f}"
    )
    print(
        f"Re-evaluated Val IoU: "
        f"{baseline_metrics['iou']:.4f}"
    )

    # --------------------------------------------------
    # 6. Optimizer với hai learning rate
    # --------------------------------------------------

    encoder_params = list(
        model.encoder.parameters()
    )

    decoder_params = [
        p
        for name, p in model.named_parameters()
        if not name.startswith("encoder.")
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_params,
                "lr": args.encoder_lr,
            },
            {
                "params": decoder_params,
                "lr": args.decoder_lr,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------
    # 7. Scheduler và AMP
    # --------------------------------------------------

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=[1e-6, 1e-5],
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(USE_AMP and device.type == "cuda"),
    )

    # --------------------------------------------------
    # 8. Save baseline trước khi fine-tune
    # --------------------------------------------------

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_patience_dice = best_dice
    epochs_without_improvement = 0

    save_checkpoint(
        model=model,
        output_path=output_path,
        source_checkpoint=source_path,
        source_epoch=checkpoint.get("epoch", -1),
        epoch=0,
        best_dice=best_dice,
        encoder_lr=args.encoder_lr,
        decoder_lr=args.decoder_lr,
    )

    print("\nInitial D224 weights saved as D4 baseline.")
    print("Output:", output_path)

    # --------------------------------------------------
    # 9. Fine-tuning loop
    # --------------------------------------------------

    print("\n========== TRAINING ==========")
    print("Maximum epochs:", args.epochs)
    print("Early stopping patience:", args.patience)
    print("Encoder LR:", args.encoder_lr)
    print("Decoder LR:", args.decoder_lr)

    for epoch in range(1, args.epochs + 1):

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler=scaler,
            train=True,
            use_amp=USE_AMP,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            None,
            device,
            train=False,
            use_amp=USE_AMP,
        )

        scheduler.step(val_metrics["dice"])

        current_dice = val_metrics["dice"]

        # Save any new best checkpoint.
        if current_dice > best_dice:

            best_dice = current_dice
            best_epoch = epoch

            save_checkpoint(
                model=model,
                output_path=output_path,
                source_checkpoint=source_path,
                source_epoch=checkpoint.get("epoch", -1),
                epoch=epoch,
                best_dice=best_dice,
                encoder_lr=args.encoder_lr,
                decoder_lr=args.decoder_lr,
            )

            print(
                f"Saved new best checkpoint: "
                f"Val Dice={best_dice:.4f}"
            )

        # Early stopping uses a minimum meaningful improvement.
        if current_dice > best_patience_dice + args.min_delta:

            best_patience_dice = current_dice
            epochs_without_improvement = 0

        else:
            epochs_without_improvement += 1

        encoder_lr_now = optimizer.param_groups[0]["lr"]
        decoder_lr_now = optimizer.param_groups[1]["lr"]

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train loss: {train_metrics['loss']:.4f}, "
            f"Dice: {train_metrics['dice']:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f}, "
            f"Dice: {val_metrics['dice']:.4f}, "
            f"IoU: {val_metrics['iou']:.4f} | "
            f"LR encoder: {encoder_lr_now:.2e}, "
            f"decoder: {decoder_lr_now:.2e}"
        )

        if epochs_without_improvement >= args.patience:

            print(
                f"\nEarly stopping at epoch {epoch}. "
                f"No significant improvement for "
                f"{args.patience} epochs."
            )

            break

    # --------------------------------------------------
    # 10. Final report
    # --------------------------------------------------

    print("\n========== FINE-TUNING FINISHED ==========")
    print(f"Best Val Dice: {best_dice:.4f}")
    print(f"Best fine-tuning epoch: {best_epoch}")
    print("Saved checkpoint:", output_path)

    print(
        "\nNote: If fine-tuning did not improve the baseline, "
        "the output checkpoint still contains the original D224 weights."
    )


if __name__ == "__main__":
    main()
