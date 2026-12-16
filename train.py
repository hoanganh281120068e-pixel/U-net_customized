
import random
import numpy as np
import torch

from torch.utils.data import DataLoader

from src.config import (
    BATCH_SIZE,
    EPOCHS,
    WEIGHT_DECAY,
    NUM_WORKERS,
    PIN_MEMORY,
    USE_AMP,
    SEED,
    CHECKPOINT_DIR, 
    RUN_DIR,
    IMAGE_SIZE,
    ENCODER_LR,
    DECODER_LR,
    PRETRAINED,
    EXPERIMENT_NAME,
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


def main():
    seed_everything(SEED)

    torch.backends.cudnn.benchmark = True

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # --------------------------------------------------
    # 1. Dataset và DataLoader
    # --------------------------------------------------

    train_ds, val_ds = make_train_val_datasets()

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

    # --------------------------------------------------
    # 2. Khởi tạo model
    # --------------------------------------------------

    model = MobileNetV3UNet(
        pretrained=PRETRAINED
    ).to(device)

    if device.type == "cuda":
        model = model.to(
            memory_format=torch.channels_last
        )

    # --------------------------------------------------
    # 3. Optimizer: hai learning rate
    # --------------------------------------------------

    encoder_params = list(model.encoder.parameters())

    decoder_params = [
        p
        for name, p in model.named_parameters()
        if not name.startswith("encoder.")
    ]

    optimizer = torch.optim.AdamW(
        [
            {
                "params": encoder_params,
                "lr": ENCODER_LR,
            },
            {
                "params": decoder_params,
                "lr": DECODER_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )

    # --------------------------------------------------
    # 4. Loss, Scheduler và AMP
    # --------------------------------------------------

    criterion = BCEDiceLoss()

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(USE_AMP and device.type == "cuda"),
    )

    # --------------------------------------------------
    # 5. Checkpoint
    # --------------------------------------------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RUN_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        CHECKPOINT_DIR / f"best_{EXPERIMENT_NAME}.pt"
    )

    best_dice = -1.0

    print("\nExperiment:", EXPERIMENT_NAME)
    print("Pretrained:", PRETRAINED)
    print("Encoder LR:", ENCODER_LR)
    print("Decoder LR:", DECODER_LR)
    print("Checkpoint:", checkpoint_path)

    # --------------------------------------------------
    # 6. Training loop
    # --------------------------------------------------

    for epoch in range(1, EPOCHS + 1):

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

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {train_metrics['loss']:.4f}, "
            f"Dice: {train_metrics['dice']:.4f} | "
            f"Val loss: {val_metrics['loss']:.4f}, "
            f"Dice: {val_metrics['dice']:.4f}, "
            f"IoU: {val_metrics['iou']:.4f}"
        )

        if val_metrics["dice"] > best_dice:

            best_dice = val_metrics["dice"]

            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_name": "MobileNetV3UNet",
                    "image_size": IMAGE_SIZE,
                    "pretrained": PRETRAINED,
                    "encoder_lr": ENCODER_LR,
                    "decoder_lr": DECODER_LR,
                    "weight_decay": WEIGHT_DECAY,
                    "imagenet_mean": IMAGENET_MEAN,
                    "imagenet_std": IMAGENET_STD,
                    "best_val_dice": best_dice,
                    "epoch": epoch,
                },
                checkpoint_path,
            )

            print(
                f"Saved best checkpoint "
                f"(Val Dice={best_dice:.4f})"
            )

    print("\nTraining finished.")
    print(f"Best validation Dice: {best_dice:.4f}")


if __name__ == "__main__":
    main()
