import torch
from tqdm import tqdm
from .metrics import batch_dice_iou, batch_pixel_accuracy


def run_epoch(model, loader, criterion, optimizer, device, scaler=None, train=True, use_amp=True):
    model.train(train)
    total_loss = 0.0
    dice_sum = 0.0
    iou_sum = 0.0
    acc_sum = 0.0
    count = 0

    context = torch.enable_grad if train else torch.no_grad
    with context():
        pbar = tqdm(loader, leave=False)
        for images, masks in pbar:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if train:
                optimizer.zero_grad(set_to_none=True)

            amp_enabled = use_amp and device.type == "cuda"
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(images)
                loss = criterion(logits, masks)

            if train:
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            b = images.size(0)
            d, i = batch_dice_iou(logits.detach(), masks)
            a = batch_pixel_accuracy(logits.detach(), masks)
            total_loss += loss.item() * b
            dice_sum += d * b
            iou_sum += i * b
            acc_sum += a * b
            count += b
            pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{d:.4f}")

    return {
        "loss": total_loss / max(count, 1),
        "dice": dice_sum / max(count, 1),
        "iou": iou_sum / max(count, 1),
        "pixel_accuracy": acc_sum / max(count, 1),
    }
