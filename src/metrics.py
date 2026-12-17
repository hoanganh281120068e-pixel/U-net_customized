import torch


@torch.no_grad()
def batch_dice_iou(logits, targets, threshold=0.5, eps=1e-7):
    probs = torch.sigmoid(logits)
    preds = probs >= threshold
    targets = targets >= 0.5

    dims = (1, 2, 3)
    intersection = (preds & targets).sum(dim=dims).float()
    pred_sum = preds.sum(dim=dims).float()
    target_sum = targets.sum(dim=dims).float()

    dice = (2 * intersection + eps) / (pred_sum + target_sum + eps)
    union = pred_sum + target_sum - intersection
    iou = (intersection + eps) / (union + eps)
    return dice.mean().item(), iou.mean().item()


@torch.no_grad()
def batch_pixel_accuracy(logits, targets, threshold=0.5):
    preds = torch.sigmoid(logits) >= threshold
    truth = targets >= 0.5
    return (preds == truth).float().mean().item()
