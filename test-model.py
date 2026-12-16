
import torch
from src.model import MobileNetV3UNet


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # Kiểm tra kiến trúc trước, chưa cần tải pretrained weights.
    model = MobileNetV3UNet(pretrained=True).to(device)

    # Input giả lập: batch 2, RGB, 160x160.
    images = torch.randn(2, 3, 160, 160).to(device)
    masks = torch.rand(2, 1, 160, 160).to(device)

    # Forward.
    model.train()

    if device.type == "cuda":
        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
        ):
            logits = model(images)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, masks
            )
    else:
        logits = model(images)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, masks
        )

    print("Input shape:", images.shape)
    print("Output shape:", logits.shape)
    print("Loss:", loss.item())

    # Kiểm tra backward.
    loss.backward()

    print("Backward: OK")

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    assert logits.shape == masks.shape, (
        "Output shape không khớp với target!"
    )

    print("MODEL TEST PASSED")


if __name__ == "__main__":
    main()
