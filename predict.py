
import argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from src.model import UNet
from src.model import MobileNetV3UNet


def load_model(ckpt, device):
    model_name = ckpt.get("model_name", "unet")

    if model_name == "MobileNetV3UNet":
        model = MobileNetV3UNet(
            in_channels=3,
            out_channels=1,
            pretrained=False,
        )
        normalize = True

    elif model_name in ("UNet", "unet"):
        model = UNet(
            base=ckpt.get("base_channels", 16)
        )
        normalize = False

    else:
        raise ValueError(f"Unsupported model: {model_name}")

    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()

    return model, normalize


def preprocess(image, size, normalize):
    resized = TF.resize(
        image,
        [size, size],
        interpolation=InterpolationMode.BILINEAR,
    )

    x = TF.to_tensor(resized)

    if normalize:
        x = TF.normalize(
            x,
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        )

    return x.unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(
        description="U-Net image segmentation prediction"
    )
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="prediction.png")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    ckpt = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=False,
    )

    model, normalize = load_model(ckpt, device)

    size = ckpt.get("image_size", 160)

    image = Image.open(args.image).convert("RGB")
    original_size = image.size

    x = preprocess(image, size, normalize).to(device)

    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = model(x)
            prob = torch.sigmoid(logits)

    mask = (
        prob[0, 0] >= args.threshold
    ).float().cpu().numpy()

    mask_img = Image.fromarray(
        (mask * 255).astype(np.uint8)
    )

    mask_img = mask_img.resize(
        original_size,
        resample=Image.Resampling.NEAREST,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    mask_img.save(output_path)

    print(f"Model: {ckpt.get('model_name', 'UNet')}")
    print(f"Input size: {size}x{size}")
    print(f"Normalization: ImageNet = {normalize}")
    print(f"Threshold: {args.threshold}")
    print(f"Saved mask: {output_path}")


if __name__ == "__main__":
    main()

