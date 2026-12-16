
import argparse
import time
import statistics

import numpy as np
import torch

from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from src.config import (
    BASE_CHANNELS,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

from src.model import UNet, MobileNetV3UNet


def percentile(values, p):
    """Calculate percentile of a list of measurements."""
    return float(np.percentile(np.asarray(values), p))


def load_model(checkpoint_path, device):
    """
    Load the correct architecture and weights
    based on checkpoint metadata.
    """
    ckpt = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    model_name = str(
        ckpt.get("model_name", "unet")
    ).lower()

    if "mobilenet" in model_name:
        print("Architecture: MobileNetV3UNet")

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

    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()

    return model, ckpt


def preprocess_image(image, size, normalize, mean, std):
    """
    Resize and convert PIL image into a model input tensor.
    Normalization must match the training configuration.
    """
    resized = TF.resize(
        image,
        [size, size],
        interpolation=InterpolationMode.BILINEAR,
    )

    tensor = TF.to_tensor(resized)

    if normalize:
        tensor = TF.normalize(
            tensor,
            mean=mean,
            std=std,
        )

    return tensor.unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark segmentation model latency"
    )

    parser.add_argument(
        "--checkpoint",
        default="checkpoints/best_unet.pt",
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=300,
        help="Number of model-only timing iterations",
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
        help="Number of model-only warm-up iterations",
    )

    parser.add_argument(
        "--image",
        default=None,
        help="Optional image path for end-to-end benchmark",
    )

    parser.add_argument(
        "--e2e-runs",
        type=int,
        default=50,
        help="Number of end-to-end timing iterations",
    )

    args = parser.parse_args()

    if args.runs <= 0:
        parser.error("--runs must be greater than 0")

    if args.warmup < 0:
        parser.error("--warmup cannot be negative")

    if args.e2e_runs <= 0:
        parser.error("--e2e-runs must be greater than 0")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # --------------------------------------------------
    # 1. Load model and checkpoint
    # --------------------------------------------------

    model, ckpt = load_model(
        args.checkpoint,
        device,
    )

    size = int(ckpt.get("image_size", 160))

    # Detect whether this model was trained with
    # ImageNet normalization.
    use_imagenet_norm = (
        "imagenet_mean" in ckpt
        and "imagenet_std" in ckpt
    )

    mean = ckpt.get(
        "imagenet_mean",
        IMAGENET_MEAN,
    )

    std = ckpt.get(
        "imagenet_std",
        IMAGENET_STD,
    )

    # --------------------------------------------------
    # 2. Configure inference memory format
    # --------------------------------------------------

    if device.type == "cuda":
        model = model.to(
            memory_format=torch.channels_last
        )

    # Random input is sufficient for measuring
    # model execution time.
    x = torch.rand(
        1, 3, size, size,
        device=device,
    )

    if device.type == "cuda":
        x = x.contiguous(
            memory_format=torch.channels_last
        )

    amp_enabled = device.type == "cuda"

    # --------------------------------------------------
    # 3. Model-only latency benchmark
    # --------------------------------------------------

    model_ms = []

    with torch.inference_mode():

        # Warm-up
        for _ in range(args.warmup):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=amp_enabled,
            ):
                _ = model(x)

        if device.type == "cuda":
            torch.cuda.synchronize()

        if device.type == "cuda":

            # CUDA events measure GPU execution time,
            # excluding most Python-side overhead.
            start_event = torch.cuda.Event(
                enable_timing=True
            )

            end_event = torch.cuda.Event(
                enable_timing=True
            )

            for _ in range(args.runs):

                start_event.record()

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    _ = model(x)

                end_event.record()
                end_event.synchronize()

                model_ms.append(
                    start_event.elapsed_time(end_event)
                )

        else:

            # CPU timing
            for _ in range(args.runs):
                t0 = time.perf_counter()

                _ = model(x)

                elapsed = (
                    time.perf_counter() - t0
                ) * 1000

                model_ms.append(elapsed)

    # --------------------------------------------------
    # 4. Print model-only results
    # --------------------------------------------------

    print("\n========== MODEL-ONLY BENCHMARK ==========")

    print(f"Device: {device}")
    print(f"Input: 1 x 3 x {size} x {size}")
    print(f"AMP FP16: {amp_enabled}")
    print(f"Memory format: {'channels_last' if device.type == 'cuda' else 'contiguous'}")
    print(f"Warm-up iterations: {args.warmup}")
    print(f"Measured iterations: {args.runs}")

    print(
        f"Model-only median: "
        f"{statistics.median(model_ms):.3f} ms"
    )

    print(
        f"Model-only p95: "
        f"{percentile(model_ms, 95):.3f} ms"
    )

    # --------------------------------------------------
    # 5. End-to-end latency benchmark
    # --------------------------------------------------

    if args.image:

        image = Image.open(
            args.image
        ).convert("RGB")

        def run_full_pipeline():
            """
            Pipeline:
            PIL image
            -> Resize
            -> ToTensor
            -> Normalize (if needed)
            -> Transfer to device
            -> Model inference
            -> Sigmoid + threshold
            -> Transfer binary mask to CPU
            """

            tensor = preprocess_image(
                image=image,
                size=size,
                normalize=use_imagenet_norm,
                mean=mean,
                std=std,
            )

            tensor = tensor.to(device)

            if device.type == "cuda":
                tensor = tensor.contiguous(
                    memory_format=torch.channels_last
                )

            with torch.inference_mode():
                with torch.autocast(
                    device_type=device.type,
                    dtype=torch.float16,
                    enabled=amp_enabled,
                ):
                    output = model(tensor)

                    mask = (
                        torch.sigmoid(output) >= 0.5
                    ).to(torch.uint8)

                # Moving output to CPU ensures
                # CUDA computation has completed.
                mask = mask.cpu()

            return mask

        # Warm-up full pipeline
        for _ in range(5):
            _ = run_full_pipeline()

        if device.type == "cuda":
            torch.cuda.synchronize()

        e2e_ms = []

        for _ in range(args.e2e_runs):

            if device.type == "cuda":
                torch.cuda.synchronize()

            t0 = time.perf_counter()

            _ = run_full_pipeline()

            if device.type == "cuda":
                torch.cuda.synchronize()

            elapsed = (
                time.perf_counter() - t0
            ) * 1000

            e2e_ms.append(elapsed)

        print("\n========== END-TO-END BENCHMARK ==========")

        print(f"Image: {args.image}")
        print(f"Image size: {size} x {size}")
        print(f"ImageNet normalization: {use_imagenet_norm}")
        print(f"Measured iterations: {args.e2e_runs}")

        print(
            f"End-to-end median: "
            f"{statistics.median(e2e_ms):.3f} ms"
        )

        print(
            f"End-to-end p95: "
            f"{percentile(e2e_ms, 95):.3f} ms"
        )

        print(
            "\nNote: End-to-end timing includes resize, "
            "tensor conversion, normalization, device transfer, "
            "inference and mask postprocessing."
        )

        print(
            "Image file reading and decoding are excluded."
        )


if __name__ == "__main__":
    main()

