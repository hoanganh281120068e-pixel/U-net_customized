import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Subset
from torchvision.datasets import OxfordIIITPet
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from .config import DATA_DIR, IMAGE_SIZE, SEED, VAL_RATIO, IMAGENET_MEAN, IMAGENET_STD

class PetSegmentationDataset(Dataset):
    def __init__(
        self,
        split="trainval",
        train_mode=False,
        normalize=True,
    ):
        self.base = OxfordIIITPet(
            root=str(DATA_DIR),
            split=split,
            target_types="segmentation",
            download=True,
        )
        self.normalize = normalize
        self.train_mode = train_mode

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, trimap = self.base[index]

        image = image.convert("RGB")
        trimap = trimap.convert("L")

        # 1. Random horizontal flip
        if self.train_mode and random.random() < 0.5:
            image = TF.hflip(image)
            trimap = TF.hflip(trimap)

        # 2. Random rotation
        if self.train_mode and random.random() < 0.5:
            angle = random.uniform(-10, 10)

            image = TF.rotate(
                image,
                angle,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )

            trimap = TF.rotate(
                trimap,
                angle,
                interpolation=InterpolationMode.NEAREST,
                fill=2,
            )

        # 3. Resize
        image = TF.resize(
            image,
            [IMAGE_SIZE, IMAGE_SIZE],
            interpolation=InterpolationMode.BILINEAR,
        )

        trimap = TF.resize(
            trimap,
            [IMAGE_SIZE, IMAGE_SIZE],
            interpolation=InterpolationMode.NEAREST,
        )

        # 4. Color augmentation - image only
        if self.train_mode:
            image = TF.adjust_brightness(
                image,
                random.uniform(0.85, 1.15),
            )
            image = TF.adjust_contrast(
                image,
                random.uniform(0.85, 1.15),
            )
            image = TF.adjust_saturation(
                image,
                random.uniform(0.9, 1.1),
            )

        # 5. Convert image to tensor
        x = TF.to_tensor(image)
        if self.normalize:
            x = TF.normalize(
                x,
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            )

        # 6. Convert Oxford trimap to binary mask
        mask_np = np.array(trimap, dtype=np.uint8)

        y = torch.from_numpy(
            (mask_np == 1).astype(np.float32)
        ).unsqueeze(0)

        return x, y


def make_train_val_datasets():
    full_train = PetSegmentationDataset("trainval", train_mode=True)
    n = len(full_train)
    indices = list(range(n))
    generator = torch.Generator().manual_seed(SEED)
    perm = torch.randperm(n, generator=generator).tolist()
    val_n = max(1, int(n * VAL_RATIO))
    val_indices = perm[:val_n]
    train_indices = perm[val_n:]

    # Separate dataset objects ensure validation has no random augmentation.
    val_full = PetSegmentationDataset("trainval", train_mode=False)
    return Subset(full_train, train_indices), Subset(val_full, val_indices)


def make_test_dataset(normalize=True):
    return PetSegmentationDataset(
        "test",
        train_mode=False,
        normalize=normalize,
    )
