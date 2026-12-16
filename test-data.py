
import torch
from src.data import make_train_val_datasets, make_test_dataset


def inspect_dataset(name, dataset):
    image, mask = dataset[0]

    print(f"\n--- {name} ---")
    print("Image shape:", image.shape)
    print("Mask shape:", mask.shape)
    print("Image min:", image.min().item())
    print("Image max:", image.max().item())
    print("Image mean:", image.mean().item())
    print("Mask unique:", torch.unique(mask).tolist())

    assert image.shape == (3, 160, 160)
    assert mask.shape == (1, 160, 160)
    assert torch.isfinite(image).all()
    assert set(torch.unique(mask).tolist()).issubset({0.0, 1.0})


def main():
    train_dataset, val_dataset = make_train_val_datasets()
    test_dataset = make_test_dataset()

    inspect_dataset("Train", train_dataset)
    inspect_dataset("Validation", val_dataset)
    inspect_dataset("Test", test_dataset)

    print("\nDATA TEST PASSED")


if __name__ == "__main__":
    main()
