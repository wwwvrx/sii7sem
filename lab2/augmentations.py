from typing import Tuple, Callable
import torchvision.transforms as transforms


CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def get_baseline_transforms() -> Tuple[Callable, Callable]:
    train_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD)
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD)
    ])
    return train_tf, test_tf


def get_standard_augmented_transforms() -> Tuple[Callable, Callable]:
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=12),
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD)
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD)
    ])
    return train_tf, test_tf


def get_advanced_augmented_transforms() -> Tuple[Callable, Callable]:
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD),
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.2), value="random")
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR_MEAN, std=CIFAR_STD)
    ])
    return train_tf, test_tf


def get_individual_augmentations():
    return {
        "Оригинал": transforms.Compose([]),
        "Horizontal Flip": transforms.RandomHorizontalFlip(p=1.0),
        "Random Crop (pad=4)": transforms.RandomCrop(32, padding=4, padding_mode="reflect"),
        "Rotation (±25°)": transforms.RandomRotation(degrees=25),
        "Color Jitter": transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5),
        "Affine & Shear": transforms.RandomAffine(degrees=15, shear=15, scale=(0.85, 1.15)),
        "Random Erasing": transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomErasing(p=1.0, scale=(0.05, 0.25)),
            transforms.ToPILImage()
        ])
    }
