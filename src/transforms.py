"""Image transforms. Kept apart from src.dataset so the API does not import pandas/scikit-learn."""
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transforms(img_size: int, train: bool) -> T.Compose:
    """Train: random crop/flip/jitter/rotation. Eval: resize + center crop."""
    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2, 0.05),
            T.RandomRotation(10),
            *norm,
        ])
    return T.Compose([T.Resize(int(img_size / 0.875)), T.CenterCrop(img_size), *norm])
