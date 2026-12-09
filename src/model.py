"""Model factory backed by timm."""
import timm
import torch.nn as nn


def build_model(name: str, num_classes: int, pretrained: bool = True, drop_rate: float = 0.0) -> nn.Module:
    """Create a timm backbone with a fresh `num_classes` head."""
    return timm.create_model(name, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze/unfreeze everything except the classifier head."""
    for p in model.parameters():
        p.requires_grad = trainable
    for p in model.get_classifier().parameters():
        p.requires_grad = True
