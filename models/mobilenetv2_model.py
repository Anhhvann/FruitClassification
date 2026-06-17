from torchvision import models
import torch.nn as nn


def create_model(num_classes, pretrained=True, freeze_features=True):
    """Create MobileNetV2 with an ImageNet-pretrained backbone."""

    weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    if freeze_features:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def unfreeze_last_blocks(model, trainable_blocks=4):
    """Unfreeze the last MobileNetV2 feature blocks for fine-tuning."""

    for param in model.features.parameters():
        param.requires_grad = False

    for block in model.features[-trainable_blocks:]:
        for param in block.parameters():
            param.requires_grad = True

    for param in model.classifier.parameters():
        param.requires_grad = True

    return model
