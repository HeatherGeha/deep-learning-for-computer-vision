"""Part 2, task 3: fine-tune an ImageNet-pretrained ResNet-18 to classify proposals (N+1 = 2 classes).

Same interface as cnn.py, so main.py can pick either with --model.
The pretrained weights are downloaded the first time (about 45 MB, into ~/.cache/torch).
If the HPC compute nodes have no internet, run this once on the login node first:
    python -c "import torchvision; torchvision.models.resnet18(weights='IMAGENET1K_V1')"
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

NUM_CLASSES = 2  # background, pothole


class ResNetClassifier(nn.Module):
    """ResNet-18 with its 1000-class ImageNet layer replaced by a 2-class layer.

    The dataloader gives crops in [0, 1]; the ImageNet normalisation the pretrained
    weights expect is done here, so dataloader.py stays unchanged.
    """

    def __init__(self):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, NUM_CLASSES)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.backbone((x - self.mean) / self.std)


def GetNetworkOptimizerCriterionAndScheduler(device: torch.device, num_epochs: int):
    model = ResNetClassifier().to(device)
    criterion = nn.CrossEntropyLoss()

    # Fine-tuning: the pretrained layers get a 10x smaller learning rate than the new layer
    head = list(model.backbone.fc.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    optimizer = torch.optim.AdamW([
        {'params': backbone, 'lr': 1e-4},
        {'params': head, 'lr': 1e-3},
    ], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)
    return model, optimizer, criterion, scheduler
