import torch.nn as nn
import torchvision.models as models
from torchvision.models import resnet18, ResNet18_Weights
# definition de notre premier modèle de base 

class BaseModel(nn.Module):
    def __init__(self, input_shape, hidden_unit, outpu_shape):
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(
                in_channels=input_shape,
                kernel_size=3,
                stride=1,
                padding=1,
                out_channels= hidden_unit
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_unit,
                out_channels= hidden_unit,
                kernel_size= 3,
                stride=1, 
                padding=1
            ),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size= 2,
                stride=2,
            )
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden_unit,
                out_channels= hidden_unit,
                stride=1,
                kernel_size= 3,
                padding= 1
            ),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_unit,
                out_channels= hidden_unit,
                kernel_size= 3,
                padding= 1,
                stride=1,
            ),
            nn.ReLU(),
            nn.MaxPool2d(
                kernel_size=2,
                stride=2
            )
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                in_features=hidden_unit * 56 * 56,
                out_features=outpu_shape
            )

        )
    def forward(self, X):
        return self.classifier(self.conv_block_2(self.conv_block_1(X)))


# Modele 2 : utilisation d'un resnet pour le transfer learning 
def get_resnet18(num_classes):
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    return model