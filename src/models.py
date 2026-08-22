import torch
import torch.nn as nn
from torchvision.models import resnet18




class HSIVisualizationModel(nn.Module):
    def __init__(self, input_channels=5, embedding_dim=128):
        super().__init__()
        # 1. Backbone
        base_model = resnet18(weights=None)
        base_model.conv1 = nn.Conv2d(input_channels, 64, kernel_size=3, stride=1, padding=1, bias=False)
        base_model.maxpool = nn.Identity()
        self.backbone = nn.Sequential(*list(base_model.children())[:-1])
        self.feature_dim = base_model.fc.in_features

        # 2. Projector
        self.projector = nn.Sequential(
            nn.Linear(self.feature_dim, self.feature_dim),
            nn.ReLU(),
            nn.Linear(self.feature_dim, embedding_dim)
        )

        # 3. Predictor
        self.predictor = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()  
        )

    def forward(self, x, training=True):
        features = self.backbone(x)
        features = torch.flatten(features, 1)

        # Predict infiltration degree (core objective)
        score = self.predictor(features)

        if training:
            # During training, additional embeddings are output to be used for calculating the contrastive loss.
            embeddings = self.projector(features)
            return score, embeddings

        return score  # When reasoning, only the score is returned.
