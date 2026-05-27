import torch
import torch.nn as nn

class FusionEmotionModel(nn.Module):

    def __init__(self, speech_dim=128, text_dim=256, num_classes=7):

        super().__init__()

        self.classifier = nn.Sequential(
            nn.Linear(speech_dim + text_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, speech_embedding, text_embedding):

        combined = torch.cat(
            [speech_embedding, text_embedding],
            dim=1
        )

        logits = self.classifier(combined)

        return logits