import torch
import torch.nn as nn

class SpeechEmotionModel(nn.Module):

    def __init__(self, num_classes=7):

        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.lstm = nn.LSTM(
            input_size=64 * 32,
            hidden_size=128,
            num_layers=1,
            batch_first=True,
            bidirectional=True
        )

        self.embedding = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):

        x = self.cnn(x)

        batch_size, channels, height, width = x.size()

        x = x.permute(0, 3, 1, 2)

        x = x.reshape(batch_size, width, channels * height)

        lstm_out, _ = self.lstm(x)

        final_output = lstm_out[:, -1, :]

        embedding = self.embedding(final_output)

        logits = self.classifier(embedding)

        return logits, embedding