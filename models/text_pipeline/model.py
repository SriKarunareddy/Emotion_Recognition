import torch
import torch.nn as nn
from transformers import BertModel

class TextEmotionModel(nn.Module):

    def __init__(self, num_classes=7):

        super().__init__()

        self.bert = BertModel.from_pretrained(
            "bert-base-uncased"
        )

        self.embedding = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

        self.classifier = nn.Linear(
            256,
            num_classes
        )

    def forward(self, input_ids, attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_embedding = outputs.last_hidden_state[:, 0, :]

        embedding = self.embedding(cls_embedding)

        logits = self.classifier(embedding)

        return logits, embedding