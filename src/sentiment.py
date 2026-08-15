
import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class SentimentAnalyzer:

    def __init__(self):

        self.model_name = (
            "distilbert-base-uncased-finetuned-sst-2-english"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )

    def predict(self, text):

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True
        )

        with torch.no_grad():
            outputs = self.model(**inputs)

        probabilities = F.softmax(
            outputs.logits,
            dim=1
        )

        prediction = torch.argmax(
            probabilities,
            dim=1
        ).item()

        label = self.model.config.id2label[prediction]

        confidence = probabilities[0][prediction].item()

        return {
            "prediction": label,
            "confidence": round(confidence, 4)
        }
