
import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class EmotionAnalyzer:

    def __init__(self):

        self.model_name = (
            "j-hartmann/emotion-english-distilroberta-base"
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

        scores = {}

        for idx, score in enumerate(probabilities[0]):

            label = self.model.config.id2label[idx]

            scores[label] = round(
                score.item(),
                4
            )

        prediction = max(
            scores,
            key=scores.get
        )

        return {
            "prediction": prediction,
            "confidence": scores[prediction],
            "scores": scores
        }
