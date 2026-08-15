
import torch
import torch.nn.functional as F

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)


class TopicClassifier:

    def __init__(self):

        self.model_name = "facebook/bart-large-mnli"

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name
        )

    def predict(self, text, candidate_labels):

        results = []

        for label in candidate_labels:

            hypothesis = f"This text is about {label}."

            inputs = self.tokenizer(
                text,
                hypothesis,
                return_tensors="pt",
                truncation=True
            )

            with torch.no_grad():
                outputs = self.model(**inputs)

            probabilities = F.softmax(
                outputs.logits,
                dim=1
            )

            entailment_score = probabilities[0][2].item()

            results.append({
                "label": label,
                "score": round(entailment_score, 4)
            })

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        return {
            "prediction": results[0]["label"],
            "scores": results
        }
