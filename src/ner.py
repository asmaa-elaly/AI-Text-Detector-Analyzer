
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification
)


class NERAnalyzer:

    def __init__(self):

        self.model_name = "dslim/bert-base-NER"

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForTokenClassification.from_pretrained(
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

        predictions = torch.argmax(
            outputs.logits,
            dim=2
        )[0]

        tokens = self.tokenizer.convert_ids_to_tokens(
            inputs["input_ids"][0]
        )

        labels = [
            self.model.config.id2label[idx.item()]
            for idx in predictions
        ]

        filtered = []

        for token, label in zip(tokens, labels):

            if token in ["[CLS]", "[SEP]", "[PAD]"]:
                continue

            filtered.append((token, label))

        merged = []

        for token, label in filtered:

            if token.startswith("##") and merged:

                previous_token, previous_label = merged[-1]

                merged[-1] = (
                    previous_token + token[2:],
                    previous_label
                )

            else:

                merged.append((token, label))

        entities = []

        current_entity = []
        current_type = None

        for token, label in merged:

            if label == "O":

                if current_entity:

                    entities.append({
                        "entity": " ".join(current_entity),
                        "type": current_type
                    })

                    current_entity = []
                    current_type = None

                continue

            prefix, entity_type = label.split("-")

            if prefix == "B":

                if current_entity:

                    entities.append({
                        "entity": " ".join(current_entity),
                        "type": current_type
                    })

                current_entity = [token]
                current_type = entity_type

            elif prefix == "I":

                current_entity.append(token)

        if current_entity:

            entities.append({
                "entity": " ".join(current_entity),
                "type": current_type
            })

        return entities
