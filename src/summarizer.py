
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)


class Summarizer:

    def __init__(self):

        self.model_name = "sshleifer/distilbart-cnn-12-6"

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name
        )

    def summarize(self, text):

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True
        )

        summary_ids = self.model.generate(
            **inputs,
            max_new_tokens=120,
            min_new_tokens=30,
            num_beams=4,
            early_stopping=True
        )

        return self.tokenizer.decode(
            summary_ids[0],
            skip_special_tokens=True
        )
