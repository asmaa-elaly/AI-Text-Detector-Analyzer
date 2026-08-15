
# AI Text Detector & Analyzer

An NLP application that analyzes text using multiple
Transformer-based models and classical NLP techniques.

## Features

- Sentiment Analysis
- Emotion Detection
- Zero-Shot Topic Classification
- Named Entity Recognition
- Keyword Extraction
- Text Summarization
- Interactive Gradio UI

## Models

| Task | Model |
|------|-------|
| Sentiment | DistilBERT SST-2 |
| NER | BERT Base NER |
| Summarization | DistilBART CNN |
| Topic Classification | BART Large MNLI |
| Emotion | DistilRoBERTa |
| Keywords | TF-IDF |

## Architecture

```text
User Input
    |
    v
Gradio Interface
    |
    v
TextAnalyzer
    |
    +---- SentimentAnalyzer
    |
    +---- EmotionAnalyzer
    |
    +---- TopicClassifier
    |
    +---- NERAnalyzer
    |
    +---- KeywordExtractor
    |
    +---- Summarizer
