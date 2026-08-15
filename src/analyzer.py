
from .sentiment import SentimentAnalyzer
from .ner import NERAnalyzer
from .summarizer import Summarizer
from .topic_classifier import TopicClassifier
from .emotion import EmotionAnalyzer
from .keywords import KeywordExtractor


class TextAnalyzer:

    def __init__(self):

        self.sentiment = SentimentAnalyzer()
        self.ner = NERAnalyzer()
        self.summarizer = Summarizer()
        self.topic_classifier = TopicClassifier()
        self.emotion = EmotionAnalyzer()
        self.keyword_extractor = KeywordExtractor()

        self.topics = [
            "Technology",
            "Sports",
            "Politics",
            "Finance",
            "Healthcare",
            "Entertainment",
            "Education"
        ]

    def analyze(self, text):

        if not text or not text.strip():

            return {
                "error": "Please enter some text."
            }

        return {
            "sentiment": self.sentiment.predict(text),

            "emotion": self.emotion.predict(text),

            "topic": self.topic_classifier.predict(
                text,
                self.topics
            ),

            "entities": self.ner.predict(text),

            "keywords": self.keyword_extractor.extract(
                text,
                top_k=5
            ),

            "summary": self.summarizer.summarize(text)
        }
