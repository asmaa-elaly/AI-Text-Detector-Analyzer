
from sklearn.feature_extraction.text import TfidfVectorizer


class KeywordExtractor:

    def extract(self, text, top_k=5):

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        tfidf_matrix = vectorizer.fit_transform(
            [text]
        )

        scores = tfidf_matrix.toarray()[0]

        words = vectorizer.get_feature_names_out()

        ranked = sorted(
            zip(words, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [
            {
                "keyword": word,
                "score": round(score, 4)
            }
            for word, score in ranked[:top_k]
        ]
