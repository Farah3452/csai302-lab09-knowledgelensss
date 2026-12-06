"""TF-IDF embeddings (scikit-learn). The SAME fitted model embeds chunks and queries."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

TOKEN_PATTERN = r"(?u)\b[A-Za-z][A-Za-z0-9_+\-]*\b"


class TfidfEmbedder:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(lowercase=True, stop_words="english",
                                          token_pattern=TOKEN_PATTERN, sublinear_tf=True)
        self.analyzer = self.vectorizer.build_analyzer()

    def fit_transform(self, texts):
        return self._dense(self.vectorizer.fit_transform(texts))

    def transform(self, texts):
        return self._dense(self.vectorizer.transform(texts))

    def terms(self, text):
        """Content terms (lower-cased, stop words removed) of a text."""
        return self.analyzer(text)

    def idf(self, term):
        i = self.vectorizer.vocabulary_.get(term)
        return float(self.vectorizer.idf_[i]) if i is not None else 0.0

    @staticmethod
    def _dense(matrix):
        arr = matrix.toarray().astype(np.float64)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        # rows with no known term stay all-zero ("no usable embedding")
        return np.divide(arr, norms, out=np.zeros_like(arr), where=norms > 0)
