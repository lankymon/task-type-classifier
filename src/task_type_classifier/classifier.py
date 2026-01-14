"""
Task Type Classifier
--------------------
A simple rule-based classifier that categorises user input into:
- question
- command
- statement
- opinion

Week 3 deliverable: m/l layer
"""

class TaskTypeClassifier:
    def __init__(self):
        # Keyword triggers for each class
        self.rules = {
            "question": ["?", "how", "what", "why", "when", "where", "who"],
            "command": ["do ", "make ", "build ", "create ", "write ", "show me"],
            "opinion": ["i think", "i feel", "in my opinion", "i believe"],
        }

    def classify(self, text: str, mode="concise"):
        """
        Classify the input text into a task type.

        Parameters
        ----------
        text : str
            The input text to classify.
        mode : str
            "concise" -> return only the label
            "verbose" -> return a dict with metadata

        Returns
        -------
        str or dict
        """
        text_lower = text.lower()

        # Rule matching
        for label, triggers in self.rules.items():
            if any(t in text_lower for t in triggers):
                return self._format_output(label, mode)

        # Default fallback
        return self._format_output("statement", mode)

    def _format_output(self, label, mode):
        if mode == "concise":
            return label

        if mode == "verbose":
            return {
                "label": label,
                "confidence": "rule-based",
                "notes": "Matched via keyword rules"
            }
        
        from sklearn.pipeline import Pipeline

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline

class MLTaskTypeClassifier:
    def __init__(self):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000)),
        ])

    def train(self, texts, labels):
        X_train, X_test, y_train, y_test = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )
        self.pipeline.fit(X_train, y_train)
        y_pred = self.pipeline.predict(X_test)

        print("Accuracy:", accuracy_score(y_test, y_pred))
        print("F1 Score:", f1_score(y_test, y_pred, average="weighted"))
        print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

    def classify(self, text: str, mode="concise"):
        label = self.pipeline.predict([text])[0]
        return self._format_output(label, mode)

    def _format_output(self, label, mode):
        if mode == "concise":
            return label
        if mode == "verbose":
            return {
                "label": label,
                "confidence": "ml-model",
                "notes": "Predicted via trained ML model"
            }