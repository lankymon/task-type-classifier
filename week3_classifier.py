from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.pipeline import Pipeline


def load_data():
    texts = [
        "How do I mount a boom arm?",
        "Build me a piano filming rig.",
        "I think the TG-7 is enough.",
        "The camera is on the shelf."
    ]
    labels = [
        "question",
        "command",
        "opinion",
        "statement"
    ]
    return texts, labels


def train_model(texts, labels):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.25, random_state=42
    )

    pipeline.fit(X_train, y_train)

    return pipeline, X_test, y_test


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred, average="weighted"))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))


def predict(model, text):
    return model.predict([text])[0]


if __name__ == "__main__":
    texts, labels = load_data()
    model, X_test, y_test = train_model(texts, labels)
    evaluate_model(model, X_test, y_test)

    print("\nDemo prediction:")
    print(predict(model, "Why is the camera shaking"))