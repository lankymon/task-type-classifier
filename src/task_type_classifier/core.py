"""
Core orchestration layer for the Task Type Classifier.
Provides a clean public API for classifying text.
"""

from .classifier import TaskTypeClassifier


def classify_text(text: str, mode="concise"):
    """
    High-level wrapper for classifying text.

    Parameters
    ----------
    text : str
        The input text to classify.
    mode : str
        "concise" or "verbose"

    Returns
    -------
    str or dict
    """
    clf = TaskTypeClassifier()
    return clf.classify(text, mode=mode)