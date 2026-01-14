"""
Main entry point for running the Task Type Classifier demo.
"""

from src.task_type_classifier.core import classify_text
from src.task_type_classifier.classifier import MLTaskTypeClassifier

def run_rule_based_demo():
    print("🔹 Rule-based classifier:")
    examples = [
        "How do I mount a boom arm to a shelf?",
        "Build me a piano filming rig.",
        "I think the TG-7 is enough for now.",
        "The camera is on the shelf."
    ]

    for text in examples:
        result = classify_text(text, mode="verbose")
        print(f"Input: {text}\nOutput: {result}\n")

def run_ml_demo():
    print("🔹 ML classifier:")
    examples = [
        "How do I mount a boom arm to a shelf?",
        "Build me a piano filming rig.",
        "I think the TG-7 is enough for now.",
        "The camera is on the shelf."
    ]
    labels = [
        "question",
        "command",
        "opinion",
        "statement"
    ]

    clf = MLTaskTypeClassifier()
    clf.train(examples, labels)

    for text in examples:
        result = clf.classify(text, mode="verbose")
        print(f"Input: {text}\nOutput: {result}\n")

if __name__ == "__main__":
    run_rule_based_demo()
    print("\n" + "="*40 + "\n")
    run_ml_demo()