"""
Main entry point for running the Task Type Classifier demo.
"""

from src.task_type_classifier.core import classify_text


def run_demo():
    examples = [
        "How do I mount a boom arm to a shelf?",
        "Build me a piano filming rig.",
        "I think the TG-7 is enough for now.",
        "The camera is on the shelf."
    ]

    for text in examples:
        result = classify_text(text, mode="verbose")
        print(f"Input: {text}\nOutput: {result}\n")


if __name__ == "__main__":
    run_demo()