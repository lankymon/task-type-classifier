"""
Unit tests for the Task Type Classifier.
"""

import unittest
from src.task_type_classifier.core import classify_text


class TestTaskTypeClassifier(unittest.TestCase):

    def test_question(self):
        self.assertEqual(
            classify_text("How do I do this?"),
            "question"
        )

    def test_command(self):
        self.assertEqual(
            classify_text("Build me a rig"),
            "command"
        )

    def test_opinion(self):
        self.assertEqual(
            classify_text("I think this is good"),
            "opinion"
        )

    def test_statement(self):
        self.assertEqual(
            classify_text("The camera is on the shelf"),
            "statement"
        )


if __name__ == "__main__":
    unittest.main()

from src.task_type_classifier.classifier import MLTaskTypeClassifier

class TestMLTaskTypeClassifier(unittest.TestCase):

    def setUp(self):
        self.examples = [
            "How do I do this?",
            "Build me a rig",
            "I think this is good",
            "The camera is on the shelf"
        ]
        self.labels = [
            "question",
            "command",
            "opinion",
            "statement"
        ]
        self.clf = MLTaskTypeClassifier()
        self.clf.train(self.examples, self.labels)

    def test_prediction_labels(self):
        for text in self.examples:
            prediction = self.clf.classify(text)
            self.assertIn(prediction, self.labels)