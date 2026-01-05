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