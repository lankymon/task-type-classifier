"""
Task Type Classifier
--------------------
A simple rule-based classifier that categorises user input into:
- question
- command
- statement
- opinion

Week 2 deliverable: minimal working classifier with concise/verbose modes.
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