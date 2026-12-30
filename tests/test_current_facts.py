# Run with: python -m unittest tests.test_current_facts
import unittest

from assistant.current_facts import CANNOT_LOOK_UP, answer_current_fact

KNOWN = {
    "who is current president of india": "Droupadi Murmu",
    "Who is the President of India?": "Droupadi Murmu",
    "Who's India's president": "Droupadi Murmu",
    "who is the vice-president of India": "C. P. Radhakrishnan",
    "who is the prime minister of india": "Narendra Modi",
    "What is the name of the prime minister of India?": "Narendra Modi",
}
UNKNOWN = ["who is the president of USA", "Who is the chief minister of Telangana?"]
FOR_THE_MODEL = [
    "Who was the first president of India?",
    "who is the first prime minister of india",
    "Who elects the president of India?",
    "What are the powers of the president of India?",
    "Who is Isaac Newton?",
    "Who invented the telephone?",
]


class CurrentFactsTest(unittest.TestCase):
    def test_answers(self):
        for question, name in KNOWN.items():
            with self.subTest(question):
                self.assertIn(name, answer_current_fact(question) or "")
        for question in UNKNOWN:
            with self.subTest(question):
                self.assertEqual(answer_current_fact(question), CANNOT_LOOK_UP)
        for question in FOR_THE_MODEL:
            with self.subTest(question):
                self.assertIsNone(answer_current_fact(question))


if __name__ == "__main__":
    unittest.main()
