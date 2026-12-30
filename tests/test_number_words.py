"""Check numbers written in words."""

import unittest

from assistant.number_words import INDIAN, INTERNATIONAL, ONES, TENS, answer_number_in_words, number_to_words

SIZES = dict(INTERNATIONAL + INDIAN)
VALUES = {name: size for size, name in SIZES.items()}
VALUES.update({word: i for i, word in enumerate(ONES)})
VALUES.update({word: i * 10 for i, word in enumerate(TENS) if word != "-"})


def words_to_number(words):
    """Turn the words back into a number, to check them."""
    total = group = 0
    for word in words.replace("-", " ").replace(" and ", " ").split():
        value = VALUES[word]
        if value == 100:
            group *= 100
        elif value > 100:
            total, group = total + group * value, 0
        else:
            group += value
    return total + group


class NumberWordsTest(unittest.TestCase):
    def test_words_turn_back_into_the_number(self):
        numbers = list(range(12000)) + [99999, 100000, 1234567, 10000000, 87654321, 999999999]
        for n in numbers:
            for units in (INTERNATIONAL, INDIAN):
                self.assertEqual(words_to_number(number_to_words(n, units)), n)

    def test_questions(self):
        for question, words in {
            "number 17 in english words how would you text it in words": "**seventeen**",
            "Write 45 in words": "**forty-five**", "How do you spell 40?": "**forty**",
            "Number name of 305": "**three hundred and five**", "3.05 in words": "**three point zero five**",
            "Write 1,25,000 in words.": "one lakh twenty-five thousand",
        }.items():
            self.assertIn(words, answer_number_in_words(question) or "", question)

    def test_other_questions_go_to_the_model(self):
        for question in ("Explain gravity in 100 words", "Write 5 sentences on trees", "Explain 17 in words",
                         "Write x = 5 in words", "How do you spell necessary?", "What is 17?",
                         "Write 5 and 6 in words"):
            self.assertIsNone(answer_number_in_words(question), question)


if __name__ == "__main__":
    unittest.main()
