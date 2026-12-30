"""Check the fixed answers for school basics."""

import unittest

from assistant.basic_facts import answer_basic_fact as answer


class BasicFactsTest(unittest.TestCase):
    def test_alphabet(self):
        for question in ("GIve me english alphabets", "English alphabet", "Write the alphabet",
                         "What are the letters of the alphabet?", "A to Z alphabets"):
            self.assertIn("A B C D E F G H I J K L M N O P Q R S T U V W X Y Z", answer(question) or "", question)

    def test_lists(self):
        for question, last in {
            "What are the vowels?": "A, E, I, O, U", "List the consonants": "X, Y, Z",
            "Name the days of the week": "7. Sunday", "Give me the months of the year": "12. December",
            "List the planets in order": "8. Neptune", "Name the seven continents": "7. Australia",
            "What are the colours of the rainbow?": "7. Red", "Name the five senses": "5. Touch (skin)",
            "write 1 to 10": "8, 9, 10", "count from 1 to 5": "1, 2, 3, 4, 5", "7th table": "7 × 10 = 70",
            "month names": "12. December", "colours in indian flag": "is in the middle.",
            "national symbols of India": "Vande Mataram",
            "List the states of India": "28. West Bengal", "Give the table of 7": "7 × 10 = 70",
            "12 times table": "12 × 10 = 120", "Prime numbers from 1 to 20": "2, 3, 5, 7, 11, 13, 17, 19",
            "Give me numbers from 1 to 10": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10", "even numbers up to 10": "2, 4, 6, 8, 10",
        }.items():
            self.assertTrue((answer(question) or "").endswith(last), question)

    def test_other_questions_go_to_the_model(self):
        for question in ("Explain the planets", "Why do we have seasons?", "Explain the periodic table",
                         "Explain logic gates with truth tables", "What is a vowel?", "Who invented the alphabet?",
                         "What are prime numbers?", "Who designed the Indian flag?", "even", "10", "give all the animals with blue colour", "", "a"):
            self.assertIsNone(answer(question), question)


if __name__ == "__main__":
    unittest.main()
