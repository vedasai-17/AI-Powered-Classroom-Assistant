"""Check the sums that Python solves."""

import unittest

from assistant.maths_solver import solve_maths

ANSWERS = {
    "What is 12 x 8?": "**96**", "25+17": "**42**", "100 - 45 =": "**55**", "What is 15 divided by 4?": "**3.75**",
    "10/3": "10/3 (about 3.3333)", "2 + 3 * 4": "**14**", "(2+3)*4": "**20**", "3/4 + 1/2": "**1.25**",
    "2^10": "**1024**", "5 plus 6": "**11**", "7 times 8": "**56**", "5 / 0": "cannot divide by 0",
    "1,25,000 + 5": "**125005**", "-5 + 3": "**-2**",
    "Solve 2x + 3 = 7": "x = 2", "Solve 3x + 7 = 22": "x = 5", "5y - 4 = 2y + 8": "y = 4", "2(x+3) = 14": "x = 4",
    "If 2x + 3 = 11, find x": "x = 4", "Solve x^2 - 5x + 6 = 0": "x = 3 or x = 2", "x² + 1 = 0": "no real solution",
    "Solve x² - 2 = 0": "x = about 1.4142", "x + 1 = x": "no solution",
    "20% of 150": "**30**", "What is 15 percent of 200?": "**30**", "20 is what percent of 80": "**25%**",
    "increase 200 by 10%": "**220**",
    "Find the LCM of 8 and 20": "= 40**", "HCF of 36 and 48": "= 12**", "lcm of 4, 6 and 8": "= 24**",
    "square root of 144": "**12**", "Square root of 2": "about **1.4142**", "cube root of 27": "**3**",
    "square of 15": "**225**", "cube of 4": "**64**", "5 factorial": "**120**", "5 squared": "**25**",
    "Is 17 a prime number?": "**Yes.**", "is 21 prime": "**No.**", "Is 8 odd?": "**No.**", "Is 1 prime": "**No.**",
    "Factors of 12": "**1, 2, 3, 4, 6, 12**", "Prime factors of 60": "**2 × 2 × 3 × 5**",
    "Multiples of 7": "**7, 14, 21, 28, 35, 42, 49, 56, 63, 70**",
    "average of 10, 20 and 30": "**20**", "Find the mean of 3, 4": "**3.5**", "median of 5, 1, 9": "**5**",
    "sum of 5 and 6": "**11**", "Find the difference between 10 and 4": "**6**", "product of 5 and 6": "**30**",
    "Arrange 5, 2, 9 in ascending order": "**2, 5, 9**", "largest of 4, 9, 7": "**9**",
    "Convert 5 km to m": "**5000 m**", "how many minutes in an hour": "**60 minutes**",
    "How many grams are there in 2 kg?": "**2000 g**", "how many hours are in a day": "**24 hours**",
    "17 in roman numerals": "**XVII**", "What number comes after 17?": "**18**", "3/4 as a decimal": "**0.75**",
    "add 5 and 7": "**12**", "subtract 3 from 10": "10 - 3 = **7**", "multiply 6 and 7": "**42**",
    "divide 20 by 4": "**5**", "what is half of 50": "**25**", "double of 8": "**16**", "one third of 9": "**3**",
    "what is 1 dozen": "**12**", "3 dozen": "**36**", "greater number 45 or 54": "**54**",
    "which is smaller 0.5 or 0.25": "**0.25**", "area of rectangle with length 5 and breadth 3": "**15**",
    "perimeter of a rectangle of length 5 cm and breadth 3 cm": "**16**", "area of circle with radius 7": "about 153.94",
    "circumference of a circle with diameter 14": "about 43.98", "area of square of side 6": "**36**",
    "area of triangle with base 10 and height 5": "**25**", "3/4 to percent": "**75%**",
}
NOT_SUMS = [
    "What is LCM?", "Explain 2 + 2", "What happened in 1947?", "give 5 animals", "World War 2", "class 10 maths",
    "Who won in 2011?", "A train travels 60 km in 2 hours. Find its speed", "What is H2O?", "covid-19", "x",
    "What is the difference between lcm and division", "Newton's 2nd law", "9^9^9", "how many states in India",
    "What is the sum of the first 10 numbers?", "What is e = mc^2?", "24/7 meaning", "", "2x + 3y = 7", "area of a circle", "divide the class into 2 groups", "second half of 1947 war",
]


class MathsSolverTest(unittest.TestCase):
    def test_answers(self):
        for question, answer in ANSWERS.items():
            with self.subTest(question):
                self.assertIn(answer, solve_maths(question) or "")

    def test_other_questions_go_to_the_model(self):
        for question in NOT_SUMS:
            with self.subTest(question):
                self.assertIsNone(solve_maths(question))


if __name__ == "__main__":
    unittest.main()
