"""Check that each question gets the right sample and formula note."""

import unittest

from assistant.formula_notes import find_formula_note
from assistant.subject_prompts import (
    CHEMISTRY_SAMPLE,
    COMPARE_SAMPLE,
    DIRECT_SAMPLE,
    GENERAL_SAMPLE,
    LIST_SAMPLE,
    MATHS_SAMPLE,
    PHYSICS_SAMPLE,
    WORD_PROBLEM_SAMPLE,
    build_subject_prompt,
    find_sample,
)

SAMPLES = {
    "How to identify whether given lines are parallel or perpendicular": MATHS_SAMPLE,
    "What is LCM?": MATHS_SAMPLE,
    "Explain compound interest": MATHS_SAMPLE,
    "Solve 2x + 3 = 7": MATHS_SAMPLE,
    "Explain stoichiometry": CHEMISTRY_SAMPLE,
    "Explain the periodic table": CHEMISTRY_SAMPLE,
    "Explain Newton's second law": PHYSICS_SAMPLE,
    "What is Ohm's law?": PHYSICS_SAMPLE,
    "Explain photosynthesis": GENERAL_SAMPLE,
    "What factors led to World War 2?": GENERAL_SAMPLE,
    "What does democracy mean?": GENERAL_SAMPLE,
    "Explain blood pressure": GENERAL_SAMPLE,
    "give all the animals with blue colour": LIST_SAMPLE,
    "List the planets in order": LIST_SAMPLE,
    "What are the types of triangles?": LIST_SAMPLE,
    "Give the formula for the area of a circle": DIRECT_SAMPLE,
    "Give the process of digestion": GENERAL_SAMPLE,
    "What are vitamins?": GENERAL_SAMPLE,
    "Tell me about dogs": GENERAL_SAMPLE,
    "What is difference between lcm and division": COMPARE_SAMPLE,
    "Compare plant cells and animal cells": COMPARE_SAMPLE,
    "speed vs velocity": COMPARE_SAMPLE,
    "What is the opposite of brave?": DIRECT_SAMPLE,
    "past tense of go": DIRECT_SAMPLE,
    "symbol of sodium": DIRECT_SAMPLE,
    "my dog has how many legs": DIRECT_SAMPLE,
    "3 apples cost 30 rupees, what is the cost of 5 apples": WORD_PROBLEM_SAMPLE,
    "A train travels 60 km in 2 hours. Find its speed": PHYSICS_SAMPLE,
    "largest planet": DIRECT_SAMPLE,
    "photosynthesis": GENERAL_SAMPLE,
    "French Revolution": GENERAL_SAMPLE,
    "What is gravity?": PHYSICS_SAMPLE,
    "What is democracy?": GENERAL_SAMPLE,
    "Explain the past tense": GENERAL_SAMPLE,
    "What causes earthquakes?": GENERAL_SAMPLE,
}


class SubjectPromptTest(unittest.TestCase):
    def test_sample_matches_subject(self):
        for question, sample in SAMPLES.items():
            with self.subTest(question):
                self.assertIs(find_sample(question), sample)

    def test_definition_only_when_asked(self):
        self.assertEqual(build_subject_prompt("What is LCM?")[1], "**Definition:**")
        self.assertEqual(build_subject_prompt("How do I find the LCM?")[1], "")

    def test_general_prompt_is_not_a_maths_problem(self):
        for question in ("give all the animals with blue colour", "Tell me about dogs"):
            self.assertNotIn("Solution", build_subject_prompt(question)[0])

    def test_story_gets_no_sample(self):
        prompt, _ = build_subject_prompt("Write a short story about a lion")
        self.assertEqual(prompt, "Instruct: Write a short story about a lion\nOutput:")

    def test_formula_note(self):
        for question in ("Explain whether given lines are parallel or perpendicular",
                         "What is LCM?", "Explain Newton's 2nd law"):
            self.assertIsNotNone(find_formula_note(question), question)

    def test_note_for_a_comparison_only_if_it_has_both(self):
        self.assertIsNone(find_formula_note("What is difference between lcm and division"))
        self.assertIsNotNone(find_formula_note("Difference between LCM and HCF"))
        self.assertIsNot(find_sample("Find the difference between 10 and 4"), COMPARE_SAMPLE)

    def test_comparison_table_has_both_names(self):
        for question in ("Compare speed and velocity", "speed vs velocity",
                         "What is difference between speed and velocity?"):
            self.assertIn("| | Speed | Velocity |", build_subject_prompt(question)[1])
        self.assertEqual(build_subject_prompt("Explain their differences")[1], "")

    def test_no_note_for_other_questions(self):
        for question in ("Find the LCM of 8 and 20", "Solve the quadratic x² - 7x + 12 = 0",
                         "Explain the uses of the periodic table", "Explain photosynthesis"):
            self.assertIsNone(find_formula_note(question), question)


if __name__ == "__main__":
    unittest.main()
