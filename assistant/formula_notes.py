# formula_notes.py
"""Checked formulas and examples for common school topics.

A small model can remember a formula wrongly or make a mistake in a sum. For these
topics the app shows a checked note, and the model only explains it in simple words.
"""

import re

from assistant.subject_prompts import COMPARES

LINES_NOTE = """**General form:** Let the two lines be
- Line 1: a₁x + b₁y + c₁ = 0
- Line 2: a₂x + b₂y + c₂ = 0

**What each symbol means:**
- a₁ and a₂ are the numbers in front of x.
- b₁ and b₂ are the numbers in front of y.
- c₁ and c₂ are the numbers without x or y.
- m is the slope. It tells how steep a line is. For ax + by + c = 0, **m = -a/b**.

**Step 1:** Find both slopes: m₁ = -a₁/b₁ and m₂ = -a₂/b₂.

**Step 2:** Compare them.
- **Parallel** if m₁ = m₂, which means a₁/b₁ = a₂/b₂.
- **Perpendicular** if m₁ × m₂ = -1, which means a₁a₂ + b₁b₂ = 0.
- **Neither** if both checks fail.

**Example 1:** 2x + 3y + 1 = 0 and 4x + 6y + 5 = 0
- m₁ = -2/3 and m₂ = -4/6 = -2/3. The slopes are equal, so the lines are **parallel**.

**Example 2:** 2x + 3y + 1 = 0 and 3x - 2y + 4 = 0
- m₁ = -2/3 and m₂ = 3/2. m₁ × m₂ = -1, so the lines are **perpendicular**."""

SLOPE_NOTE = """**What it is:** The slope m tells how steep a line is.

**Formulas:**
- From two points (x₁, y₁) and (x₂, y₂): m = (y₂ - y₁) / (x₂ - x₁)
- From y = mx + c: the slope is m, the number in front of x.
- From ax + by + c = 0: m = -a/b

**Example:** For the points (1, 2) and (3, 6), m = (6 - 2) / (3 - 1) = 4 / 2 = **2**."""

QUADRATIC_NOTE = """**General form:** ax² + bx + c = 0, where a is not 0.

**What each symbol means:**
- x is the unknown value we want to find.
- a, b and c are known numbers.

**Formula:** x = (-b ± √D) / 2a, where D = b² - 4ac

**What D tells us:**
- D > 0: two different real roots
- D = 0: two equal real roots
- D < 0: no real roots

**Example:** x² - 5x + 6 = 0, so a = 1, b = -5, c = 6.
1. D = (-5)² - 4 × 1 × 6 = 25 - 24 = 1
2. x = (5 ± 1) / 2
3. **x = 3 or x = 2**"""

PYTHAGORAS_NOTE = """**Formula:** a² + b² = c²

**What each symbol means:**
- a and b are the two short sides of a right triangle.
- c is the longest side, called the hypotenuse. It is opposite the 90° angle.

**Example:** a = 3 and b = 4.
1. c² = 3² + 4² = 9 + 16 = 25
2. c = √25 = **5**"""

LCM_HCF_NOTE = """**Definitions:**
- LCM (least common multiple) is the smallest number that both numbers divide exactly.
- HCF (highest common factor) is the largest number that divides both numbers exactly.

**Formula:** For two numbers a and b, LCM × HCF = a × b

**Example:** 12 and 18
1. 12 = 2 × 2 × 3
2. 18 = 2 × 3 × 3
3. HCF = 2 × 3 = **6** (the factors found in both)
4. LCM = 2 × 2 × 3 × 3 = **36** (every factor, the most times it appears)
5. Check: 36 × 6 = 216 and 12 × 18 = 216"""

COMPOUND_INTEREST_NOTE = """**Formulas:**
- A = P(1 + R/100)ᵀ
- CI = A - P

**What each symbol means:**
- P is the principal, the money at the start.
- R is the rate of interest per year, in %.
- T is the time in years.
- A is the total amount at the end, and CI is the compound interest.

**Example:** P = ₹1000, R = 10, T = 2
1. A = 1000 × 1.1 × 1.1 = ₹1210
2. CI = 1210 - 1000 = **₹210**"""

SIMPLE_INTEREST_NOTE = """**Formula:** SI = (P × R × T) / 100

**What each symbol means:**
- P is the principal, the money at the start.
- R is the rate of interest per year, in %.
- T is the time in years.

**Example:** P = ₹1000, R = 10, T = 2
1. SI = (1000 × 10 × 2) / 100 = **₹200**
2. Total amount = 1000 + 200 = ₹1200"""

PROGRESSION_NOTE = """**General form:** a, a + d, a + 2d, a + 3d, ...

**What each symbol means:**
- a is the first term.
- d is the common difference between two terms.
- n is the number of terms.

**Formulas:**
- nth term = a + (n - 1)d
- Sum of n terms = n/2 × (2a + (n - 1)d)

**Example:** 2, 5, 8, ... has a = 2 and d = 3.
1. 10th term = 2 + 9 × 3 = **29**
2. Sum of 10 terms = 10/2 × (4 + 27) = **155**"""

TRIGONOMETRY_NOTE = """**For an angle A in a right triangle:**
- sin A = opposite / hypotenuse
- cos A = adjacent / hypotenuse
- tan A = opposite / adjacent

**What each word means:**
- The hypotenuse is the longest side.
- The opposite side is across from angle A.
- The adjacent side is next to angle A.

**Useful rule:** sin²A + cos²A = 1

**Example:** opposite = 3, adjacent = 4, hypotenuse = 5
- sin A = **3/5**, cos A = **4/5**, tan A = **3/4**"""

STOICHIOMETRY_NOTE = """**What it is:** Stoichiometry uses a balanced equation to find how much of each substance reacts or forms.

**Formula:** n = m / M

**What each symbol means:**
- n is the number of moles.
- m is the mass in grams (g).
- M is the molar mass in grams per mole (g/mol).

**Balanced equation:** 2H₂ + O₂ → 2H₂O
- Mole ratio: 2 moles of H₂ : 1 mole of O₂ : 2 moles of H₂O
- Molar mass: H₂ = 2 g/mol, O₂ = 32 g/mol, H₂O = 18 g/mol

**Example:** How much water forms from 4 g of H₂?
1. Moles of H₂ = 4 / 2 = 2
2. 2 moles of H₂ give 2 moles of H₂O.
3. Mass of H₂O = 2 × 18 = **36 g**"""

PERIODIC_TABLE_NOTE = """**What it is:** A table of all the elements, arranged by atomic number (Z), the number of protons.

**How it is arranged:**
- 7 rows, called **periods**. Elements in a period have the same number of electron shells.
- 18 columns, called **groups**. Elements in a group have similar properties.

**First 20 elements:**

| Z | Symbol | Name | Z | Symbol | Name |
|---|---|---|---|---|---|
| 1 | H | Hydrogen | 11 | Na | Sodium |
| 2 | He | Helium | 12 | Mg | Magnesium |
| 3 | Li | Lithium | 13 | Al | Aluminium |
| 4 | Be | Beryllium | 14 | Si | Silicon |
| 5 | B | Boron | 15 | P | Phosphorus |
| 6 | C | Carbon | 16 | S | Sulphur |
| 7 | N | Nitrogen | 17 | Cl | Chlorine |
| 8 | O | Oxygen | 18 | Ar | Argon |
| 9 | F | Fluorine | 19 | K | Potassium |
| 10 | Ne | Neon | 20 | Ca | Calcium |

**Example:** Sodium (Na, 2-8-1) and potassium (K, 2-8-8-1) are both in group 1. Each has 1 outer electron, so they react in a similar way."""

OHM_NOTE = """**Formula:** V = I × R

**What each symbol means:**
- V is the voltage, in volts (V).
- I is the current, in amperes (A).
- R is the resistance, in ohms (Ω).

**Example:** V = 10 V and R = 5 Ω
1. I = V / R
2. I = 10 / 5 = **2 A**"""

SECOND_LAW_NOTE = """**Formula:** F = m × a

**What each symbol means:**
- F is the force, in newtons (N).
- m is the mass, in kilograms (kg).
- a is the acceleration, in m/s².

**Example:** m = 5 kg and a = 2 m/s²
1. F = 5 × 2 = **10 N**"""

# Words to look for in the question, and the note for that topic.
# The first match is used, so "parallel lines" comes before "slope".
FORMULA_NOTES = [
    (r"\b(?:parallel|perpendicular)\b.*\blines?\b|\blines?\b.*\b(?:parallel|perpendicular)\b", LINES_NOTE),
    (r"\bslopes?\b|\bgradient\b", SLOPE_NOTE),
    (r"\bquadratic", QUADRATIC_NOTE),
    (r"\bpythagor", PYTHAGORAS_NOTE),
    (r"\b(?:lcm|hcf|gcd)\b", LCM_HCF_NOTE),
    (r"\bcompound interest\b", COMPOUND_INTEREST_NOTE),
    (r"\bsimple interest\b", SIMPLE_INTEREST_NOTE),
    (r"\barithmetic progression", PROGRESSION_NOTE),
    (r"\btrigonometr", TRIGONOMETRY_NOTE),
    (r"\bstoichiometry\b", STOICHIOMETRY_NOTE),
    (r"\bperiodic table\b", PERIODIC_TABLE_NOTE),
    (r"\bohm'?s law\b", OHM_NOTE),
    (r"\bnewton'?s (?:second|2nd) law\b|\b(?:second|2nd) law of motion\b", SECOND_LAW_NOTE),
]

# A note explains a topic. It does not fit a question with its own numbers, such as
# "Find the LCM of 8 and 20", or a question about something else, such as its history.
NOT_FOR_NOTES = re.compile(
    r"=|\d\D+\d|\b(?:solve|prove|derive|uses?|applications?|history|who|when|why|"
    r"advantages?|disadvantages?|limitations?)\b",
    re.IGNORECASE,
)


# One note explains one topic, so it does not fit "LCM and division". These two
# notes explain both sides of the comparison.
NOTE_HAS_BOTH = re.compile(
    r"\blcm\b.*\b(?:hcf|gcd)\b|\b(?:hcf|gcd)\b.*\blcm\b|"
    r"\bparallel\b.*\bperpendicular\b|\bperpendicular\b.*\bparallel\b",
    re.IGNORECASE,
)


def find_formula_note(question):
    """Return the note for the first topic found in the question, or None."""
    if NOT_FOR_NOTES.search(question):
        return None
    if COMPARES.search(question) and not NOTE_HAS_BOTH.search(question):
        return None
    for words, note in FORMULA_NOTES:
        if re.search(words, question, re.IGNORECASE):
            return note
    return None
