# basic_facts.py
"""Fixed answers for school basics, such as the alphabet and the days of the week.

These never change, so the app shows them at once and does not use the model.
"""

import re

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VOWELS = "AEIOU"
LARGEST_NUMBER = 1000  # longest number list the app will show

# Words that do not change what is asked: "Give me all the vowels" -> "vowels".
EXTRA_WORDS = set(
    "please can could you give me tell list name names show write say count what are all the "
    "english in order of from a an to z".split()
)


def numbered(names):
    return "\n".join(f"{i}. {name}" for i, name in enumerate(names.split(", "), start=1))


ALPHABET = (
    f"**Capital letters:**\n\n{' '.join(LETTERS)}\n\n"
    f"**Small letters:**\n\n{' '.join(LETTERS.lower())}\n\n"
    "There are 26 letters: 5 vowels (A, E, I, O, U) and 21 consonants."
)

# Topic (as a pattern) -> answer.
BASIC_FACTS = {
    r"alphabets?( letters)?|letters( alphabets?)?|abcd?": ALPHABET,
    r"vowels?( letters| alphabets?)?": f"**Vowels:** {', '.join(VOWELS)}",
    r"consonants?( letters| alphabets?)?": "**Consonants:** "
    + ", ".join(letter for letter in LETTERS if letter not in VOWELS),
    r"(7 |seven )?days( week)?|week ?days names": numbered(
        "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday"
    ),
    r"(12 |twelve )?months?( year)?": numbered(
        "January, February, March, April, May, June, July, August, September, "
        "October, November, December"
    ),
    r"(4 |four )?seasons( year)?": numbered("Spring, Summer, Autumn, Winter"),
    r"(8 |eight )?planets( our)?( solar system)?": numbered(
        "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune"
    ),
    r"(7 |seven )?continents( world| earth)?": numbered(
        "Asia, Africa, North America, South America, Antarctica, Europe, Australia"
    ),
    r"(5 |five )?oceans( world| earth)?": numbered(
        "Pacific Ocean, Atlantic Ocean, Indian Ocean, Southern Ocean, Arctic Ocean"
    ),
    r"(7 |seven )?(rainbow colou?rs|colou?rs( rainbow))": numbered(
        "Violet, Indigo, Blue, Green, Yellow, Orange, Red"
    ),
    r"(5 |five )?(human )?(senses|sense organs)( human body)?": numbered(
        "Sight (eyes), Hearing (ears), Smell (nose), Taste (tongue), Touch (skin)"
    ),
    r"(4 |four )?(main |cardinal )?directions": numbered("North, East, South, West"),
    r"(colou?rs? )?(indian (national )?flag|(national )?flag india)( colou?rs?)?": (
        "The Indian flag has three colours: **saffron** (top), **white** (middle) and "
        "**green** (bottom). A navy blue wheel with 24 spokes, the Ashoka Chakra, is in the middle."
    ),
    r"(indian )?national symbols( india)?": (
        "- Animal: Bengal tiger\n- Bird: Indian peacock\n- Flower: Lotus\n- Tree: Banyan\n- Fruit: Mango\n"
        "- River: Ganga\n- Anthem: Jana Gana Mana\n- Song: Vande Mataram"
    ),
    r"(28 )?(indian states|states( india))": numbered(
        "Andhra Pradesh, Arunachal Pradesh, Assam, Bihar, Chhattisgarh, Goa, Gujarat, "
        "Haryana, Himachal Pradesh, Jharkhand, Karnataka, Kerala, Madhya Pradesh, "
        "Maharashtra, Manipur, Meghalaya, Mizoram, Nagaland, Odisha, Punjab, Rajasthan, "
        "Sikkim, Tamil Nadu, Telangana, Tripura, Uttar Pradesh, Uttarakhand, West Bengal"
    ),
}

# "Table of 7", "7 times table", "multiplication table for 12"
TIMES_TABLE = re.compile(r"(?:multiplication |times )?tables? (?:for )?(\d+)|(\d+)(?:st|nd|rd|th)?(?: times| multiplication)? tables?")
# "Even numbers from 1 to 20", "numbers 1 to 100", "prime numbers up to 50"
NUMBER_LIST = re.compile(
    r"(even |odd |prime )?(?:numbers )?(?:between )?(?:(\d+) (?:and )?|up |upto |till |below )(\d+)"
)


def is_prime(n):
    return n > 1 and all(n % d for d in range(2, int(n**0.5) + 1))


KEEP_NUMBER = {
    "": lambda n: True,
    "even": lambda n: n % 2 == 0,
    "odd": lambda n: n % 2 == 1,
    "prime": is_prime,
}


def times_table(n):
    return "\n".join(f"- {n} × {i} = {n * i}" for i in range(1, 11))


def number_list(kind, start, end):
    return ", ".join(str(n) for n in range(start, end + 1) if KEEP_NUMBER[kind](n))


def answer_basic_fact(question):
    """Return a fixed answer, or None if the question is not one of the basics."""
    words = re.findall(r"\w+", question.lower())
    topic = " ".join(word for word in words if word not in EXTRA_WORDS)

    for pattern, answer in BASIC_FACTS.items():
        if re.fullmatch(pattern, topic):
            return answer

    table = TIMES_TABLE.fullmatch(topic)
    if table:
        return times_table(int(table.group(1) or table.group(2)))

    numbers = NUMBER_LIST.fullmatch(topic)
    if numbers:
        kind, start, end = (numbers.group(1) or "").strip(), int(numbers.group(2) or 1), int(numbers.group(3))
        if end <= LARGEST_NUMBER:
            return number_list(kind, start, end) or None
    return None
