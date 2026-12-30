# subject_prompts.py
"""Choose how an answer should look from the subject of the question.

Each subject has one sample question and answer. The model sees the sample first
and copies its style (few-shot prompting).
"""

import re

# Only words that clearly belong to one subject. "Factors" alone is left out, for
# example, because of questions such as "What factors led to the war?".
MATHS_WORDS = re.compile(
    r"\b(?:maths?|mathematics|algebra|geometry|trigonometr\w+|equations?|slopes?|"
    r"straight lines?|parallel|perpendicular|triangles?|circles?|rectangles?|angles?|"
    r"polygons?|quadratic|polynomials?|factori[sz]\w+|factors of \d+|lcm|hcf|gcd|"
    r"fractions?|decimals?|percentages?|ratios?|profit and loss|"
    r"(?:simple|compound) interest|average|arithmetic|median|probability|"
    r"area of|perimeter|volume of|surface area|pythagor\w*|logarithms?|exponents?|"
    r"progressions?|matrix|matrices|integers?|prime numbers?|square roots?|"
    r"cube roots?|coordinates?|solve|simplify|calculate)\b",
    re.IGNORECASE,
)
CHEMISTRY_WORDS = re.compile(
    r"\b(?:chemistry|chemical|stoichiometry|moles?|molar|molecules?|atoms?|atomic|"
    r"periodic table|valency|valence|ions?|ionic|covalent|acids?|alkalis?|ph|"
    r"compounds?(?! interest)|oxidation|redox|rusting|corrosion|combustion|catalysts?|"
    r"electrolysis|isotopes?|metals?|non-?metals?|hydrocarbons?|neutrali[sz]ation)\b",
    re.IGNORECASE,
)
PHYSICS_WORDS = re.compile(
    r"\b(?:physics|forces?|motion|newton\w*|speed|velocity|acceleration|momentum|"
    r"gravity|gravitation\w*|friction|kinetic|potential energy|electric\w*|voltage|"
    r"resistance|ohm\w*|circuits?|magnet\w*|lens|lenses|mirrors?|refraction|"
    r"wavelength|density|buoyancy|archimedes\w*)\b",
    re.IGNORECASE,
)
# "What is LCM?" needs a definition. "How do I find the LCM?" does not.
ASKS_MEANING = re.compile(r"^\W*(?:what(?:'s| is| are)|define|meaning of)\b", re.IGNORECASE)

# Questions that ask for a list, such as "Give all the animals with blue colour".
ASKS_LIST = re.compile(
    r"^\W*(?:please )?(?:list|name|give (?:me )?(?:all|some|any|examples|a list|\d+|"
    r"the names?|the \w+[^s\W]s)|what are (?:some|all|the (?:names|types|kinds|parts)))\b",
    re.IGNORECASE,
)

# "What is the difference between LCM and division?" Two numbers mean a sum instead,
# such as "Find the difference between 10 and 4".
COMPARES = re.compile(
    r"^(?!.*\d\D+\d).*\b(?:differences?|differentiate between|distinguish|compare|"
    r"comparison|vs|versus)\b",
    re.IGNORECASE,
)

# The two things in "difference between X and Y", "Compare X and Y" and "X vs Y".
TWO_THINGS = re.compile(
    r"^.*?(?:(?:between|compare|distinguish) (?P<a>.+?) (?:and|with|from)|"
    r"(?P<b>\w.*?) (?:vs|versus)\.?) (?P<c>.+?)\W*$",
    re.IGNORECASE,
)

COMPARE_SAMPLE = """Question: What is the difference between perimeter and area?

Answer:
**Differences:**

| | Perimeter | Area |
|---|---|---|
| Meaning | Total length around the edge of a shape | Amount of surface inside a shape |
| How to find it (rectangle) | 2 × (length + width) | length × width |
| Unit | cm | cm² |

**Example:** A rectangle has length 5 cm and width 3 cm.
- Perimeter = 2 × (5 + 3) = 16 cm
- Area = 5 × 3 = 15 cm²

**In short:** Perimeter goes around a shape, and area fills it."""

# Questions that need a full explanation. All others get a direct answer, so a new
# kind of question gets a short answer and not a long wrong one.
EXPLAINS = re.compile(
    r"\b(?:explain|describe|discuss|elaborate|detail(?:s|ed)?|define|definition|notes?|why|"
    r"how (?:do|does|did|is|are|can|to)|what(?:'s| is| are| was| were| does| do| causes?| happens)|"
    r"tell me about|about|causes?|effects?|importance|process|reasons?|factors|advantages|uses of|types of)\b",
    re.IGNORECASE,
)
# Only a topic, such as "photosynthesis" or "French Revolution".
ONLY_A_TOPIC = re.compile(r"^\W*(?:[a-z'-]+\s*){1,3}\W*$", re.IGNORECASE)

# These have one exact answer, also when they start with "What is".
ONE_ANSWER = re.compile(
    r"\b(?:capital|currency|national|colou?rs?|father of|inventor|"
    r"largest|smallest|biggest|highest|tallest|longest|shortest|deepest|fastest|hottest|coldest|"
    r"nearest|tense of|"
    r"opposites?|antonyms?|synonyms?|plural|singular|(?:past|present|future) "
    r"(?:tense|participle|form)|feminine|masculine|rhym\w+|full form|short form|stands? for|"
    r"abbreviation|spell\w*|baby|young one|(?:chemical )?(?:symbol|formula) (?:of|for)|"
    r"(?:active|passive) voice|(?:in)?direct speech|fill in|missing|correct|true or false|"
    r"one word|sentence (?:with|using)|noun|verb|adjective|adverb|pronoun|article)\b",
    re.IGNORECASE,
)

DIRECT_SAMPLE = """Question: What is the opposite of hot?

Answer:
The opposite of hot is **cold**.

Question: plural of child

Answer:
The plural of child is **children**.

Question: Change this into past tense: "She plays football"

Answer:
She **played** football.

Question: Change into passive voice "Ravi writes a letter". My answer: A letter is written by Ravi. Is this correct?

Answer:
**Yes, it is correct.** The passive voice is: A letter is written by Ravi.

Question: Is this sentence correct? "He go to school"

Answer:
**No.** The correct sentence is: He **goes** to school. We use "goes" with he, she and it."""

# A small story with at least two numbers, such as "3 apples cost 30 rupees..."
WORD_PROBLEM = re.compile(
    r"^(?=.*\d\D+\d).*\b(?:costs?|price|rupees|rs|each|total|altogether|left|remain\w*|"
    r"shares?|shared|gives?|gave|gets?|bought|buys?|sold|sells?|ate|eats?|lost|more)\b",
    re.IGNORECASE | re.DOTALL,
)

WORD_PROBLEM_SAMPLE = """Question: 4 pens cost 20 rupees. What is the cost of 7 pens?

Answer:
1. Cost of 4 pens = 20 rupees
2. Cost of 1 pen = 20 ÷ 4 = 5 rupees
3. Cost of 7 pens = 7 × 5 = 35 rupees

**Answer:** 35 rupees

Question: Meena had 15 sweets. She gave 6 to her brother. How many are left?

Answer:
1. Sweets at first = 15
2. Sweets given away = 6
3. Sweets left = 15 - 6 = 9

**Answer:** 9 sweets"""

# Stories, poems and letters should not look like notes, so they get no sample.
WRITING_TASK = re.compile(
    r"\b(?:write|compose|create|tell me)\b.*\b(?:story|poem|essay|letter|paragraph|"
    r"speech|email|dialogue)\b",
    re.IGNORECASE,
)
WRITING_PROMPT = "Instruct: {question}\nOutput:"

MATHS_SAMPLE = """Question: Explain how to find the distance between two points

Solution:
**General form:** Let the two points be A(x1, y1) and B(x2, y2).

**What each symbol means:**
- x1 and y1 are the x and y values of point A.
- x2 and y2 are the x and y values of point B.
- d is the distance between A and B.

**Formula:** d = √((x2 - x1)² + (y2 - y1)²)

**Why it works:** The gap across is (x2 - x1) and the gap up is (y2 - y1). They are the two short sides of a right triangle, and d is its longest side.

**Example:** Let A(1, 2) and B(4, 6).
1. x2 - x1 = 4 - 1 = 3
2. y2 - y1 = 6 - 2 = 4
3. d = √(3² + 4²) = √25 = 5

**Answer:** The distance is 5 units."""

# Two samples: a topic without a reaction and one with a reaction, so the model
# writes an equation only when the topic needs it.
CHEMISTRY_SAMPLE = """Question: Explain isotopes

Solution:
**Idea:** Isotopes are atoms of the same element with the same number of protons but different numbers of neutrons.

**Symbols:**
- Z is the atomic number, the number of protons.
- A is the mass number, protons + neutrons.
- C is the symbol of carbon, with Z = 6.

**Example:** C-12 has 6 protons and 6 neutrons. C-14 has 6 protons and 8 neutrons.

**Why it matters:** Isotopes react in the same way, because they have the same number of electrons.

Question: Explain how water is formed

Solution:
**Idea:** Hydrogen gas reacts with oxygen gas to form water.

**Symbols and formulas:**
- H is the symbol of hydrogen. Hydrogen gas is H2.
- O is the symbol of oxygen. Oxygen gas is O2.
- H2O is the formula of water: 2 hydrogen atoms and 1 oxygen atom.

**Balanced equation:** 2H2 + O2 → 2H2O

**What it tells us:** 2 molecules of hydrogen react with 1 molecule of oxygen to give 2 molecules of water. Each side has 4 H atoms and 2 O atoms, so it is balanced.

**Example:** 4 molecules of H2 need 2 molecules of O2 and give 4 molecules of H2O."""

PHYSICS_SAMPLE = """Question: Explain speed

Solution:
**Idea:** Speed tells us how fast an object moves.

**Formula:** v = d / t

**What each symbol means:**
- v is the speed, in metres per second (m/s).
- d is the distance, in metres (m).
- t is the time, in seconds (s).

**What it tells us:** If the distance is more in the same time, the speed is more.

**Example:** A cyclist covers 100 m in 20 s.
1. v = d / t
2. v = 100 / 20 = 5 m/s

**Answer:** The speed is 5 m/s."""

# Each item says why it fits the question, so the model picks better items.
LIST_SAMPLE = """Question: Give all the animals that can fly

Answer:
**Animals that can fly:**
- Eagle: flies very high on its wide wings.
- Owl: flies silently at night to hunt.
- Parrot: flies between trees in warm forests.
- Bat: the only mammal that can truly fly.
- Butterfly: flies with four thin, colourful wings.
- Dragonfly: flies forwards and backwards, and can stay still in the air."""

# Used for all other subjects, such as biology and history.
GENERAL_SAMPLE = """Question: Explain the water cycle

Answer:
**Idea:** The water cycle is the movement of water between the land, the sea and the air. The same water is used again and again.

**How it works:**
1. Evaporation: the sun heats water in seas and rivers, and it rises into the air as water vapour.
2. Condensation: the vapour cools high in the air and turns into tiny drops, which form clouds.
3. Precipitation: the drops join, become heavy and fall as rain, snow or hail.
4. Collection: the water flows into rivers, lakes and seas, and the cycle starts again.

**Key facts:**
- The energy for the cycle comes from the sun.
- Plants also add water vapour to the air through their leaves. This is called transpiration.
- Some rain soaks into the ground and becomes groundwater.

**Why it matters:** It gives us fresh water for drinking, farming and industry, and it helps to control the weather.

**Example:** A puddle disappears on a sunny day because its water evaporates. Later the same water can fall again as rain."""


def find_sample(question):
    """Return the sample answer that fits the question."""
    if COMPARES.search(question):
        return COMPARE_SAMPLE
    if ASKS_LIST.search(question):
        return LIST_SAMPLE
    if WORD_PROBLEM.search(question):
        return WORD_PROBLEM_SAMPLE
    if ONE_ANSWER.search(question) and not re.search(r"\b(?:explain|describe|why)\b", question, re.IGNORECASE):
        return DIRECT_SAMPLE
    if CHEMISTRY_WORDS.search(question):
        return CHEMISTRY_SAMPLE
    if PHYSICS_WORDS.search(question):
        return PHYSICS_SAMPLE
    if MATHS_WORDS.search(question):
        return MATHS_SAMPLE
    if EXPLAINS.search(question) or ONLY_A_TOPIC.search(question):
        return GENERAL_SAMPLE
    return DIRECT_SAMPLE


def comparison_start(question):
    """Return the table heading with both names, so the model fills in the right table."""
    match = TWO_THINGS.search(question)
    if not match:
        return ""
    first = match["a"] or match["b"]
    second = match["c"]
    first, second = (name[0].upper() + name[1:] for name in (first, second))
    return f"**Differences:**\n\n| | {first} | {second} |\n|---|---|---|\n| Meaning |"


def build_subject_prompt(question):
    """Return the prompt and the first words of the answer."""
    if WRITING_TASK.search(question):
        return WRITING_PROMPT.format(question=question), ""
    sample = find_sample(question)
    if sample is COMPARE_SAMPLE:
        answer_start = comparison_start(question)
        return f"{sample}\n\nQuestion: {question}\n\nAnswer:\n{answer_start}", answer_start
    # "Solution:" makes the model think of a maths problem, so it is not used here.
    if sample in (DIRECT_SAMPLE, WORD_PROBLEM_SAMPLE, LIST_SAMPLE, GENERAL_SAMPLE):
        return f"{sample}\n\nQuestion: {question}\n\nAnswer:\n", ""
    needs_definition = sample is MATHS_SAMPLE and ASKS_MEANING.search(question)
    answer_start = "**Definition:**" if needs_definition else ""
    prompt = f"{sample}\n\nQuestion: {question}\n\nSolution:\n{answer_start}"
    return prompt, answer_start
