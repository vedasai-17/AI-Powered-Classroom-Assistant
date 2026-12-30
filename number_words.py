# number_words.py
"""Write a number in English words with fixed rules, not with the model."""

import re

ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()

INTERNATIONAL = [(10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")]
INDIAN = [(10**7, "crore"), (10**5, "lakh"), (1000, "thousand"), (100, "hundred")]
LARGEST = 10**12  # numbers from here on go to the model

# "17 in words", "spell 17", "number name of 17", but not "explain it in 100 words"
ASKS_WORDS = re.compile(
    r"\bin (?:english |the )?(?:words?|letters)\b|\bspell(?:ing)?\b|\bnumber names?\b|"
    r"\bwords? (?:form|for)\b",
    re.IGNORECASE,
)
OTHER_TASK = re.compile(r"[=+*/×÷^]|\b(?:explain|describe|summari[sz]e|solve)\b", re.IGNORECASE)
NUMBER = re.compile(r"(?<![\w.,])\d[\d,]*(?:\.\d+)?(?!\w)")


def number_to_words(n, units=INTERNATIONAL):
    if n < 20:
        return ONES[n]
    if n < 100:
        tens, ones = divmod(n, 10)
        return TENS[tens] + (f"-{ONES[ones]}" if ones else "")
    # Take the largest unit that fits, then write the rest in the same way.
    size, name = next(unit for unit in units if n >= unit[0])
    count, rest = divmod(n, size)
    words = f"{number_to_words(count, units)} {name}"
    if rest:
        joiner = " and " if rest < 100 else " "
        words += joiner + number_to_words(rest, units)
    return words


def answer_number_in_words(question):
    """Return the number in words, or None if the question asks something else."""
    if not ASKS_WORDS.search(question) or OTHER_TASK.search(question):
        return None
    numbers = NUMBER.findall(question)
    if len(numbers) != 1:
        return None

    whole, _, decimals = numbers[0].rstrip(",").replace(",", "").partition(".")
    n = int(whole)
    if n >= LARGEST:
        return None
    ending = " point " + " ".join(ONES[int(d)] for d in decimals) if decimals else ""
    words = number_to_words(n) + ending
    indian = number_to_words(n, INDIAN) + ending
    shown = numbers[0].rstrip(",")
    if words == indian:
        return f"{shown} in words is **{words}**."
    return f"{shown} in words:\n\n- **Indian system:** {indian}\n- **International system:** {words}"
