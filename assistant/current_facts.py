# current_facts.py
"""Who holds a post right now. The model is offline and guesses these wrong.

Update INDIA and CHECKED when a post changes.
"""

import re

CHECKED = "December 2026"
INDIA = {
    "vice president": "C. P. Radhakrishnan",
    "president": "Droupadi Murmu",
    "prime minister": "Narendra Modi",
}

POST = (
    r"(?:vice[ -]?president|president|prime minister|chief minister|\w+ minister|governor|"
    r"captain|ceo|chief justice|king|queen)"
)
ASKS_WHO_NOW = re.compile(
    rf"\b(?:who(?:'?s| is)|name(?: of)?) (?:the |our )?(?:[\w']+ ){{0,2}}{POST}\b"
    rf"|\bwho (?:the )?(?:current|present) {POST}\b",
    re.IGNORECASE,
)
ABOUT_THE_PAST = re.compile(
    r"\b(?:first|second|third|last|former|previous|past|was|were|during|before|after|\d{4})\b",
    re.IGNORECASE,
)
CANNOT_LOOK_UP = (
    "I work offline, so I can't look up who holds this post now. Please check a "
    "recent news source or an official website."
)


def answer_current_fact(question):
    """Return an answer about a current post, or None for any other question."""
    question = question.replace("’", "'")
    if not ASKS_WHO_NOW.search(question) or ABOUT_THE_PAST.search(question):
        return None
    text = question.lower().replace("vice-president", "vice president")
    if re.search(r"\b(?:india|indian|our)\b", text):
        for post, name in INDIA.items():
            if re.search(rf"\b{post}\b", text):
                title = post.title()
                return f"The {title} of India is **{name}**.\n\n*Last checked: {CHECKED}.*"
    return CANNOT_LOOK_UP
