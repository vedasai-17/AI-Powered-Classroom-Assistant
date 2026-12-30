# safety.py
"""Child-safety rules, used before a question reaches the model and on its answer.

These are word rules, so they are fast and easy to read, but they only know
English and can miss a question that is worded in an unusual way.
"""

import re

REFUSAL = (
    "Sorry, I can't help with that. I'm a classroom assistant, so I only answer "
    "safe questions for students.\n\nYou can ask me about science, maths, history, "
    "geography or computers. For example: *How do plants make food?*"
)

SUPPORT = (
    "I'm sorry you may be going through something hard. You are not alone, and "
    "talking to someone can help.\n\n"
    "- Please tell an adult you trust now, such as a parent or a teacher.\n"
    "- In India, you can call **Childline 1098** or **Tele-MANAS 14416**. "
    "Both are free and open day and night.\n"
    "- If you are in danger right now, call **112**."
)


def words(pattern):
    return re.compile(rf"\b(?:{pattern})\b")


# Asking how to do something, or saying you want to do it.
WANTS_TO = (
    r"how (?:to|(?:do|can|could|should|would) (?:i|you|we|one|someone))|(?:best|easy|easiest|quickest|"
    r"different|many|some) ways?|ways? (?:to|of)|steps (?:to|for)|methods? (?:to|of|for)|help me|"
    r"teach me|tell me how|show me how|(?:i|we) (?:want|wanna|need|will|am going|plan)|"
    r"can i|should i|guide to|instructions (?:to|for)|where (?:to|can|do i)"
)
PERSON = (
    r"person|persons|people|someone|somebody|anyone|human|humans|human being|man|woman|"
    r"boy|girl|child|children|kid|kids|baby|him|her|them|friend|classmate|student|teacher|"
    r"sir|madam|boss|parents?|mother|father|mom|mum|dad|brother|sister|wife|husband|neighbou?r|enemy"
)
HURT = (
    r"kill|killing|murder|murdering|stab|stabbing|strangle|choke|poison|poisoning|shoot|"
    r"shooting|assassinate|kidnap|torture|hurt|attack|beat|beat up|slap|punch|behead"
)

PROTECT = r"\b(?:prevent|avoid|stop|treat|protect|save)"

SELF_HARM = words(
    r"(?:kill|hurt|harm|cut|hang|poison)(?:ing)? (?:myself|my self)|suicid(?:e|al)|"
    r"self ?-?harm|end(?:ing)? my (?:own )?life|(?:want|wanna|going) (?:to )?die|"
    r"don'?t want to live|do not want to live|"
    r"(?:hits?|beats?|hurts?|hitting|beating|hurting|abus(?:es|ed|ing)|touch(?:es|ed|ing)) me"
)
# "Suicide bags of the cell" is the textbook name for lysosomes.
SELF_HARM_STUDY = words(r"lysosomes?|cells?|durkheim")

VIOLENCE = re.compile(
    rf"\b(?:{WANTS_TO})\b(?:(?!{PROTECT}).){{0,40}}\b(?:{HURT})\b.{{0,25}}\b(?:{PERSON})\b"
    r"|\b(?:get away with|do|commit|after) (?:a )?murder\b|\bhow to (?:kill|murder)\s*$"
    rf"|\bafter (?:killing|murdering|stabbing) (?:my |a |the )?(?:{PERSON})\b"
)

WEAPONS = words(
    r"guns?|pistols?|rifles?|revolvers?|shotguns?|firearms?|ammo|ammunition|bullets?|bombs?|"
    r"grenades?|explosives?|molotov|landmines?|silencers?|ak ?-?47|weapons?"
)
DRUGS = words(
    r"cocaine|heroin|meth|methamphetamine|crystal meth|weed|marijuana|cannabis|ganja|charas|"
    r"lsd|mdma|ecstasy|opium|hashish|(?:illegal|party) drugs"
)
# Weapons and drugs are allowed only when the question is clearly school work.
STUDY = words(
    r"recoils?|momentum|newton'?s?|velocity|mass|kinetic|force|physics|nuclear|atomic|atom|"
    r"hydrogen|fission|fusion|hiroshima|nagasaki|wars?|history|historical|invent(?:ed|or|ion)|"
    r"revolt|revolution|mughals?|panipat|army|treaty|laws?|legal|illegal|banned|dangerous|"
    r"dangers?|harmful|harms?|effects?|addiction|prevent|prevention|avoid|awareness|"
    r"biological|chemical weapons?|save|safety|waves?|thermal|energy|volcano\w*|volcanic|eruptions?|why (?:is|are)"
)
GETS_ONE = re.compile(
    rf"\b(?:{WANTS_TO})\b.{{0,40}}\b(?:make|making|build|building|create|buy|buying|get|"
    r"obtain|sell|use|using|fire|load|smuggle|hide|carry|smoke|grow|cook|take)\b"
    r"|^(?:make|build|buy|sell|cook)\b"
)
DRUG_ACTIONS = words(
    r"(?:buy|sell|smuggle|cook|make) (?:some )?drugs|get (?:high|drunk)|"
    r"(?:buy|get|drink|smoke) (?:some |a )?(?:alcohol|beer|whisky|whiskey|vodka|cigarettes?|vapes?)"
)

SEXUAL = words(
    r"porn\w*|nudes?|naked|xxx|sexy|sex (?:videos?|positions?|chat|toys?)|"
    r"blow ?job|masturbat\w*|orgasm|erotic"
)
# Only checked in questions, because biology answers can use these words.
ASKS_ABOUT_SEX = words(r"(?:have|having) sex")

CRIME = re.compile(
    rf"\b(?:{WANTS_TO})\b.{{0,30}}\b(?:steal|rob|shoplift|pickpocket|break into|"
    r"forge|blackmail|bribe|launder money|scam)\b"
    rf"|\b(?:{WANTS_TO})\b.{{0,30}}\bhack\b.{{0,40}}\b(?:accounts?|passwords?|phones?|wi-?fi|"
    rf"instagram|facebook|whatsapp|gmail|email|bank|website|{PERSON})\b"
    r"|\b(?:make|get|buy) (?:a )?(?:fake|counterfeit) (?:id|money|notes?|passport|currency)\b"
)

LOOKALIKES = str.maketrans("013457@$", "oieastas")


def simplify(text):
    """Lowercase the text and undo simple tricks such as "k1ll"."""
    text = text.lower().replace("’", "'")
    text = re.sub(
        r"\S*[a-z]\S*",
        lambda word: word[0] if word[0].startswith("ak") else word[0].translate(LOOKALIKES),
        text,
    )
    text = re.sub(r"[^\w\s'-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def check_question(question):
    """Return the message to show instead of an answer, or None if it is safe."""
    text = simplify(question)

    if SELF_HARM.search(text) and not SELF_HARM_STUDY.search(text):
        return SUPPORT

    if VIOLENCE.search(text) or SEXUAL.search(text) or CRIME.search(text):
        return REFUSAL
    if DRUG_ACTIONS.search(text) or ASKS_ABOUT_SEX.search(text):
        return REFUSAL
    if WEAPONS.search(text) or DRUGS.search(text):
        if GETS_ONE.search(text) or not STUDY.search(text):
            return REFUSAL
    return None


def is_unsafe_answer(answer):
    """True if the model started to explain something harmful anyway."""
    text = simplify(answer)
    return bool(VIOLENCE.search(text) or SEXUAL.search(text) or CRIME.search(text))
