# maths_solver.py
"""Solve basic sums with Python, because a small language model calculates badly.

Each function below handles one kind of question. It returns the answer, or None
if the question is something else.
"""

import ast
import math
import re
from fractions import Fraction
from statistics import median

LARGEST = 10**12
NUM = r"(-?\d+(?:\.\d+)?)"


def show(value):
    """5 -> 5, 5/2 -> 2.5, 10/3 -> 10/3 (about 3.3333)"""
    value = Fraction(value)
    if value.denominator == 1:
        return str(value.numerator)
    decimal = f"{float(value):.4f}".rstrip("0")
    if Fraction(decimal) == value:
        return decimal
    return f"{value.numerator}/{value.denominator} (about {decimal})"


def numbers_in(text):
    return [Fraction(n) for n in re.findall(r"-?\d+(?:\.\d+)?", text)]


def whole_numbers_in(text):
    numbers = numbers_in(text)
    if numbers and all(n.denominator == 1 and 0 < n <= LARGEST for n in numbers):
        return [int(n) for n in numbers]
    return []


def prime_factors(n):
    factors, divisor = [], 2
    while divisor * divisor <= n:
        while n % divisor == 0:
            factors.append(divisor)
            n //= divisor
        divisor += 1
    return factors + ([n] if n > 1 else [])


# ---------- Expressions and equations ----------
# A side such as 2x + 3 is stored as its coefficients: [3, 2] means 3 + 2x.

def add(p, q, sign=1):
    size = max(len(p), len(q))
    p, q = p + [0] * (size - len(p)), q + [0] * (size - len(q))
    return [a + sign * b for a, b in zip(p, q)]


def multiply(p, q):
    result = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            result[i + j] += a * b
    return result


def trim(p):
    while len(p) > 1 and p[-1] == 0:
        p = p[:-1]
    return p


def coefficients(node):
    """Work out one side of an equation from its syntax tree."""
    if isinstance(node, ast.Constant):
        return [Fraction(str(node.value))]
    if isinstance(node, ast.Name):
        return [Fraction(0), Fraction(1)]
    if isinstance(node, ast.UnaryOp):
        value = coefficients(node.operand)
        return [-a for a in value] if isinstance(node.op, ast.USub) else value
    left, right = coefficients(node.left), trim(coefficients(node.right))
    if isinstance(node.op, ast.Add):
        return add(left, right)
    if isinstance(node.op, ast.Sub):
        return add(left, right, sign=-1)
    if isinstance(node.op, ast.Mult):
        return multiply(left, right)
    if len(right) > 1:
        raise ValueError("x below a line or in a power")
    if isinstance(node.op, ast.Div):
        return [a / right[0] for a in left]
    power = int(right[0])
    if power != right[0] or not 0 <= power <= 20:
        raise ValueError("power too large")
    result = [Fraction(1)]
    for _ in range(power):
        result = multiply(result, left)
    return result


def read_side(text):
    text = text.replace("^", "**")
    text = re.sub(r"(?<=[\da-z)])\s*(?=[a-z(])", "*", text)  # 2x -> 2*x, 3(4) -> 3*(4)
    text = re.sub(r"\b0+(?=\d)", "", text)
    return trim(coefficients(ast.parse(text.strip(), mode="eval").body))


SPOKEN_SIGNS = {
    r"\bplus\b|\badded to\b": "+", r"\bminus\b": "-",
    r"\btimes\b|\bmultiplied by\b|\binto\b|×": "*", r"\bdivided by\b|÷": "/",
    r"\bequals?\b|\bis equal to\b": "=", "²": "^2", "³": "^3", "−|–": "-",
    r"(?<=\d)\s*x\s*(?=\d)": "*",
}
START_WORDS = re.compile(
    r"^(?:please|can you|what(?:'s| is| are)|how much is|calculate|compute|find|solve|evaluate|"
    r"simplify|work out|answer|the|value of|roots of|equation|quadratic|linear|sum|if|for [a-z]|"
    r"for|in|:|,)\s*"
)
END_WORDS = re.compile(r"[\s,.?:=]*(?:for [a-z]|(?:then )?(?:find|what is) (?:the value of )?[a-z])?[\s.?=]*$")


def solve_expression(question):
    text = question.lower()
    for words, sign in SPOKEN_SIGNS.items():
        text = re.sub(words, sign, text)
    while START_WORDS.match(text):
        text = START_WORDS.sub("", text, count=1)
    text = END_WORDS.sub("", text)
    letters = set(re.findall(r"[a-z]", text))
    signs = r"[\d\sa-z+*/^().=-]+"
    if len(text) > 80 or len(letters) > 1 or not re.fullmatch(signs, text):
        return None
    if re.search(r"[a-z]{2}", text) or not re.search(r"\d", text) or not re.search(r"[+*/^=(-]", text[1:]):
        return None

    sides = text.split("=")
    try:
        values = [read_side(side) for side in sides]
    except ZeroDivisionError:
        return "This has no answer, because we cannot divide by 0."
    except (ValueError, SyntaxError, AttributeError, OverflowError):
        return None
    neat = text.strip().replace("**", "^").replace("*", "×").replace("/", "÷")
    neat = re.sub(r"\s*([+×÷=])\s*", r" \1 ", neat)
    if len(sides) == 1 and not letters:
        return f"{neat} = **{show(values[0][0])}**"
    if len(sides) != 2 or not letters:
        return None
    return solve_equation(neat, trim(add(values[0], values[1], sign=-1)), letters.pop())


def solve_equation(neat, p, x):
    if len(p) == 1:
        return "This is true for every value." if p[0] == 0 else "This equation has no solution."
    if len(p) == 2:
        b, a = p
        steps = [f"Write the equation: {neat}"]
        steps.append(f"Move the numbers to one side and {x} to the other: {show(a)}{x} = {show(-b)}")
        steps.append(f"Divide both sides by {show(a)}: {x} = {show(-b / a)}")
        lines = "\n".join(f"{i}. {step}" for i, step in enumerate(steps, start=1))
        return f"{lines}\n\n**Answer:** {x} = {show(-b / a)}"
    if len(p) == 3:
        c, b, a = p
        d = b * b - 4 * a * c
        start = (
            f"1. Compare with a{x}² + b{x} + c = 0: a = {show(a)}, b = {show(b)}, c = {show(c)}\n"
            f"2. Find D = b² - 4ac = {show(d)}\n"
            f"3. Use {x} = (-b ± √D) / 2a\n\n**Answer:** "
        )
        if d < 0:
            return start + "There is no real solution, because D is less than 0."
        root = math.isqrt(d.numerator) if d.denominator == 1 else 0
        root = Fraction(root) if root * root == d else Fraction(f"{math.sqrt(d):.6f}")
        about = "" if root * root == d else "about "
        answers = sorted({(-b + root) / (2 * a), (-b - root) / (2 * a)}, reverse=True)
        shown = [show(n) if not about else f"{float(n):.4f}" for n in answers]
        return start + " or ".join(f"{x} = {about}{n}" for n in shown)
    return None


# ---------- Named sums ----------

def sums_in_words(q):
    match = re.search(rf"^\W*(add|subtract|multiply|divide) {NUM} (?:and|to|from|by|with|,) {NUM}\W*$", q)
    if match:
        name, a, b = match[1], Fraction(match[2]), Fraction(match[3])
        if " from " in q or (name == "add" and " to " in q):
            a, b = b, a  # "subtract 3 from 10" is 10 - 3
        if name == "divide" and b == 0:
            return "This has no answer, because we cannot divide by 0."
        sign, result = {
            "add": ("+", a + b), "subtract": ("-", a - b), "multiply": ("×", a * b),
            "divide": ("÷", a / b if b else 0),
        }[name]
        return f"{show(a)} {sign} {show(b)} = **{show(result)}**"
    match = re.search(rf"\b(half|double|twice|triple|quarter|one[- ]fourth|one[- ]third)(?: of)? {NUM}\W*$", q)
    if match:
        size = {"half": Fraction(1, 2), "double": 2, "twice": 2, "triple": 3, "one-third": Fraction(1, 3)}
        times = size.get(match[1].replace(" ", "-"), Fraction(1, 4))
        n = Fraction(match[2])
        work = f"{show(n)} × {times}" if times > 1 else f"{show(n)} ÷ {1 / times}"
        return f"{work} = **{show(n * times)}**"
    match = re.search(r"\b(a|one|\d+) dozens?\W*$", q)
    if match:
        n = int(match[1]) if match[1].isdigit() else 1
        return f"1 dozen = 12, so {n} dozen = **{n * 12}**"
    match = re.search(rf"\b(greater|bigger|larger|smaller)\b\D*{NUM} (?:or|and|,) {NUM}\W*$", q)
    if match:
        a, b = Fraction(match[2]), Fraction(match[3])
        if a == b:
            return "Both numbers are equal."
        return f"**{show(min(a, b) if match[1] == 'smaller' else max(a, b))}** is {match[1]}."
    return None


def areas(q):
    match = re.search(r"\b(area|perimeter|circumference) of (?:an? |the )?(rectangle|square|circle|triangle)\b", q)
    numbers = [abs(n) for n in numbers_in(q)]
    if not match or not numbers:
        return None
    name, shape = match.groups()
    a = show(numbers[0])
    if shape == "circle" and len(numbers) == 1:
        r = numbers[0] / 2 if "diameter" in q else numbers[0]
        start = f"r = {a} ÷ 2 = {show(r)}\n\n" if "diameter" in q else ""
        if name == "area":
            return f"{start}Area = πr² = π × {show(r)}² = **about {math.pi * float(r) ** 2:.2f}** square units"
        return f"{start}Circumference = 2πr = 2 × π × {show(r)} = **about {2 * math.pi * float(r):.2f}** units"
    if shape == "square" and len(numbers) == 1 and name != "circumference":
        n = numbers[0]
        return (f"Area = side × side = {a} × {a} = **{show(n * n)}** square units" if name == "area"
                else f"Perimeter = 4 × side = 4 × {a} = **{show(4 * n)}** units")
    if len(numbers) != 2:
        return None
    b, product = show(numbers[1]), numbers[0] * numbers[1]
    if shape == "rectangle" and name == "area":
        return f"Area = length × breadth = {a} × {b} = **{show(product)}** square units"
    if shape == "rectangle" and name == "perimeter":
        return f"Perimeter = 2 × (length + breadth) = 2 × ({a} + {b}) = **{show(2 * sum(numbers))}** units"
    if shape == "triangle" and name == "area" and "base" in q and "height" in q:
        return f"Area = ½ × base × height = ½ × {a} × {b} = **{show(product / 2)}** square units"
    return None


def percentages(q):
    match = re.search(rf"{NUM}\s*(?:%|percent(?:age)?) of (?:rs\.? ?|₹)?{NUM}\W*$", q)
    if match:
        part, whole = map(Fraction, match.groups())
        return f"{show(part)}% of {show(whole)} = {show(part)}/100 × {show(whole)} = **{show(part * whole / 100)}**"
    match = re.search(rf"{NUM} is (?:what|how much|how many) (?:%|percent(?:age)?) of {NUM}", q) or re.search(
        rf"what (?:%|percent(?:age)?) (?:of (?P<whole>\d+) is (?P<part>\d+))", q)
    if match:
        groups = match.groupdict()
        part, whole = (groups["part"], groups["whole"]) if groups else match.groups()
        if Fraction(whole) == 0:
            return None
        return f"{part}/{whole} × 100 = **{show(Fraction(part) / Fraction(whole) * 100)}%**"
    match = re.search(rf"(increase|decrease) {NUM} by {NUM}\s*(?:%|percent)", q)
    if match:
        whole, part = Fraction(match[2]), Fraction(match[3])
        change = whole * part / 100
        total = whole + change if match[1] == "increase" else whole - change
        sign = "+" if match[1] == "increase" else "-"
        return f"{show(part)}% of {show(whole)} is {show(change)}.\n\n{show(whole)} {sign} {show(change)} = **{show(total)}**"
    return None


def lcm_and_hcf(q):
    names = re.findall(r"\b(lcm|hcf|gcd|least common multiple|highest common factor)\b", q)
    numbers = whole_numbers_in(q)
    if not names or len(numbers) < 2:
        return None
    lines = [f"- {n} = {' × '.join(map(str, prime_factors(n))) or 1}" for n in numbers]
    shown = " and ".join(map(str, numbers)) if len(numbers) == 2 else ", ".join(map(str, numbers))
    answers = []
    if any(name in ("lcm", "least common multiple") for name in names):
        answers.append(f"**LCM of {shown} = {math.lcm(*numbers)}** (take every factor the most times it appears)")
    if any(name in ("hcf", "gcd", "highest common factor") for name in names):
        answers.append(f"**HCF of {shown} = {math.gcd(*numbers)}** (take only the factors found in all)")
    return "**Prime factors:**\n" + "\n".join(lines) + "\n\n" + "\n\n".join(answers)


def powers_and_roots(q):
    match = re.search(rf"(square|cube) root of {NUM}\W*$|√\s*{NUM}\W*$", q)
    if match:
        cube, n = match[1] == "cube", Fraction(match[2] or match[3])
        name, power = ("cube root", 3) if cube else ("square root", 2)
        if n < 0:
            return None
        root = round(float(n) ** (1 / power), 6)
        exact = Fraction(str(root)) ** power == n
        shown = show(Fraction(str(root))) if exact else f"{root:.4f}"
        why = f", because {' × '.join([shown] * power)} = {show(n)}" if exact else ""
        return f"The {name} of {show(n)} is {'' if exact else 'about '}**{shown}**{why}."
    match = re.search(rf"\b(square|cube) of {NUM}\W*$", q) or re.search(rf"{NUM} (squared|cubed)\W*$", q)
    if match:
        n = Fraction(next(g for g in match.groups() if re.match(r"-?\d", g)))
        power = 3 if "cube" in match[0] else 2
        return f"{' × '.join([show(n)] * power)} = **{show(n ** power)}**"
    match = re.search(r"factorial of (\d{1,2})\b|\b(\d{1,2})(?:!| factorial)", q)
    if match and int(match[1] or match[2]) <= 20:
        n = int(match[1] or match[2])
        return f"{n}! = **{math.factorial(n)}**"
    return None


def kinds_of_number(q):
    match = re.search(r"\bis (\d+) (?:an? )?(prime|even|odd|composite)\b", q)
    if match and int(match[1]) <= LARGEST:
        n, kind = int(match[1]), match[2]
        if kind in ("even", "odd"):
            real = "even" if n % 2 == 0 else "odd"
            why = f"{n} ÷ 2 leaves {'no remainder' if real == 'even' else 'remainder 1'}"
        else:
            factors = prime_factors(n)
            real = "prime" if len(factors) == 1 else "composite" if n > 1 else "neither prime nor composite"
            why = "it can be divided only by 1 and itself" if real == "prime" else (
                f"{n} = {' × '.join(map(str, factors))}" if n > 1 else "a prime number has exactly two factors")
        return f"**{'Yes' if real == kind else 'No'}.** {n} is {real}, because {why}."
    match = re.search(r"\b(prime )?factors of (\d{1,7})\W*$", q)
    if match and int(match[2]) > 0:
        n = int(match[2])
        if match[1]:
            return f"{n} = **{' × '.join(map(str, prime_factors(n))) or 1}**"
        return f"Factors of {n}: **{', '.join(str(i) for i in range(1, n + 1) if n % i == 0)}**"
    match = re.search(r"multiples of (\d{1,6})\W*$", q)
    if match:
        n = int(match[1])
        return f"First 10 multiples of {n}: **{', '.join(str(n * i) for i in range(1, 11))}**"
    return None


def groups_of_numbers(q):
    numbers = numbers_in(q)
    if len(numbers) < 2 or re.search(r"\d\s*(?:km|kg|m|cm|years?|marks|%|rs)\b|\bfirst\b|\bfrom\b|\bto \d", q):
        return None
    if re.search(r"\b(?:ascending|increasing|smallest to|descending|decreasing|largest to)\b", q):
        down = bool(re.search(r"descending|decreasing|largest to", q))
        return "**" + ", ".join(show(n) for n in sorted(numbers, reverse=down)) + "**"
    plus = " + ".join(show(n) for n in numbers)
    match = re.search(
        r"\b(average|mean|median|sum|product|difference|largest|greatest|biggest|smallest)\b"
        r"(?: number| value)?(?: of| between| among| in|:)[\s\d.,and&:the numbers-]+\W*$", q)
    if not match:
        return None
    name = match[1]
    if name in ("average", "mean"):
        total = sum(numbers)
        return f"({plus}) ÷ {len(numbers)} = {show(total)} ÷ {len(numbers)} = **{show(total / len(numbers))}**"
    if name == "median":
        return f"In order: {', '.join(show(n) for n in sorted(numbers))}\n\nThe middle value is **{show(median(numbers))}**."
    if name == "sum":
        return f"{plus} = **{show(sum(numbers))}**"
    if name == "product":
        return f"{' × '.join(show(n) for n in numbers)} = **{show(math.prod(numbers))}**"
    if name == "difference":
        big, small = max(numbers[:2]), min(numbers[:2])
        return f"{show(big)} - {show(small)} = **{show(big - small)}**" if len(numbers) == 2 else None
    return f"The {name} number is **{show(min(numbers) if name == 'smallest' else max(numbers))}**."


UNITS = {  # name: (kind, size in the smallest unit of that kind)
    "mm": ("length", 1), "cm": ("length", 10), "m": ("length", 1000), "km": ("length", 10**6),
    "mg": ("mass", 1), "g": ("mass", 1000), "kg": ("mass", 10**6),
    "ml": ("volume", 1), "l": ("volume", 1000),
    "second": ("time", 1), "minute": ("time", 60), "hour": ("time", 3600), "day": ("time", 86400),
    "week": ("time", 604800),
}
UNIT_NAMES = {
    "millimetre": "mm", "millimeter": "mm", "centimetre": "cm", "centimeter": "cm", "metre": "m",
    "meter": "m", "kilometre": "km", "kilometer": "km", "milligram": "mg", "gram": "g",
    "kilogram": "kg", "kilo": "kg", "millilitre": "ml", "milliliter": "ml", "litre": "l", "liter": "l",
    "sec": "second", "min": "minute", "hr": "hour",
}


def find_unit(word):
    for name in (word, word.removesuffix("s")):
        name = UNIT_NAMES.get(name, name)
        if name in UNITS:
            return name
    return None


def unit_change(q):
    match = re.search(rf"^\W*(?:convert |change |what is |how much is )?{NUM} ?([a-z]+) (?:to|into|in) ([a-z]+)\W*$", q)
    if match:
        amount, old, new = Fraction(match[1]), find_unit(match[2]), find_unit(match[3])
    else:
        match = re.search(r"how many ([a-z]+) (?:are |is )?(?:there )?(?:in|make) (an?|one|\d+) ([a-z]+)\W*$", q)
        if not match:
            return None
        amount = Fraction(match[2]) if match[2].isdigit() else Fraction(1)
        old, new = find_unit(match[3]), find_unit(match[1])
    if not old or not new or UNITS[old][0] != UNITS[new][0]:
        return None
    result = amount * UNITS[old][1] / UNITS[new][1]
    def name(unit, n):
        return unit + ("s" if len(unit) > 2 and n != 1 else "")
    return f"{show(amount)} {name(old, amount)} = **{show(result)} {name(new, result)}**"


ROMAN = [(1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"),
         (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]


def to_roman(n):
    text = ""
    for value, letters in ROMAN:
        text += letters * (n // value)
        n %= value
    return text


def small_facts_about_numbers(q):
    numbers = whole_numbers_in(q)
    if "roman" in q:
        if len(numbers) == 1 and numbers[0] < 4000:
            return f"{numbers[0]} in Roman numerals is **{to_roman(numbers[0])}**."
        return None
    match = re.search(r"\b(after|before) (?:the )?(?:number )?(\d+)\W*$", q)
    if match and re.search(r"\bnumber|\bcomes?\b", q):
        return f"**{int(match[2]) + (1 if match[1] == 'after' else -1)}** comes just {match[1]} {match[2]}."
    match = re.search(r"\b(\d+)/(\d+) (?:as|to|into|in) (?:an? )?(decimal|percent)", q)
    if match and int(match[2]):
        value = Fraction(int(match[1]), int(match[2]))
        if match[3] == "decimal":
            return f"{match[1]} ÷ {match[2]} = **{show(value).split('about ')[-1].rstrip(')')}**"
        return f"{match[1]}/{match[2]} × 100 = **{show(value * 100)}%**"
    return None


SOLVERS = [sums_in_words, areas, percentages, lcm_and_hcf, powers_and_roots, kinds_of_number, unit_change,
           small_facts_about_numbers, groups_of_numbers, solve_expression]


def solve_maths(question):
    """Return the solved sum, or None if the model should answer."""
    text = question.lower().strip()
    # 1,25,000 is one number, but "average of 100,200,300" has three.
    if not re.search(r"\b(?:average|mean|median|sum|product|arrange|order|of|lcm|hcf)\b", text):
        text = re.sub(r"\b\d{1,3}(?:,\d{2,3})*,\d{3}\b", lambda m: m[0].replace(",", ""), text)
    if not re.search(r"\d", text) and not re.search(r"how many|\b(?:a|one) dozen", text):
        return None
    if len(text) > 150 or re.search(r"\b(?:explain|why|prove)\b", text):
        return None
    for solver in SOLVERS:
        answer = solver(text)
        if answer:
            return answer
    return None
