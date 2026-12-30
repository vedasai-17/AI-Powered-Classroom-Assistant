"""Loads the dataset and splits it into training, validation and test rows."""
import json
import random


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def split_by_question(rows, seed=42):
    """Split 80% / 10% / 10% by question.

    All the modes of one question go into the same part, so a test question
    is never seen in training, not even in another mode.
    """
    questions = sorted({row["instruction"] for row in rows})
    random.Random(seed).shuffle(questions)
    part = len(questions) // 10
    test_questions = set(questions[:part])
    val_questions = set(questions[part : 2 * part])

    train, val, test = [], [], []
    for row in rows:
        if row["instruction"] in test_questions:
            test.append(row)
        elif row["instruction"] in val_questions:
            val.append(row)
        else:
            train.append(row)
    return train, val, test
