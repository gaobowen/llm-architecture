"""Eight fixed train demonstrations and OpenAI's GSM8K answer convention."""

import json
import re

# Follow grade_school_math/dataset.py: first marked number, drop commas, compare strings.
ANSWER = re.compile(r"#### (-?[0-9.,]+)")
NUMBER = re.compile(r"-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")
SHOTS = 8
STOPS = ("\nQuestion:", "\nQ:")


def extract(text):
    match = ANSWER.search(text)
    return match.group(1).replace(",", "") if match else None


def question(row):
    return f"Question: {row['question']}\nAnswer:"


def examples(raw):
    with (raw / "gsm8k-train.jsonl").open() as f:
        demos = [json.loads(next(f)) for _ in range(SHOTS)]
    prefix = ""
    for demo in demos:
        answer = re.sub(r"<<.*?>>", "", demo["answer"])
        prefix += f"{question(demo)} {answer}\n\n"
    with (raw / "gsm8k-test.jsonl").open() as f:
        for i, row in enumerate(map(json.loads, f)):
            target = extract(row["answer"])
            if not target:
                raise ValueError(f"Invalid GSM8K reference at index {i}")
            yield f"GSM8K/{i}", prefix + question(row), target


def score(text, target):
    marked = extract(text)
    numbers = NUMBER.findall(text)
    last = numbers[-1].replace(",", "") if numbers else None
    return {
        "answer": marked,
        "correct": marked == target,
        "last_number": last,
        "last_number_correct": last == target,
    }


def summarize(rows):
    n = len(rows)
    correct = sum(row["correct"] for row in rows)
    extracted = sum(row["answer"] is not None for row in rows)
    last_correct = sum(row["last_number_correct"] for row in rows)
    return {
        "correct": correct,
        "exact_match_pct": 100 * correct / n,
        "extracted": extracted,
        "extraction_pct": 100 * extracted / n,
        "last_number_correct": last_correct,
        "last_number_pct": 100 * last_correct / n,
    }
