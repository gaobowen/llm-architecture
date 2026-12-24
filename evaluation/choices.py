"""Zero-shot continuation choices, following the lm-evaluation-harness task templates."""

import math
import re
from collections import Counter
from statistics import mean

TASKS = ("hellaswag", "piqa", "arc_easy", "winogrande")


def clean(text):
    return re.sub(r"\[.*?\]", "", text.strip().replace(" [title]", ". ")).replace("  ", " ")


def format_question(task, row):
    if task == "winogrande":
        before, after = row["sentence"].split("_")
        options = (row["option1"], row["option2"])
        return int(row["answer"]) - 1, [(before + name, after.strip()) for name in options]
    if task == "hellaswag":
        ctx = row["ctx_a"] + " " + row["ctx_b"].capitalize()
        prefix = clean(row["activity_label"] + ": " + ctx)
        choices = [clean(s) for s in row["endings"]]
        gold = int(row["label"])
    elif task == "piqa":
        prefix = f"Question: {row['goal']}\nAnswer:"
        choices = [row["sol1"], row["sol2"]]
        gold = int(row["label"])
    elif task == "arc_easy":
        prefix = f"Question: {row['question']}\nAnswer:"
        choices = row["choices"]["text"]
        gold = row["choices"]["label"].index(row["answerKey"])
    else:
        raise ValueError(f"Unknown task: {task}")
    return gold, [(prefix, c) for c in choices]


def encode_choice(tokenizer, context, text):
    # Move any trailing space to the continuation, then tokenize jointly to preserve BPE.
    prefix = context.rstrip()
    ids = tokenizer.encode(context + " " + text, add_special_tokens=False).ids
    head = tokenizer.encode(prefix, add_special_tokens=False).ids
    if not text or not head or ids[: len(head)] != head or len(ids) <= len(head):
        raise ValueError("Invalid continuation or ambiguous token boundary")
    return {"ids": ids, "start": len(head), "chars": len(text)}


def prepare_question(tokenizer, task, index, row):
    gold, pairs = format_question(task, row)
    if not 0 <= gold < len(pairs) or len(pairs) < 2:
        raise ValueError("Invalid choice label")
    items = [encode_choice(tokenizer, prefix, text) for prefix, text in pairs]
    return {"index": index, "gold": gold, "choices": items}


def classify(question, ll):
    options = question["choices"]
    if len(ll) != len(options) or not all(math.isfinite(x) and x <= 0 for x in ll):
        raise ValueError("Expected one finite log-likelihood per choice")
    chars = [item["chars"] for item in options]
    tokens = [len(item["ids"]) - item["start"] for item in options]
    norm = [v / n for v, n in zip(ll, chars, strict=True)]
    return {
        "index": question["index"],
        "gold": question["gold"],
        "log_likelihood": ll,
        "chars": chars,
        "tokens": tokens,
        "pred": ll.index(max(ll)),
        "pred_norm": norm.index(max(norm)),
        "tie": ll.count(max(ll)) > 1,
        "tie_norm": norm.count(max(norm)) > 1,
    }


def summarize(task, rows):
    n = len(rows)
    if [r["index"] for r in rows] != list(range(n)) or not n:
        raise ValueError("Missing, duplicated or unordered question IDs")
    result = {
        "examples": n,
        "options": sum(len(x["tokens"]) for x in rows),
        "options_per_question": dict(Counter(str(len(x["tokens"])) for x in rows)),
        "random": mean(1 / len(x["tokens"]) for x in rows),
    }
    for suffix in ("", "_norm"):
        if task == "winogrande" and suffix:
            continue
        correct = sum(row["pred" + suffix] == row["gold"] for row in rows)
        result.update(
            {
                "correct" + suffix: correct,
                "acc" + suffix: correct / n,
                "ties" + suffix: sum(r["tie" + suffix] for r in rows),
            }
        )
    return result
