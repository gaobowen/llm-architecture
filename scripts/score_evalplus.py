"""Run the pinned official EvalPlus evaluator in disposable, networkless CPU containers."""

import argparse
import base64
import inspect
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import evalplus
from evaluation.batching import atomic_json, atomic_text
from scripts.prepare_benchmarks import SOURCES, fetch
from scripts.prepare_data import sha256

UPSTREAM = "26d6d00bb1fd0fa37f39c99d5290da67891d1c5e"
EVALUATOR_SHA256 = "3c833c39b842e33f251c83db4347e0a95191909f23b390c12d73ab29a28a4daf"
WORKER_MEMORY = 8 * 1024**3


def container_worker():
    """Sent as source to the image. The host never calls this function."""
    import ast
    import base64
    import contextlib
    import hashlib
    import importlib.util
    import json
    import os
    import shutil
    import sys
    from importlib.metadata import version
    from pathlib import Path

    payload = json.load(sys.stdin)
    dataset = payload["task"]
    data = Path("/tmp/problems.jsonl.gz")
    data.write_bytes(base64.b64decode(payload["data"]))
    os.environ[dataset.upper() + "_OVERRIDE_PATH"] = str(data)

    # The image misses the successful case bookkeeping on HumanEval/32. Reproduce
    # the pinned upstream evaluator byte for byte in a disposable copy, offline.
    package = Path(importlib.util.find_spec("evalplus").origin).parent
    scratch = Path("/tmp/upstream")
    shutil.copytree(package, scratch / "evalplus", ignore=shutil.ignore_patterns("__pycache__"))
    module = scratch / "evalplus/eval/__init__.py"
    check = b"assert abs(_poly(*inp, out)) <= atol\r\n"
    fixed = module.read_bytes().replace(
        check,
        check + b" " * 28 + b"details[i] = True\r\n" + b" " * 28 + b"progress.value += 1\r\n",
    )
    if hashlib.sha256(fixed).hexdigest() != payload["evaluator_sha256"]:
        raise ValueError("Unexpected EvalPlus evaluator source")
    module.write_bytes(fixed)
    sys.path.insert(0, str(scratch))

    import evalplus.eval
    from evalplus.data import get_human_eval_plus, get_mbpp_plus
    from evalplus.evaluate import evaluate
    from evalplus.provider.utility import EOS, extra_eos_for_direct_completion
    from evalplus.sanitize import sanitize

    if Path(evalplus.eval.__file__) != module:
        raise RuntimeError("Did not load the verified upstream evaluator")

    def syntax(solution, name):
        try:
            compile(solution, "<completion>", "exec")
            tree = ast.parse(solution)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            return False, False
        return True, any(
            isinstance(f, (ast.FunctionDef, ast.AsyncFunctionDef)) and f.name == name
            for f in tree.body
        )

    problems = get_human_eval_plus() if dataset == "humaneval" else get_mbpp_plus()
    predictions = payload["predictions"]
    reference = predictions is None
    if not reference and list(problems) != [row["task_id"] for row in predictions]:
        raise ValueError("Prediction IDs differ from EvalPlus data")
    stops = EOS + extra_eos_for_direct_completion(dataset)
    if stops != payload["stops"]:
        raise ValueError("Direct completion stop strings differ from pinned provider")
    checks = {}
    samples = Path("/tmp/samples.jsonl")
    with samples.open("w") as out:
        for index, (key, problem) in enumerate(problems.items()):
            entry = problem["entry_point"]
            if reference:
                source = solution = problem["prompt"] + problem["canonical_solution"]
            else:
                row = predictions[index]
                prompt = problem["prompt"].strip() + "\n"
                if payload["humaneval_indent"]:
                    prompt += "    "
                if hashlib.sha256(prompt.encode()).hexdigest() != row["prompt_sha256"]:
                    raise ValueError("Prompt mismatch")
                raw = row["raw_prediction"]
                end = min((raw.index(s) for s in stops if s in raw), default=len(raw))
                if raw[:end] != row["prediction"]:
                    raise ValueError("Completion truncation mismatch")
                source = prompt + raw[:end]
                solution = sanitize(source, entrypoint=entry)
            ok, found = syntax(solution, entry)
            checks[key] = {
                "raw_syntax_ok": syntax(source, entry)[0],
                "syntax_ok": ok,
                "has_entry_point": found,
                "solution": solution,
            }
            out.write(json.dumps({"task_id": key, "solution": solution}) + "\n")

    with contextlib.redirect_stdout(sys.stderr):
        evaluate(dataset=dataset, samples=str(samples), parallel=8)
    results = json.loads(Path("/tmp/samples_eval_results.json").read_text())["eval"]
    if set(results) != set(problems):
        raise ValueError("Missing official results")
    rows = []
    for key in problems:
        [record] = results[key]
        if record["solution"] != checks[key]["solution"]:
            raise ValueError("Evaluator returned a different solution")
        rows.append(
            {
                "task_id": key,
                **checks[key],
                "base_status": record["base_status"],
                "plus_status": record["plus_status"],
            }
        )
    print(
        json.dumps({"version": version("evalplus"), "python": sys.version.split()[0], "rows": rows})
    )


def sandbox(name):
    # Pass only one compressed benchmark and its completions over stdin. No host mounts.
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--name",
        name,
        "--pull=never",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--user=65534:65534",
        "--cpus=10",
        "--memory=12g",
        "--memory-swap=12g",
        "--pids-limit=256",
        "--ulimit",
        "nofile=1024:1024",
        "--ulimit",
        "core=0:0",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,noexec,size=2g",
        "--workdir=/tmp",
        "-e",
        "NVIDIA_VISIBLE_DEVICES=void",
        "-e",
        "HOME=/tmp",
        "-e",
        "OPENBLAS_NUM_THREADS=1",
        "-e",
        "OMP_NUM_THREADS=1",
        "-e",
        "MKL_NUM_THREADS=1",
        "-e",
        f"EVALPLUS_MAX_MEMORY_BYTES={WORKER_MEMORY}",
        evalplus.IMAGE,
        "python",
        "-I",
        "-B",
        "-c",
        inspect.getsource(container_worker) + "\ncontainer_worker()",
    ]


def run_official(payload, log):
    name = f"evalplus-{uuid.uuid4().hex}"
    with log.open("wb") as err:
        try:
            proc = subprocess.run(
                sandbox(name),
                input=json.dumps(payload).encode(),
                stdout=subprocess.PIPE,
                stderr=err,
                timeout=1200,
                check=False,
            )
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
            raise
    if proc.returncode:
        raise RuntimeError(f"EvalPlus container failed ({proc.returncode}), see {log.name}")
    return json.loads(proc.stdout)


def score_task(raw, run, task, reference=False, output_dir=None, *, indent=False):
    if indent and task != "humaneval":
        raise ValueError("Unexpected indentation diagnostic")
    file = evalplus.FILES[task]
    fetch(raw, file, offline=True)
    ids = [key for key, _, _ in evalplus.examples(raw, task)]
    source = run / task
    folder = (output_dir or run) / task
    folder.mkdir(parents=True, exist_ok=True)
    prefix = "control" if reference else "evalplus"
    output = folder / f"{prefix}.json"
    if output.exists():
        raise FileExistsError(f"Previous results at {output}")
    predictions = None
    if not reference:
        path = source / "predictions.jsonl"
        meta = json.loads((source / "summary.json").read_text())
        if meta["predictions_sha256"] != sha256(path) or meta["task"] != task:
            raise ValueError("Prediction checksum or task mismatch")
        predictions = list(map(json.loads, path.read_text().splitlines()))
        if [r["task_id"] for r in predictions] != ids:
            raise ValueError("Invalid task coverage")
    payload = {
        "task": task,
        "humaneval_indent": indent,
        "evaluator_sha256": EVALUATOR_SHA256,
        "predictions": predictions,
        "stops": evalplus.STOPS[task],
        "data": base64.b64encode((raw / file).read_bytes()).decode(),
    }
    start = time.perf_counter()
    results = run_official(payload, folder / f"{prefix}.log")
    rows = results.pop("rows")
    summary = evalplus.summarize(rows, ids)
    # Keep generated solutions only in the run directory. Do not export reference solutions.
    if reference:
        for row in rows:
            row.pop("solution")
    details = folder / f"{prefix}.jsonl"
    atomic_text(details, "".join(json.dumps(r) + "\n" for r in rows))
    result = {
        "task": task,
        "humaneval_indent": indent,
        "reference_control": reference,
        **results,
        **summary,
        "dataset_sha256": SOURCES[file]["sha256"],
        "image": evalplus.IMAGE,
        "evaluator_upstream": UPSTREAM,
        "evaluator_sha256": EVALUATOR_SHA256,
        "worker_memory_bytes": WORKER_MEMORY,
        "predictions_sha256": None if reference else meta["predictions_sha256"],
        "details_sha256": sha256(details),
        "elapsed_seconds": time.perf_counter() - start,
    }
    atomic_json(output, result)
    print(json.dumps(result), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="Optional new directory for rescoring")
    parser.add_argument(
        "--tasks", nargs="+", choices=list(evalplus.FILES), default=list(evalplus.FILES)
    )
    parser.add_argument(
        "--reference-control",
        action="store_true",
        help="Score canonical solutions in separate containers instead of predictions",
    )
    args = parser.parse_args(argv)
    if len(set(args.tasks)) != len(args.tasks):
        parser.error("Duplicate task")
    config = json.loads((args.run_dir / "config.json").read_text())
    for task in args.tasks:
        file = evalplus.FILES[task]
        if config["data_sha256"].get(file) != SOURCES[file]["sha256"]:
            raise ValueError(f"Missing or mismatched {task} data in generation run")
        score_task(
            args.data_dir / "raw",
            args.run_dir,
            task,
            args.reference_control,
            args.output_dir,
            indent=config.get("humaneval_indent", False),
        )


if __name__ == "__main__":
    main()
