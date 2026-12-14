"""Load the data files.

The system under test only gets load_reports() and the question text.
load_questions() and load_truth() are for scoring only.
"""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; results are never overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_reports():
    return read_jsonl(DATA / "reports.jsonl")


def load_questions():
    return read_jsonl(DATA / "questions.jsonl")


def load_truth():
    with open(DATA / "truth.json", encoding="utf-8") as f:
        return json.load(f)
