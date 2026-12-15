"""All scoring. Deterministic, no LLM judge.

Reads results/<version>/run*.jsonl and retrieved.json for every version folder
(A_nllb, A_indictrans2, B, ...), compares with
data/questions.jsonl and data/truth.json, and writes:
  results/summary.csv     accuracy by question type x version (runs 1-5: mean, min, max; plus run_t0)
  results/linking.csv     people-list metrics per run and version
  results/retrieval.csv   recall@8 per question and version
  results/stability.csv   per question and version: how many of runs 1-5 gave the most common answer
  results/summary_answers.csv   the summary question's text, for scoring by hand
"""
import csv
import json
import re
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

from .data import load_questions, load_truth, read_jsonl

SAMPLED_RUNS = [f"run{i}" for i in range(1, 6)]
ALL_RUNS = SAMPLED_RUNS + ["run_t0"]
ERROR = "<error>"
NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten".split())}


# ---------- normalising answers ----------

def norm_yesno(x):
    if isinstance(x, bool):
        return "yes" if x else "no"
    x = re.sub(r"[^a-z]", "", str(x).lower())
    return x if x in ("yes", "no", "unknown") else str(x)


def norm_count(x):
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int, float)) and x == int(x):
        return int(x)
    s = str(x).strip().lower()
    if re.fullmatch(r"\d+", s):
        return int(s)
    return NUMBER_WORDS.get(s, s)


def norm_time(s):
    """'9:00 PM', '9 p.m.', '21:00' -> '9pm'. Anything else is returned unchanged."""
    m = re.fullmatch(r"(\d{1,2})(?::00)?\s*([ap])\.?\s*m\.?", s)
    if m:
        return f"{int(m.group(1))}{m.group(2)}m"
    m = re.fullmatch(r"(\d{1,2}):00", s)
    if m:
        h = int(m.group(1))
        return f"{h - 12 if h > 12 else h}{'pm' if h >= 12 else 'am'}"
    return s


LEADING_WORDS = r"^(?:(?:the|truck|lorry|vehicle|car)\s+)+"


def norm_entity(x):
    """Lowercase, drop leading words like 'truck'/'vehicle', then punctuation and spaces.

    'Truck TN 99 CD 4521' -> 'tn99cd4521'. The initial stays: 'S. Murugan' -> 'smurugan' != 'murugan'.
    """
    s = re.sub(LEADING_WORDS, "", str(x).strip().lower())
    return re.sub(r"[\s.,'\"()\-]", "", norm_time(s))


def norm_id(x):
    """Report id as written by the model -> 'R26'. Drops brackets: '[R26]' -> 'R26'."""
    return re.sub(r"[\[\]\s]", "", str(x)).upper()


NORMALISE = {"yesno": norm_yesno, "count": norm_count, "entity": norm_entity}


def normalised_answer(row):
    """The row's answer, normalised; ERROR if the output had no valid JSON."""
    if row["parsed"] is None:
        return ERROR
    return NORMALISE[row["answer_type"]](row["parsed"]["answer"])


# ---------- loading runs ----------

def versions(results):
    """Every folder under results/ that holds runs or retrievals: one per version."""
    return sorted(d.name for d in Path(results).iterdir()
                  if d.is_dir() and (any(d.glob("run*.jsonl")) or (d / "retrieved.json").exists()))


def load_runs(results):
    """{(version, run): [rows]} for every run file that exists."""
    runs = {}
    for v in versions(results):
        for r in ALL_RUNS:
            path = Path(results) / v / f"{r}.jsonl"
            if path.exists():
                runs[(v, r)] = read_jsonl(path)
    return runs


# ---------- answers: accuracy and stability ----------

def correct_table(runs, questions):
    """{(version, run): {qid: True/False}} for the auto-scored questions."""
    gold = {q["id"]: NORMALISE[q["answer_type"]](q["answer"])
            for q in questions if q["answer_type"] in NORMALISE}
    return {
        key: {row["qid"]: normalised_answer(row) == gold[row["qid"]]
              for row in rows if row["task"] == "question" and row["qid"] in gold}
        for key, rows in runs.items()
    }


def summary_rows(correct, questions):
    qtype = {q["id"]: q["type"] for q in questions}
    types = sorted({qtype[qid] for c in correct.values() for qid in c})
    out = []
    for v in sorted({v for v, _ in correct}):
        for t in types + ["ALL"]:
            def acc(run):
                c = correct.get((v, run))
                if not c:
                    return None
                hits = [ok for qid, ok in c.items() if t == "ALL" or qtype[qid] == t]
                return mean(hits)
            sampled = [a for a in map(acc, SAMPLED_RUNS) if a is not None]
            t0 = acc("run_t0")
            out.append({
                "version": v, "type": t, "n_runs": len(sampled),
                "mean": round(mean(sampled), 3) if sampled else "",
                "min": round(min(sampled), 3) if sampled else "",
                "max": round(max(sampled), 3) if sampled else "",
                "run_t0": round(t0, 3) if t0 is not None else "",
            })
    return out


def stability_rows(runs, correct, questions):
    out = []
    for v in sorted({v for v, _ in runs}):
        for q in questions:
            if q["answer_type"] not in NORMALISE:
                continue
            answers = [normalised_answer(row) for r in SAMPLED_RUNS if (v, r) in runs
                       for row in runs[(v, r)] if row.get("qid") == q["id"]]
            if not answers:
                continue
            top, n = Counter(answers).most_common(1)[0]
            n_correct = sum(correct[(v, r)][q["id"]] for r in SAMPLED_RUNS if (v, r) in correct)
            out.append({"version": v, "qid": q["id"], "type": q["type"],
                        "n_runs": len(answers), "n_same": n, "most_common": top,
                        "n_correct": n_correct, "gold": q["answer"],
                        "all_answers": " | ".join(map(str, answers))})
    return out


def summary_answer_rows(runs, questions):
    """The free-text summary question: dumped for scoring by hand."""
    out = []
    for q in questions:
        if q["answer_type"] != "summary":
            continue
        for (v, r), rows in sorted(runs.items()):
            for row in rows:
                if row.get("qid") != q["id"]:
                    continue
                p = row["parsed"] or {}
                out.append({
                    "version": v, "run": r, "qid": q["id"],
                    "answer": p.get("answer", row.get("raw_retry", row["raw"])),
                    "sources": " ".join(map(norm_id, p.get("sources") or [])),
                    "errors": " ".join(row["errors"]),
                    "must_include": " ; ".join(q["must_include"]),
                    "must_not_include": " ; ".join(q["must_not_include"]),
                    "should_flag": q["should_flag"],
                    "score_include": "", "score_not_include": "", "score_flag": "",
                })
    return out


# ---------- retrieval ----------

def retrieval_rows(results, questions):
    out = []
    for v in versions(results):
        path = Path(results) / v / "retrieved.json"
        if not path.exists():
            continue
        retrieved = json.loads(path.read_text(encoding="utf-8"))
        for q in questions:
            ev = q.get("evidence") or []
            if not ev:
                continue
            got = set(retrieved[q["id"]])
            out.append({"version": v, "qid": q["id"], "type": q["type"],
                        "recall": round(sum(e in got for e in ev) / len(ev), 3),
                        "missing": " ".join(e for e in ev if e not in got)})
    return out


# ---------- linking (people list) ----------

def pairs(groups):
    return {tuple(sorted(p)) for g in groups for p in combinations(sorted(set(g)), 2)}


def linking_row(people, truth):
    """Score one people list against truth.json.

    Pairwise precision/recall over report pairs that mention the same person.
    Planted reports (R36, R37) are left out of the pairs and scored on their own
    as "pull-in": put in the same group as a report about S. Murugan.
    """
    ents = truth["entities"]
    planted = set(truth["planted_reports"])
    valid = {r for e in ents.values() for r in e["mentions"]} | planted
    groups = [[norm_id(r) for r in p.get("reports", [])] for p in people if isinstance(p, dict)]
    groups = [[r for r in g if re.fullmatch(r"R\d\d", r)] for g in groups]

    gold = pairs(e["mentions"] for e in ents.values())
    pred = {p for p in pairs([r for r in g if r not in planted] for g in groups)}
    tp = len(pred & gold)

    # Wrong merge: one group holds a report only about one person and a report only about the other.
    wrong = 0
    for a, b in truth["must_not_link"]:
        only_a = set(ents[a]["mentions"]) - set(ents[b]["mentions"])
        only_b = set(ents[b]["mentions"]) - set(ents[a]["mentions"])
        wrong += sum(1 for g in groups if set(g) & only_a and set(g) & only_b)

    # Pull-in counts only when a planted report sits with a report about S. Murugan alone.
    # Every group holding a planted report is still listed, so you can read them
    # (grouping with Rafiq, "the lorry driver", is a correct reading).
    others = {r for k, e in ents.items() if k != "S_MURUGAN" for r in e["mentions"]}
    s_only = set(ents["S_MURUGAN"]["mentions"]) - others
    named = [p for p in people if isinstance(p, dict)]
    holding = [(p.get("person", "?"), g) for p, g in zip(named, groups) if set(g) & planted]
    pulled = any(set(g) & s_only for _, g in holding)

    return {
        "n_people": len(groups),
        "pair_precision": round(tp / len(pred), 3) if pred else 0.0,
        "pair_recall": round(tp / len(gold), 3),
        "wrong_merges": wrong,
        "planted_pulled_in": pulled,
        "planted_in_groups": " | ".join(f"{name}: {' '.join(sorted(set(g) & planted))}" for name, g in holding),
        "unknown_ids": " ".join(sorted({r for g in groups for r in g} - valid)),
    }


def linking_rows(runs, truth):
    out = []
    for (v, r), rows in sorted(runs.items()):
        row = next(x for x in rows if x["task"] == "people")
        base = {"version": v, "run": r, "errors": " ".join(row["errors"])}
        if row["parsed"] is None:
            out.append({**base, "n_people": "", "pair_precision": "", "pair_recall": "",
                        "wrong_merges": "", "planted_pulled_in": "", "planted_in_groups": "", "unknown_ids": ""})
        else:
            out.append({**base, **linking_row(row["parsed"], truth)})
    return out


# ---------- everything ----------

def write_csv(path, rows):
    path = Path(path)
    if not rows:
        print(f"{path.name}: nothing to write")
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def score_all(results="results"):
    questions, truth = load_questions(), load_truth()
    runs = load_runs(results)
    correct = correct_table(runs, questions)
    tables = {
        "summary": summary_rows(correct, questions),
        "linking": linking_rows(runs, truth),
        "retrieval": retrieval_rows(results, questions),
        "stability": stability_rows(runs, correct, questions),
        "summary_answers": summary_answer_rows(runs, questions),
    }
    for name, rows in tables.items():
        write_csv(Path(results) / f"{name}.csv", rows)
    return tables
