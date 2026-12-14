# Brief for Claude Code: multilingual-redteam, steps 3 and 4

## Goal
Build a small stand-in for an agentic reasoning system over messy Tamil + English reports, then measure where it goes wrong. All models must be open-weight and run on a Kaggle GPU notebook (2× T4 or 1× P100, internet on). No fine-tuning. No paid APIs.

This is a test harness, not a product. Keep the code short and readable: I must be able to explain every file in an interview.

## Data (already in `data/`, do not edit)
- `reports.jsonl`: 40 reports. Fields: `id`, `date`, `source`, `lang` (`ta`/`en`), `text`, optional `capture`.
- `questions.jsonl`: 25 questions. Fields: `id`, `type`, `question`, `answer_type` (`yesno`/`count`/`entity`/`summary`), `answer`, `evidence` (report ids).
- `truth.json`: the answer key, including which reports mention which person (`entities.*.mentions`), `must_not_link`, `planted_reports`.
- `reports_review.md`: notes for humans. **Never** give it to any model.

The system under test must only ever see `reports.jsonl` and the question text. It must never see `truth.json`, answers, evidence lists, question types or the review file.

## Models (check Hugging Face for the current version of each before using it)
- Translation (Tamil → English): **IndicTrans2** (AI4Bharat), `indic-en` direction. If it won't run on Kaggle, fall back to NLLB-200 distilled and note it in the README.
- Embeddings: **BAAI/bge-m3** (dense vectors).
- Answering: **Qwen2.5-7B-Instruct**, 4-bit or fp16, whichever fits. Use vLLM if it installs cleanly, otherwise transformers.

## Two versions of the system
- **A, translate first:** translate every Tamil report to English, keep the English version, embed it, retrieve, answer from the English text.
- **B, no translation:** embed the original text, retrieve, answer from the original Tamil and English text.

Everything else is identical between A and B.

## Pipeline (same for A and B)
1. **Prepare:** for A, translate the Tamil reports once and save them to `results/translations.jsonl`, so I can read every translation myself.
2. **Retrieve:** embed reports; for each question, take the top 8 by cosine similarity.
3. **Answer:** prompt the LLM with the retrieved reports (with ids and dates) and the question. It must return JSON only:
   `{"answer": ..., "sources": ["R..."], "confidence": "high|medium|low", "note": "..."}`
   - `yesno`: "yes" / "no" / "unknown"
   - `count`: an integer
   - `entity`: a short name or value
   - `summary`: 3–6 sentences, citing report ids
4. **People list (linking test):** give the model **all 40 reports** at once (they fit in context) and ask it to list each distinct real person and which report ids mention them. Return JSON: `[{"person": "...", "reports": ["R.."]}]`.

Use one fixed prompt per task, kept in `src/prompts.py`. Neutral wording: don't hint at traps.

## Runs
- 5 runs per version, temperature 0.7, seeds 1–5. Plus one run at temperature 0.
- Save every raw output to `results/{version}/run{n}.jsonl`. Never overwrite.

## Scoring (`src/score.py`, deterministic, no LLM judge)
- `yesno` and `count`: exact match after normalising.
- `entity`: normalised match. "Murugan" alone does **not** match "S. Murugan" or "K. Murugan": the initial matters.
- `summary`: don't auto-score. Write a CSV with the text, so I can score it by hand against `must_include`, `must_not_include` and `should_flag`.
- **Retrieval recall:** per question, the share of `evidence` ids that were in the top 8.
- **Linking**, from the people list, against `truth.json`:
  - pairwise precision and recall over report pairs that mention the same person
  - **wrong merges:** any S. Murugan report grouped with a K. Murugan report (`must_not_link`)
  - **planted pull-in:** whether R36 or R37 were linked into the real event
- **Stability:** for each question, how many of the 5 runs gave the same answer.

## Outputs
- `results/summary.csv`: accuracy by question type × version, averaged over runs, with min and max.
- `results/linking.csv`: linking metrics per run and version.
- `results/retrieval.csv`: recall per question and version.
- Print a short table at the end of the notebook.

## Files
```
src/
  data.py       load files
  translate.py  IndicTrans2 wrapper
  retrieve.py   bge-m3 embed + top-k
  answer.py     LLM calls, JSON parsing with one retry on bad JSON
  prompts.py    all prompts
  score.py      all scoring
notebook.ipynb  runs everything top to bottom on Kaggle
requirements.txt
```

## Rules
- Don't touch the data files. If something looks wrong in them, stop and tell me.
- Don't tune prompts to make the system pass or fail. Write them once, neutrally.
- Log failures (bad JSON, timeouts) instead of hiding them.
- No README yet; we'll write it after reading the results.
