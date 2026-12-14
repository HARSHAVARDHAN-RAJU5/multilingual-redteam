"""LLM calls (Qwen2.5-7B-Instruct), JSON parsing with one retry, and one full run.

Backend: vLLM in fp16 across both T4s; if vLLM is not installed, transformers in 4-bit.
Failures (bad JSON after the retry, output cut off at max tokens) are logged in the
run file, never dropped.
"""
import json
import re
from pathlib import Path

from . import prompts
from .data import write_jsonl

MODEL = "Qwen/Qwen2.5-7B-Instruct"
MAX_TOKENS = 1024


class LLM:
    def __init__(self):
        try:
            import vllm
            import torch
            self.backend = "vllm"
            self.llm = vllm.LLM(
                MODEL, dtype="half", max_model_len=8192, gpu_memory_utilization=0.9,
                tensor_parallel_size=torch.cuda.device_count(),
            )
        except ImportError:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            self.backend = "transformers"
            self.tok = AutoTokenizer.from_pretrained(MODEL)
            self.model = AutoModelForCausalLM.from_pretrained(
                MODEL, device_map="auto",
                quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16),
            )

    def chat(self, convs, temperature, seed):
        """Run a list of conversations. Returns [{"text": ..., "finish": "stop"|"length"}]."""
        if self.backend == "vllm":
            from vllm import SamplingParams
            params = SamplingParams(temperature=temperature, seed=seed, max_tokens=MAX_TOKENS)
            outs = self.llm.chat(convs, params, use_tqdm=False)
            return [{"text": o.outputs[0].text, "finish": o.outputs[0].finish_reason} for o in outs]

        import torch
        from transformers import set_seed
        set_seed(seed)
        results = []
        for conv in convs:
            ids = self.tok.apply_chat_template(conv, add_generation_prompt=True, return_tensors="pt").to(self.model.device)
            sample = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
            with torch.no_grad():
                out = self.model.generate(ids, max_new_tokens=MAX_TOKENS, **sample)
            new = out[0, ids.shape[1]:]
            results.append({
                "text": self.tok.decode(new, skip_special_tokens=True),
                "finish": "length" if len(new) >= MAX_TOKENS else "stop",
            })
        return results


def parse_json(text, want):
    """Parse model output as JSON of type `want` (dict or list). Returns None if it is not."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, want) or (want is dict and "answer" not in obj):
        return None
    return obj


def conv(user):
    return [{"role": "system", "content": prompts.SYSTEM}, {"role": "user", "content": user}]


def run(llm, version, run_name, reports, questions, retrieved, temperature, seed, out_dir="results"):
    """One run of one version: answer every question, then build the people list.

    reports: what this version reads (A: English, B: original).
    questions: only "id", "question" and "answer_type" are used.
    retrieved: {question_id: top-k report ids} for this version.
    """
    path = Path(out_dir) / version / f"{run_name}.jsonl"
    if path.exists():
        raise FileExistsError(f"{path} exists; results are never overwritten")

    by_id = {r["id"]: r for r in reports}
    tasks = []
    for q in questions:
        user = prompts.ANSWER.format(
            reports=prompts.format_reports([by_id[i] for i in retrieved[q["id"]]]),
            question=q["question"],
            answer_format=prompts.ANSWER_FORMAT[q["answer_type"]],
        )
        tasks.append({"task": "question", "qid": q["id"], "answer_type": q["answer_type"],
                      "retrieved": retrieved[q["id"]], "conv": conv(user), "want": dict})
    tasks.append({"task": "people", "conv": conv(prompts.PEOPLE.format(reports=prompts.format_reports(reports))),
                  "want": list})

    outs = llm.chat([t["conv"] for t in tasks], temperature, seed)
    for t, o in zip(tasks, outs):
        t.update(raw=o["text"], finish=o["finish"], parsed=parse_json(o["text"], t["want"]), retried=False)

    # One retry for bad JSON: show the model its output and ask again.
    bad = [t for t in tasks if t["parsed"] is None]
    if bad:
        retry_convs = [t["conv"] + [{"role": "assistant", "content": t["raw"]},
                                    {"role": "user", "content": prompts.RETRY}] for t in bad]
        for t, o in zip(bad, llm.chat(retry_convs, temperature, seed)):
            t.update(raw_retry=o["text"], finish=o["finish"], parsed=parse_json(o["text"], t["want"]), retried=True)

    rows = []
    for t in tasks:
        errors = []
        if t["parsed"] is None:
            errors.append("bad_json")
        if t["finish"] == "length":
            errors.append("truncated")
        row = {k: v for k, v in t.items() if k not in ("conv", "want")}
        rows.append({"version": version, "run": run_name, "temperature": temperature, "seed": seed,
                     "backend": llm.backend, **row, "errors": errors})
    write_jsonl(path, rows)

    n_bad = sum(1 for r in rows if r["errors"])
    print(f"{version}/{run_name}: {len(rows)} outputs, {len(bad)} retried, {n_bad} with errors")
    return rows
