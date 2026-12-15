"""Tamil -> English for version A, with one of two models:

  indictrans2  ai4bharat/indictrans2-indic-en-1B (gated: accept its terms, log in with a token).
               Its remote code needs transformers<5, so it runs in a separate process:
               see scripts/translate_indictrans2.sh.
  nllb         facebook/nllb-200-distilled-600M, runs in the notebook kernel.

Each model's output is saved once to its own file and reused after that.
Command line (used by the script):  python -m src.translate indictrans2 results/translations_indictrans2.jsonl
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODELS = {
    "indictrans2": "ai4bharat/indictrans2-indic-en-1B",
    "nllb": "facebook/nllb-200-distilled-600M",
}


def load_indic_processor():
    """Import IndicTransToolkit's processor without running the package __init__.

    The __init__ also imports collator.py, which breaks on some transformers versions.
    The processor itself does not use transformers.
    """
    pkg = importlib.util.find_spec("IndicTransToolkit")  # locates the package, does not run it
    folder = Path(pkg.submodule_search_locations[0])
    path = next(p for p in folder.iterdir() if p.name.startswith("processor.") and p.suffix in (".so", ".pyd", ".py"))
    spec = importlib.util.spec_from_file_location("IndicTransToolkit.processor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.IndicProcessor


def translate_indictrans2(texts, batch_size=8):
    name = MODELS["indictrans2"]
    ip = load_indic_processor()(inference=True)
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        name, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda").eval()

    out = []
    for i in range(0, len(texts), batch_size):
        batch = ip.preprocess_batch(texts[i:i + batch_size], src_lang="tam_Taml", tgt_lang="eng_Latn")
        enc = tok(batch, truncation=True, padding="longest", return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_length=256, num_beams=5, use_cache=True)
        dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        out += ip.postprocess_batch(dec, lang="eng_Latn")

    del model
    torch.cuda.empty_cache()
    return out


def translate_nllb(texts, batch_size=8):
    name = MODELS["nllb"]
    tok = AutoTokenizer.from_pretrained(name, src_lang="tam_Taml")
    model = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.float16).to("cuda").eval()

    out = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**enc, max_length=256, num_beams=5,
                                 forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"))
        out += tok.batch_decode(gen, skip_special_tokens=True)

    del model
    torch.cuda.empty_cache()
    return out


def save_translations(reports, path, which):
    """Translate every Tamil report with model `which` and save to `path`. Skips if `path` exists."""
    path = Path(path)
    if path.exists():
        print(f"{path} exists, not translating again")
        return
    ta = [r for r in reports if r["lang"] == "ta"]
    fn = {"indictrans2": translate_indictrans2, "nllb": translate_nllb}[which]
    en = fn([r["text"] for r in ta])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r, t in zip(ta, en):
            row = {"id": r["id"], "ta": r["text"], "en": t, "model": MODELS[which]}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"saved {len(en)} translations to {path}")


def english_reports(reports, path):
    """Version A's reports: Tamil text replaced by the English in the translations file."""
    with open(path, encoding="utf-8") as f:
        en = {row["id"]: row["en"] for row in map(json.loads, f)}
    return [{**r, "text": en.get(r["id"], r["text"])} for r in reports]


if __name__ == "__main__":
    from src.data import load_reports
    save_translations(load_reports(), sys.argv[2], sys.argv[1])
