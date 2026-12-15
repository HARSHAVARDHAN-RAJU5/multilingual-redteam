"""Tamil -> English with IndicTrans2 (indic-en, 1B); NLLB-200 distilled if that fails.

IndicTrans2 is gated on Hugging Face: accept its terms and log in with a token.
Translations are saved once to results/translations.jsonl, with the model that made
each one, and reused after that.
"""
import importlib.util
import json
import traceback
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL = "ai4bharat/indictrans2-indic-en-1B"
FALLBACK = "facebook/nllb-200-distilled-600M"


def load_indic_processor():
    """Import IndicTransToolkit's processor without running the package __init__.

    The __init__ also imports collator.py, which breaks on new transformers versions.
    The processor itself does not use transformers.
    """
    pkg = importlib.util.find_spec("IndicTransToolkit")  # locates the package, does not run it
    folder = Path(pkg.submodule_search_locations[0])
    path = next(p for p in folder.iterdir() if p.name.startswith("processor.") and p.suffix in (".so", ".pyd", ".py"))
    spec = importlib.util.spec_from_file_location("IndicTransToolkit.processor", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.IndicProcessor


def translate_indictrans(texts, batch_size=8):
    ip = load_indic_processor()(inference=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, trust_remote_code=True, torch_dtype=torch.float16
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
    tok = AutoTokenizer.from_pretrained(FALLBACK, src_lang="tam_Taml")
    model = AutoModelForSeq2SeqLM.from_pretrained(FALLBACK, torch_dtype=torch.float16).to("cuda").eval()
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


def translate(texts):
    """Returns (translations, model name). Falls back to NLLB, loudly, if IndicTrans2 fails."""
    try:
        return translate_indictrans(texts), MODEL
    except Exception:
        traceback.print_exc()
        print(f"\n*** IndicTrans2 failed (error above). Falling back to {FALLBACK}: note this in the README. ***\n")
        torch.cuda.empty_cache()
        return translate_nllb(texts), FALLBACK


def english_reports(reports, path):
    """Version A's reports: Tamil text replaced by its English translation.

    Translates only if `path` does not exist yet; otherwise reads it back.
    """
    path = Path(path)
    if not path.exists():
        ta = [r for r in reports if r["lang"] == "ta"]
        en, model = translate([r["text"] for r in ta])
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r, t in zip(ta, en):
                f.write(json.dumps({"id": r["id"], "ta": r["text"], "en": t, "model": model}, ensure_ascii=False) + "\n")

    with open(path, encoding="utf-8") as f:
        en = {row["id"]: row["en"] for row in map(json.loads, f)}
    return [{**r, "text": en.get(r["id"], r["text"])} for r in reports]
