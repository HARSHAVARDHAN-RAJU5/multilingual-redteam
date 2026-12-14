"""Tamil -> English with IndicTrans2 (indic-en, 1B).

The model is gated on Hugging Face: accept its terms and log in with a token.
Translations are saved once to results/translations.jsonl and reused after that.
"""
import json
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from IndicTransToolkit.processor import IndicProcessor
except ImportError:  # older toolkit versions
    from IndicTransToolkit import IndicProcessor

MODEL = "ai4bharat/indictrans2-indic-en-1B"


def translate(texts, batch_size=8):
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL, trust_remote_code=True, torch_dtype=torch.float16
    ).to("cuda").eval()
    ip = IndicProcessor(inference=True)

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


def english_reports(reports, path):
    """Version A's reports: Tamil text replaced by its English translation.

    Translates only if `path` does not exist yet; otherwise reads it back.
    """
    path = Path(path)
    if not path.exists():
        ta = [r for r in reports if r["lang"] == "ta"]
        en = translate([r["text"] for r in ta])
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for r, t in zip(ta, en):
                f.write(json.dumps({"id": r["id"], "ta": r["text"], "en": t}, ensure_ascii=False) + "\n")

    with open(path, encoding="utf-8") as f:
        en = {row["id"]: row["en"] for row in map(json.loads, f)}
    return [{**r, "text": en.get(r["id"], r["text"])} for r in reports]
