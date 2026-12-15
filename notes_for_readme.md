# Notes for the README

- Translation (version A) uses NLLB-200 distilled (`facebook/nllb-200-distilled-600M`), not IndicTrans2.
  IndicTrans2 was dropped: its Hugging Face remote code doesn't run on current transformers
  (v5 removed `transformers.onnx`, which `configuration_indictrans.py` imports).
  The isolated setup is kept for later: `scripts/translate_indictrans2.sh` with `TRANSLATION = "indictrans2"`.
