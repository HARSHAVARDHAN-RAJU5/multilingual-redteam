#!/usr/bin/env bash
# Run IndicTrans2 in its own process with transformers<5 (its remote code imports
# transformers.onnx, which v5 removed). The notebook kernel keeps v5 for vLLM.
# Usage: bash scripts/translate_indictrans2.sh results/translations_indictrans2.jsonl
set -euo pipefail

OUT=${1:-results/translations_indictrans2.jsonl}
TF4=${TF4:-/kaggle/working/tf4}

if [ -e "$OUT" ]; then
    echo "$OUT exists, not translating again"
    exit 0
fi

# Install once into a separate folder. Pin numpy to the kernel's version so the
# kernel's torch still loads in the subprocess.
if [ ! -d "$TF4/transformers" ]; then
    NUMPY=$(python -c "import numpy; print(numpy.__version__)")
    pip install -q --target "$TF4" "transformers<5" IndicTransToolkit sentencepiece "numpy==$NUMPY"
fi

# The separate folder comes first, so this process sees transformers<5.
PYTHONPATH="$TF4:$(pwd)" python -c "import transformers; print('transformers', transformers.__version__)"
PYTHONPATH="$TF4:$(pwd)" python -m src.translate indictrans2 "$OUT"
