#!/usr/bin/env bash
# Saves a local copy of DNABERT-6 (zhihan1996/DNA_bert_6) into bert_model/ for offline use
set -euo pipefail
cd "$(dirname "$0")/.."
python - <<'PY'
from transformers import AutoTokenizer, AutoModel
name = "zhihan1996/DNA_bert_6"
AutoTokenizer.from_pretrained(name, trust_remote_code=True).save_pretrained("bert_model")
AutoModel.from_pretrained(name, trust_remote_code=True).save_pretrained("bert_model")
print("DNABERT-6 saved in bert_model/")
PY
