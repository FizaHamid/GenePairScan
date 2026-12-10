#!/usr/bin/env bash
# Runs GenePairScan on the example data and prints the number of POSITIVE pairs
set -euo pipefail
cd "$(dirname "$0")/.."
BERT=bert_model; [ -d "$BERT" ] || BERT=zhihan1996/DNA_bert_6
python predict_fusion.py example/gene1.fa example/gene2.fa \
    --model GENERAL --models_dir Models --bert_path "$BERT" --out_csv example_predictions.csv
echo "Pairs:    $(($(wc -l < example_predictions.csv) - 1))"
echo "POSITIVE: $(grep -c POSITIVE example_predictions.csv || true)"
