#!/usr/bin/env python3
"""
predict_fusion.py - GenePairScan inference (species-specific / general DNABERT Siamese models)

For every pair i (gene1[i] = 5' partner, gene2[i] = 3' partner) the script
  1. computes a 768-d DNABERT-6 embedding of each sequence (mean-pooled 510 k-mer chunks, as in training),
  2. scales it with the scaler saved with the chosen model,
  3. runs the Siamese network in both orders and averages them (symmetric probability),
  4. calls the pair POSITIVE when the symmetric probability >= threshold.

The model is chosen with --model (the same behaviour the web page offers):
    GENERAL, AT, BD, BR, CA, GB, GH, GM, HV, MT, OJ, SB, SI, TA, ZM  (OI and Human are also in Models/ but not offered)
Files used (in --models_dir):
    Species_<CODE>_DNABERT_Siamese.pth / _scaler.pkl / _metadata.json
    General model: <prefix>_Siamese.pth / _scaler.pkl [/ _metadata.json]  (see --general_prefix and GENERAL_PREFIXES)
Default decision threshold = the optimal threshold of the model (OPTIMAL_THRESHOLDS below); --threshold overrides it.

Usage:
  python predict_fusion.py gene1.fa gene2.fa --model AT --out_csv out.csv
  options: --models_dir Models  --threshold 0.489  --bert_path bert_model  --batch_size 16
           --general_prefix General_DNABERT   --emb1 a.npy --emb2 b.npy (precomputed embeddings, skips DNABERT)
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

# optimal decision thresholds (keep in sync with index.php)
OPTIMAL_THRESHOLDS = {
    "GENERAL": 0.517,
    "AT": 0.489, "BD": 0.569, "BR": 0.436, "CA": 0.484, "GB": 0.443,
    "GH": 0.313, "GM": 0.511, "HV": 0.475, "MT": 0.572, "OJ": 0.488,
    "SB": 0.705, "SI": 0.489, "TA": 0.555, "ZM": 0.489,
}

# file prefixes tried for the general (all-plant) model, in this order
GENERAL_PREFIXES = ["Final_Stitched_AllPlant_DNABERT", "General_DNABERT", "AllPlant_DNABERT", "All_Plant_DNABERT"]
# extra folders (inside the PFGPP folder) searched for the general model files
GENERAL_DIRS = ["all_plant_stiched", "all_palnt_model", "all_plant_model", "saved_models_final", "saved_models", "dnabert_results", "plant_model", "latest"]

MAX_KMERS = 510        # k-mers per DNABERT chunk (as in training)


def die(msg):
    sys.stderr.write("ERROR: %s\n" % msg)
    sys.exit(2)


def log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


# ---------------------------------------------------------------- FASTA
def read_fasta(path):
    ids, seqs, cur = [], [], None
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                ids.append(line[1:].split()[0] if line[1:].strip() else "seq%d" % (len(ids) + 1))
                seqs.append([])
                cur = seqs[-1]
            elif cur is not None:
                cur.append(line)
    return ids, ["".join(s).upper().replace(" ", "") for s in seqs]


# ---------------------------------------------------------------- model (identical to training)
def build_network():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FeatureAttention(nn.Module):
        def __init__(self, input_dim, reduction=16):
            super().__init__()
            self.squeeze = nn.Linear(input_dim, input_dim // reduction)
            self.excite = nn.Linear(input_dim // reduction, input_dim)
            self.gelu = nn.GELU()
            self.sigmoid = nn.Sigmoid()

        def forward(self, x):
            return x * self.sigmoid(self.excite(self.gelu(self.squeeze(x))))

    class ResidualBlock(nn.Module):
        def __init__(self, dim, dropout):
            super().__init__()
            self.fc1 = nn.Linear(dim, dim)
            self.norm1 = nn.LayerNorm(dim)
            self.fc2 = nn.Linear(dim, dim)
            self.norm2 = nn.LayerNorm(dim)
            self.drop = nn.Dropout(dropout)
            self.gelu = nn.GELU()

        def forward(self, x):
            out = self.drop(self.gelu(self.norm1(self.fc1(x))))
            out = self.drop(self.norm2(self.fc2(out)))
            return self.gelu(out + x)

    class EnhancedDNABertSiameseNet(nn.Module):
        def __init__(self, input_dim=768, dropout_rate=0.3):
            super().__init__()
            self.attention = FeatureAttention(input_dim, reduction=16)
            self.proj = nn.Sequential(
                nn.Linear(input_dim, 384), nn.LayerNorm(384), nn.GELU(), nn.Dropout(dropout_rate),
                ResidualBlock(384, dropout_rate), nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU()
            )
            self.co_attn_transform = nn.Linear(256, 256)
            self.head = nn.Sequential(
                nn.Linear(256 * 3 + 1, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(dropout_rate),
                ResidualBlock(256, dropout_rate), nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(),
                nn.Linear(64, 1), nn.Sigmoid()
            )

        def encode(self, x):
            return self.proj(self.attention(x))

        def forward(self, x1, x2):
            h1, h2 = self.encode(x1), self.encode(x2)
            h1_gated = h1 * torch.sigmoid(self.co_attn_transform(h2))
            h2_gated = h2 * torch.sigmoid(self.co_attn_transform(h1))
            diff = torch.abs(h1_gated - h2_gated)
            mult = h1_gated * h2_gated
            add = h1_gated + h2_gated
            cos_sim = F.cosine_similarity(h1_gated, h2_gated, dim=1).unsqueeze(1)
            return self.head(torch.cat([diff, mult, add, cos_sim], dim=1))

    return EnhancedDNABertSiameseNet


# ---------------------------------------------------------------- DNABERT embeddings
def dnabert_embeddings(seqs, bert_path, batch_size):
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(bert_path)
    bert = AutoModel.from_pretrained(bert_path).to(device)
    bert.eval()
    out = []
    for n, seq in enumerate(seqs, 1):
        kmers = [seq[i:i + 6] for i in range(len(seq) - 5)]
        if not kmers:
            out.append(np.zeros(768, dtype=np.float32))
            continue
        chunks = [" ".join(kmers[i:i + MAX_KMERS]) for i in range(0, len(kmers), MAX_KMERS)]
        parts = []
        for i in range(0, len(chunks), batch_size):
            enc = tok(chunks[i:i + batch_size], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            with torch.no_grad():
                h = bert(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1)
            parts.append(((h * m).sum(1) / m.sum(1).clamp(min=1e-9)).cpu().numpy())
        out.append(np.vstack(parts).mean(axis=0))
        if n % 10 == 0 or n == len(seqs):
            log("    embedded %d/%d sequences" % (n, len(seqs)))
    del bert, tok
    return np.vstack(out)


# ---------------------------------------------------------------- model bundle


def find_general(models_dir, general_prefix):
    here = os.path.dirname(os.path.abspath(__file__))
    prefixes = ([general_prefix] if general_prefix else []) + GENERAL_PREFIXES
    dirs = [models_dir, here] + [os.path.join(here, d) for d in GENERAL_DIRS]

    def first(name):
        for d in dirs:
            f = os.path.join(d, name)
            if os.path.isfile(f):
                return f
        return None

    for p in prefixes:                                   # exact names only: guessing other files can pick a wrong model
        for d in dirs:                                   # weights + scaler from the same folder (= same training run)
            m, s = os.path.join(d, p + "_Siamese.pth"), os.path.join(d, p + "_scaler.pkl")
            if os.path.isfile(m) and os.path.isfile(s):
                meta = os.path.join(d, p + "_metadata.json")
                return m, s, (meta if os.path.isfile(meta) else None), "general model (%s)" % os.path.join(os.path.basename(d), p)
    scaler = next((first(p + "_scaler.pkl") for p in prefixes if first(p + "_scaler.pkl")), None)
    die("General model weights not installed. %sCopy the weights saved by the same training run as "
        "Final_Stitched_AllPlant_DNABERT_Siamese.pth into %s." % (("Scaler found (%s), but no matching _Siamese.pth. " % scaler) if scaler else "", models_dir))


def find_bundle(code, models_dir, general_prefix):
    """returns (model_path, scaler_path, meta_path|None, description)"""
    if code == "GENERAL":
        return find_general(models_dir, general_prefix)
    prefix = "Species_%s_DNABERT" % code
    m, s, meta = (os.path.join(models_dir, prefix + e) for e in ("_Siamese.pth", "_scaler.pkl", "_metadata.json"))
    missing = [os.path.basename(x) for x in (m, s) if not os.path.exists(x)]
    if missing:
        die("Model files for %s not found in '%s': %s" % (code, models_dir, ", ".join(missing)))
    return m, s, (meta if os.path.exists(meta) else None), "species model %s" % code


def main():
    ap = argparse.ArgumentParser(description="GenePairScan inference")
    ap.add_argument("fa1", help="FASTA with the 5' partner genes")
    ap.add_argument("fa2", help="FASTA with the 3' partner genes (same order and count)")
    ap.add_argument("--model", default="GENERAL", help="GENERAL or a species code (AT, BD, BR, CA, GB, GH, GM, HV, MT, OJ, SB, SI, TA, ZM)")
    ap.add_argument("--models_dir", default="Models")
    ap.add_argument("--general_prefix", default="")
    ap.add_argument("--threshold", type=float, default=None, help="default: optimal threshold of the model")
    ap.add_argument("--bert_path", default="zhihan1996/DNA_bert_6")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out_csv", default="fusion_predictions.csv")
    ap.add_argument("--emb1", help="precomputed embeddings (.npy) for fa1 (skips DNABERT)")
    ap.add_argument("--emb2", help="precomputed embeddings (.npy) for fa2 (skips DNABERT)")
    a = ap.parse_args()

    code = a.model.upper()
    if code not in OPTIMAL_THRESHOLDS:
        die("Unknown model '%s'. Choose one of: %s" % (a.model, ", ".join(OPTIMAL_THRESHOLDS)))

    ids1, seq1 = read_fasta(a.fa1)
    ids2, seq2 = read_fasta(a.fa2)
    if not ids1 or not ids2:
        die("A FASTA file contains no sequences.")
    if len(ids1) != len(ids2):
        die("Sequence count mismatch: gene 1 has %d sequences, gene 2 has %d (they are paired by position)." % (len(ids1), len(ids2)))

    model_path, scaler_path, meta_path, desc = find_bundle(code, a.models_dir, a.general_prefix)
    meta = {}
    if meta_path:
        with open(meta_path) as fh:
            meta = json.load(fh)
    threshold = a.threshold if a.threshold is not None else OPTIMAL_THRESHOLDS[code]
    log("Using %s, threshold %.3f, %d pair(s)" % (desc, threshold, len(ids1)))

    # load and check the model BEFORE the slow DNABERT step, so a wrong file fails in seconds
    import joblib
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Net = build_network()
    net = Net(input_dim=768, dropout_rate=float(meta.get("best_params", {}).get("dropout", 0.3))).to(device)
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    try:
        net.load_state_dict(state)
    except RuntimeError:
        keys = sorted({k.split(".")[0] for k in getattr(state, "keys", lambda: [])()})
        die("%s does not fit the GenePairScan network (EnhancedDNABertSiameseNet from the training script). "
            "It contains layers %s, so it was made with a different model definition. "
            "Use the weights saved by the same training run as %s." % (model_path, ", ".join(keys) or "?", os.path.basename(scaler_path)))
    net.eval()
    scaler = joblib.load(scaler_path)
    nf = getattr(scaler, "n_features_in_", 768)
    if nf != 768:
        die("%s expects %d features, but DNABERT embeddings have 768." % (scaler_path, nf))
    log("Model check passed: %s" % model_path)

    # embeddings
    if a.emb1 and a.emb2:
        X1, X2 = np.load(a.emb1), np.load(a.emb2)
    else:
        log("Extracting DNABERT embeddings (%s) ..." % a.bert_path)
        X1 = dnabert_embeddings(seq1, a.bert_path, a.batch_size)
        X2 = dnabert_embeddings(seq2, a.bert_path, a.batch_size)
    if X1.shape[0] != len(ids1) or X2.shape[0] != len(ids2):
        die("Embedding count does not match the number of sequences.")

    # prediction (network + scaler were loaded and checked before the embeddings)
    t1 = torch.tensor(scaler.transform(X1), dtype=torch.float32, device=device)
    t2 = torch.tensor(scaler.transform(X2), dtype=torch.float32, device=device)
    with torch.no_grad():
        p_fwd = net(t1, t2).squeeze(-1).cpu().numpy().reshape(-1)
        p_rev = net(t2, t1).squeeze(-1).cpu().numpy().reshape(-1)
    p_sym = 0.5 * (p_fwd + p_rev)

    import csv
    with open(a.out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Pair_Index", "Gene1_ID", "Gene2_ID", "Model", "Prob_Forward", "Prob_Reverse", "Prob_Symmetric", "Threshold", "Prediction"])
        for i in range(len(ids1)):
            w.writerow([i + 1, ids1[i], ids2[i], code, "%.6f" % p_fwd[i], "%.6f" % p_rev[i], "%.6f" % p_sym[i],
                        "%.3f" % threshold, "POSITIVE" if p_sym[i] >= threshold else "NEGATIVE"])
    log("done: %d positive / %d pairs" % (int((p_sym >= threshold).sum()), len(ids1)))


if __name__ == "__main__":
    main()
