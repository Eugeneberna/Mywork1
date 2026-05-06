"""
fairness_gap_analysis.py
------------------------
Computes the fairness gap metrics reported in the manuscript
(Equations 26 and 27, Section 4.7.2).

Specifically reproduces:
    GapFull     = F1_English - F1_Tamil (full MediMultiBERT-KCLT)   → 0.041
    GapBaseline = F1_English - F1_Tamil (XLM-RoBERTa only baseline) → 0.083

Usage:
    python fairness_gap_analysis.py \
        --full_model_path     ./checkpoints/mediMultiBERT_kclt_best.pt \
        --baseline_model_path ./checkpoints/xlmr_baseline_best.pt \
        --test_data           ./data/test_multilingual.csv \
        --output_dir          ./results/fairness

Requirements:
    pip install torch transformers scikit-learn pandas numpy tqdm
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import f1_score
from tqdm import tqdm
import json

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_NAME   = "xlm-roberta-base"
MAX_LENGTH   = 128
BATCH_SIZE   = 32
NUM_CLASSES  = 24
SEED         = 42
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

torch.manual_seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class ClinicalNarrativeDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=MAX_LENGTH):
        self.texts     = df["text"].tolist()
        self.labels    = df["label"].tolist()
        self.tokenizer = tokenizer
        self.max_len   = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids":      enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label":          torch.tensor(self.labels[idx], dtype=torch.long)
        }


# ─────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────
class MediMultiBERTKCLT(torch.nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(MODEL_NAME)
        hidden_size     = self.encoder.config.hidden_size
        self.classifier = torch.nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb = outputs.last_hidden_state[:, 0, :]
        return self.classifier(cls_emb)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def load_model(model_path):
    model = MediMultiBERTKCLT(num_classes=NUM_CLASSES)
    checkpoint = torch.load(model_path, map_location=DEVICE)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE)
    model.eval()
    return model


def get_predictions(model, loader):
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, leave=False):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["label"]
            logits         = model(input_ids, attention_mask)
            preds          = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_labels), np.array(all_preds)


def compute_language_f1(model, tokenizer, df_test, language):
    """Returns macro-averaged F1 for a single language subset."""
    df_lang = df_test[df_test["language"] == language].reset_index(drop=True)
    if len(df_lang) == 0:
        raise ValueError(f"No samples found for language: {language}")
    dataset = ClinicalNarrativeDataset(df_lang, tokenizer)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                         num_workers=2, pin_memory=True)
    y_true, y_pred = get_predictions(model, loader)
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def print_fairness_table(label, f1_per_lang):
    print(f"\n{'─'*55}")
    print(f"  Model: {label}")
    print(f"{'─'*55}")
    print(f"  {'Language':<12} {'F1-Score':>10}")
    print(f"  {'─'*30}")
    for lang, f1 in f1_per_lang.items():
        print(f"  {lang:<12} {f1:>10.4f}")
    gap = f1_per_lang["English"] - f1_per_lang["Tamil"]
    print(f"  {'─'*30}")
    print(f"  GapFull (EN - TA): {gap:.4f}")
    print(f"{'─'*55}\n")
    return gap


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    languages = ["English", "French", "Spanish", "Hindi", "Tamil"]

    print(f"\n[INFO] Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"[INFO] Loading test data from '{args.test_data}' ...")
    df_test = pd.read_csv(args.test_data)
    assert {"text", "label", "language"}.issubset(df_test.columns), \
        "CSV must contain: text, label, language"

    # ── Full MediMultiBERT-KCLT ─────────────────
    print(f"\n[INFO] Loading FULL model: {args.full_model_path}")
    full_model = load_model(args.full_model_path)

    f1_full = {}
    for lang in languages:
        print(f"  Evaluating [{lang}] ...")
        f1_full[lang] = round(compute_language_f1(full_model, tokenizer, df_test, lang), 4)

    gap_full = print_fairness_table("MediMultiBERT-KCLT (Full)", f1_full)

    # ── XLM-RoBERTa Baseline ────────────────────
    print(f"[INFO] Loading BASELINE model: {args.baseline_model_path}")
    baseline_model = load_model(args.baseline_model_path)

    f1_baseline = {}
    for lang in languages:
        print(f"  Evaluating [{lang}] ...")
        f1_baseline[lang] = round(
            compute_language_f1(baseline_model, tokenizer, df_test, lang), 4
        )

    gap_baseline = print_fairness_table("XLM-RoBERTa Only (Baseline)", f1_baseline)

    # ── Fairness Gap Summary ────────────────────
    gap_reduction = gap_baseline - gap_full
    print("=" * 55)
    print("  FAIRNESS GAP SUMMARY (Equations 26 & 27)")
    print("=" * 55)
    print(f"  GapFull     (Eq. 26): F1_EN - F1_TA = {gap_full:.4f}")
    print(f"  GapBaseline (Eq. 27): F1_EN - F1_TA = {gap_baseline:.4f}")
    print(f"  Gap Reduction via KG:                  {gap_reduction:.4f} "
          f"({gap_reduction/gap_baseline*100:.1f}% improvement)")
    print("=" * 55)

    # ── Save results ────────────────────────────
    output = {
        "full_model": {
            "f1_per_language": f1_full,
            "gap_english_tamil": round(gap_full, 4)
        },
        "baseline_model": {
            "f1_per_language": f1_baseline,
            "gap_english_tamil": round(gap_baseline, 4)
        },
        "gap_reduction": round(gap_reduction, 4),
        "gap_reduction_pct": round(gap_reduction / gap_baseline * 100, 2)
    }

    out_path = os.path.join(args.output_dir, "fairness_gap_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=4)
    print(f"\n[INFO] Fairness gap results saved to: {out_path}\n")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fairness gap analysis — reproduces Equations 26 & 27 (Section 4.7.2)"
    )
    parser.add_argument("--full_model_path",     type=str,
                        default="./checkpoints/mediMultiBERT_kclt_best.pt",
                        help="Path to full MediMultiBERT-KCLT checkpoint")
    parser.add_argument("--baseline_model_path", type=str,
                        default="./checkpoints/xlmr_baseline_best.pt",
                        help="Path to XLM-RoBERTa-only baseline checkpoint")
    parser.add_argument("--test_data",           type=str,
                        default="./data/test_multilingual.csv",
                        help="Path to test CSV (columns: text, label, language)")
    parser.add_argument("--output_dir",          type=str,
                        default="./results/fairness",
                        help="Directory to save fairness gap results")
    args = parser.parse_args()
    main(args)
