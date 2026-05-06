"""
evaluate_per_language.py
------------------------
Per-language evaluation script for MediMultiBERT-KCLT.
Reproduces Table 12 (Disaggregated Performance by Language) from the manuscript.

Usage:
    python evaluate_per_language.py \
        --model_path ./checkpoints/mediMultiBERT_kclt_best.pt \
        --test_data  ./data/test_multilingual.csv \
        --output_dir ./results/per_language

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
from sklearn.metrics import precision_recall_fscore_support, classification_report
from tqdm import tqdm
import json

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
LANGUAGES       = ["English", "French", "Spanish", "Hindi", "Tamil"]
LANG_CODES      = {"English": "en", "French": "fr", "Spanish": "es",
                   "Hindi": "hi", "Tamil": "ta"}
MODEL_NAME      = "xlm-roberta-base"
MAX_LENGTH      = 128
BATCH_SIZE      = 32
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES     = 24   # Symptom2Disease has 24 disease categories
SEED            = 42

torch.manual_seed(SEED)
np.random.seed(SEED)


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class ClinicalNarrativeDataset(Dataset):
    """
    Expects a CSV with columns: [text, label, language]
    where 'language' is one of: English, French, Spanish, Hindi, Tamil
    """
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
# MODEL  (mirrors training architecture)
# ─────────────────────────────────────────────
class MediMultiBERTKCLT(torch.nn.Module):
    """
    Simplified inference-only wrapper.
    Full architecture (GAT + contrastive head) is defined in model/mediMultiBERT_kclt.py.
    For per-language evaluation we use the classification head only.
    """
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(MODEL_NAME)
        hidden_size     = self.encoder.config.hidden_size      # 768 for xlm-roberta-base
        self.classifier = torch.nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs  = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_emb  = outputs.last_hidden_state[:, 0, :]          # [CLS] token
        logits   = self.classifier(cls_emb)
        return logits


# ─────────────────────────────────────────────
# INFERENCE
# ─────────────────────────────────────────────
def run_inference(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            input_ids      = batch["input_ids"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels         = batch["label"].to(DEVICE)
            logits         = model(input_ids, attention_mask)
            preds          = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return np.array(all_labels), np.array(all_preds)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load tokenizer & model ──────────────────
    print(f"\n[INFO] Loading tokenizer from '{MODEL_NAME}' ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"[INFO] Loading model checkpoint from '{args.model_path}' ...")
    model = MediMultiBERTKCLT(num_classes=NUM_CLASSES)
    checkpoint = torch.load(args.model_path, map_location=DEVICE)
    # Support both raw state_dict and wrapped checkpoints
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE)
    print(f"[INFO] Model loaded successfully. Running on: {DEVICE}\n")

    # ── Load test data ──────────────────────────
    print(f"[INFO] Loading test data from '{args.test_data}' ...")
    df_test = pd.read_csv(args.test_data)

    # Validate required columns
    required_cols = {"text", "label", "language"}
    assert required_cols.issubset(df_test.columns), \
        f"Test CSV must contain columns: {required_cols}. Found: {set(df_test.columns)}"

    print(f"[INFO] Total test samples: {len(df_test)}\n")
    print("=" * 65)
    print(f"{'Language':<12} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("=" * 65)

    # ── Per-language evaluation ─────────────────
    results = {}
    all_y_true, all_y_pred = [], []

    for lang in LANGUAGES:
        df_lang = df_test[df_test["language"] == lang].reset_index(drop=True)

        if len(df_lang) == 0:
            print(f"[WARNING] No samples found for language: {lang}. Skipping.")
            continue

        dataset = ClinicalNarrativeDataset(df_lang, tokenizer)
        loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=2, pin_memory=True)

        y_true, y_pred = run_inference(model, loader)
        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

        # Macro-averaged metrics per language
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )

        results[lang] = {
            "precision": round(float(prec), 4),
            "recall":    round(float(rec),  4),
            "f1":        round(float(f1),   4),
            "support":   len(y_true)
        }

        print(f"{lang:<12} {prec:>10.4f} {rec:>10.4f} {f1:>10.4f} {len(y_true):>10}")

    # ── Aggregate across all languages ─────────
    print("=" * 65)
    agg_prec, agg_rec, agg_f1, _ = precision_recall_fscore_support(
        all_y_true, all_y_pred, average="macro", zero_division=0
    )
    print(f"{'ALL (macro)':<12} {agg_prec:>10.4f} {agg_rec:>10.4f} {agg_f1:>10.4f} {len(all_y_true):>10}")
    print("=" * 65)

    # ── Standard deviation across languages ────
    f1_values = [v["f1"] for v in results.values()]
    prec_values = [v["precision"] for v in results.values()]
    rec_values  = [v["recall"]    for v in results.values()]
    print(f"\n[INFO] Std Dev across languages — "
          f"Precision: {np.std(prec_values):.4f} | "
          f"Recall: {np.std(rec_values):.4f} | "
          f"F1: {np.std(f1_values):.4f}")

    # ── Save results ────────────────────────────
    results["ALL_macro"] = {
        "precision": round(float(agg_prec), 4),
        "recall":    round(float(agg_rec),  4),
        "f1":        round(float(agg_f1),   4),
        "support":   len(all_y_true)
    }
    results["std_dev"] = {
        "precision": round(float(np.std(prec_values)), 4),
        "recall":    round(float(np.std(rec_values)),  4),
        "f1":        round(float(np.std(f1_values)),   4)
    }

    out_json = os.path.join(args.output_dir, "per_language_results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\n[INFO] Results saved to: {out_json}")

    # ── Full classification report (all languages combined) ──
    out_report = os.path.join(args.output_dir, "classification_report_all.txt")
    with open(out_report, "w") as f:
        f.write(classification_report(all_y_true, all_y_pred, zero_division=0))
    print(f"[INFO] Full classification report saved to: {out_report}\n")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Per-language evaluation for MediMultiBERT-KCLT (reproduces Table 12)"
    )
    parser.add_argument("--model_path", type=str,
                        default="./checkpoints/mediMultiBERT_kclt_best.pt",
                        help="Path to trained model checkpoint (.pt file)")
    parser.add_argument("--test_data",  type=str,
                        default="./data/test_multilingual.csv",
                        help="Path to test CSV (columns: text, label, language)")
    parser.add_argument("--output_dir", type=str,
                        default="./results/per_language",
                        help="Directory to save evaluation results")
    args = parser.parse_args()
    main(args)
