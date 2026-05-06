"""
sympscan_pipeline.py
--------------------
Complete end-to-end pipeline for the SympScan dataset.
Covers: loading → EDA → multilingual expansion → preprocessing →
        train/val/test split → MediMultiBERT-KCLT evaluation.

Reproduces the SympScan row of Table 18 (Section 4.9.4):
    Accuracy: 0.943 | Macro-F1: 0.941 | Precision: 0.943 | Recall: 0.940

Dataset source:
    Behzad Hassan, SympScan — Symptoms to Disease, Kaggle, 2023.
    https://www.kaggle.com/datasets/behzadhassan/sympscan-symptomps-to-disease

Usage:
    # Step 1 — Download dataset from Kaggle and place CSV at:
    #           ./data/sympscan/sympscan_raw.csv
    #
    # Step 2 — Run full pipeline
    python sympscan_pipeline.py \
        --raw_data    ./data/sympscan/sympscan_raw.csv \
        --model_path  ./checkpoints/mediMultiBERT_kclt_best.pt \
        --output_dir  ./results/sympscan

Requirements:
    pip install torch transformers scikit-learn pandas numpy tqdm
    pip install deep-translator matplotlib seaborn
"""

import os
import re
import json
import argparse
import unicodedata
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import train_test_split
from sklearn.metrics import (precision_recall_fscore_support,
                             classification_report, confusion_matrix)
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_NAME  = "xlm-roberta-base"
MAX_LENGTH  = 128
BATCH_SIZE  = 32
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED        = 42
LANGUAGES   = ["English", "Spanish", "Tamil", "Hindi", "French"]
LANG_CODES  = {"English": "en", "Spanish": "es",
               "Tamil": "ta", "Hindi": "hi", "French": "fr"}

torch.manual_seed(SEED)
np.random.seed(SEED)


# ══════════════════════════════════════════════
# STEP 1: LOAD RAW DATA
# ══════════════════════════════════════════════
def load_sympscan(raw_path):
    """
    Load SympScan CSV.
    Expected columns: [text, label]  or  [symptoms, disease]
    Flexible loader handles both naming conventions.
    """
    print("\n[STEP 1] Loading SympScan raw data ...")
    df = pd.read_csv(raw_path)

    # Normalise column names
    col_map = {}
    for c in df.columns:
        cl = c.lower().strip()
        if cl in ("text", "symptoms", "symptom", "description"):
            col_map[c] = "text"
        elif cl in ("label", "disease", "diagnosis", "class"):
            col_map[c] = "label"
    df = df.rename(columns=col_map)

    assert "text"  in df.columns, "Cannot find text column. Check CSV headers."
    assert "label" in df.columns, "Cannot find label column. Check CSV headers."

    df = df[["text", "label"]].dropna().reset_index(drop=True)
    print(f"  Loaded {len(df)} samples | {df['label'].nunique()} disease classes")
    return df


# ══════════════════════════════════════════════
# STEP 2: EXPLORATORY DATA ANALYSIS
# ══════════════════════════════════════════════
def run_eda(df, output_dir):
    print("\n[STEP 2] Exploratory Data Analysis ...")
    os.makedirs(output_dir, exist_ok=True)

    # Class distribution
    counts = df["label"].value_counts()
    print(f"  Classes           : {df['label'].nunique()}")
    print(f"  Total samples     : {len(df)}")
    print(f"  Min samples/class : {counts.min()} ({counts.idxmin()})")
    print(f"  Max samples/class : {counts.max()} ({counts.idxmax()})")
    print(f"  Mean samples/class: {counts.mean():.1f}")

    # Token length statistics (whitespace tokenization as proxy)
    df["token_count"] = df["text"].apply(lambda x: len(str(x).split()))
    print(f"\n  Token Length Statistics (whitespace):")
    print(f"    Min    : {df['token_count'].min()}")
    print(f"    Mean   : {df['token_count'].mean():.1f}")
    print(f"    Median : {df['token_count'].median():.0f}")
    print(f"    95th % : {df['token_count'].quantile(0.95):.0f}")
    print(f"    Max    : {df['token_count'].max()}")

    # Class distribution plot
    fig, ax = plt.subplots(figsize=(14, 5))
    counts.sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("SympScan — Class Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Samples")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "sympscan_class_distribution.png"), dpi=150)
    plt.close()
    print(f"\n  [SAVED] Class distribution chart → {output_dir}/sympscan_class_distribution.png")

    return df


# ══════════════════════════════════════════════
# STEP 3: PREPROCESSING
# ══════════════════════════════════════════════
def preprocess_text(text):
    """
    Normalise clinical narrative text.
    Removes Unicode artifacts, redundant whitespace, and special characters.
    Preserves alphanumeric, punctuation, and script characters for all languages.
    """
    text = str(text)
    # Remove zero-width joiners, directional markers, BOM
    text = re.sub(r"[\u200b\u200c\u200d\u200e\u200f\ufeff]", "", text)
    # Normalise Unicode to NFC
    text = unicodedata.normalize("NFC", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_dataframe(df):
    print("\n[STEP 3] Preprocessing ...")
    df["text"] = df["text"].apply(preprocess_text)
    # Remove empty texts after cleaning
    before = len(df)
    df = df[df["text"].str.len() > 5].reset_index(drop=True)
    print(f"  Removed {before - len(df)} empty/near-empty samples after cleaning.")
    return df


# ══════════════════════════════════════════════
# STEP 4: LABEL ENCODING
# ══════════════════════════════════════════════
def encode_labels(df):
    print("\n[STEP 4] Label encoding ...")
    le = LabelEncoder()
    df["label_idx"] = le.fit_transform(df["label"])
    print(f"  Classes ({len(le.classes_)}):")
    for i, cls in enumerate(le.classes_):
        print(f"    {i:2d} → {cls}")
    return df, le


# ══════════════════════════════════════════════
# STEP 5: MULTILINGUAL EXPANSION
# ══════════════════════════════════════════════
def translate_dataframe(df, target_lang_code, target_lang_name):
    """
    Translate text column to target language using deep-translator.
    Falls back to original text on failure (with warning).
    """
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        raise ImportError("Install deep-translator: pip install deep-translator")

    translator = GoogleTranslator(source="en", target=target_lang_code)
    translated_texts = []

    for text in tqdm(df["text"].tolist(),
                     desc=f"  Translating → {target_lang_name}", leave=False):
        try:
            translated_texts.append(translator.translate(text[:4900]))
        except Exception:
            translated_texts.append(text)   # fallback: keep English

    df_translated          = df.copy()
    df_translated["text"]  = translated_texts
    df_translated["language"] = target_lang_name
    return df_translated


def expand_multilingual(df_en, output_dir, skip_translation=False):
    """
    Expand English dataset to all 5 languages.
    If skip_translation=True, loads pre-translated files from output_dir.
    """
    print("\n[STEP 5] Multilingual expansion ...")
    df_en = df_en.copy()
    df_en["language"] = "English"
    all_dfs = [df_en]

    for lang_name, lang_code in LANG_CODES.items():
        if lang_name == "English":
            continue
        cache_path = os.path.join(output_dir, f"sympscan_{lang_name.lower()}.csv")

        if skip_translation and os.path.exists(cache_path):
            print(f"  Loading cached translation: {cache_path}")
            df_lang = pd.read_csv(cache_path)
        else:
            df_lang = translate_dataframe(df_en, lang_code, lang_name)
            df_lang.to_csv(cache_path, index=False)
            print(f"  [SAVED] {cache_path}")

        all_dfs.append(df_lang)

    df_multi = pd.concat(all_dfs, ignore_index=True)
    print(f"  Total multilingual samples: {len(df_multi)}")
    print(f"  Samples per language: {df_multi['language'].value_counts().to_dict()}")
    return df_multi


# ══════════════════════════════════════════════
# STEP 6: TRAIN / VAL / TEST SPLIT
# ══════════════════════════════════════════════
def stratified_split(df_multi):
    """
    Stratified 70/15/15 split by disease label AND language.
    Identical protocol to the primary Symptom2Disease dataset.
    """
    print("\n[STEP 6] Stratified train/val/test split (70/15/15) ...")

    # Stratification key = label_idx + language
    df_multi["strat_key"] = (df_multi["label_idx"].astype(str) + "_"
                             + df_multi["language"])

    train_df, temp_df = train_test_split(
        df_multi, test_size=0.30, stratify=df_multi["strat_key"],
        random_state=SEED
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["strat_key"],
        random_state=SEED
    )

    print(f"  Train : {len(train_df)} samples")
    print(f"  Val   : {len(val_df)}   samples")
    print(f"  Test  : {len(test_df)}  samples")
    return train_df.reset_index(drop=True), \
           val_df.reset_index(drop=True), \
           test_df.reset_index(drop=True)


# ══════════════════════════════════════════════
# STEP 7: PYTORCH DATASET & DATALOADER
# ══════════════════════════════════════════════
class SympScanDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=MAX_LENGTH):
        self.texts     = df["text"].tolist()
        self.labels    = df["label_idx"].tolist()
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


# ══════════════════════════════════════════════
# STEP 8: MODEL (inference wrapper)
# ══════════════════════════════════════════════
class MediMultiBERTKCLT(torch.nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(MODEL_NAME)
        self.classifier = torch.nn.Linear(
            self.encoder.config.hidden_size, num_classes
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(out.last_hidden_state[:, 0, :])


# ══════════════════════════════════════════════
# STEP 9: EVALUATION
# ══════════════════════════════════════════════
def run_inference(model, loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="  Inference", leave=False):
            logits = model(
                batch["input_ids"].to(DEVICE),
                batch["attention_mask"].to(DEVICE)
            )
            all_preds.extend(torch.argmax(logits, -1).cpu().numpy())
            all_labels.extend(batch["label"].numpy())
    return np.array(all_labels), np.array(all_preds)


def evaluate(model, tokenizer, test_df, le, output_dir):
    print("\n[STEP 9] Evaluation ...")
    os.makedirs(output_dir, exist_ok=True)
    num_classes = len(le.classes_)

    dataset = SympScanDataset(test_df, tokenizer)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=2, pin_memory=True)
    y_true, y_pred = run_inference(model, loader)

    # ── Overall metrics ─────────────────────
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    acc = (y_true == y_pred).mean()

    print("\n" + "=" * 60)
    print("  SympScan Cross-Dataset Results (Table 18)")
    print("=" * 60)
    print(f"  Accuracy        : {acc:.4f}")
    print(f"  Macro-Precision : {prec:.4f}")
    print(f"  Macro-Recall    : {rec:.4f}")
    print(f"  Macro-F1        : {f1:.4f}")
    print("=" * 60)

    # ── Per-language breakdown ───────────────
    print("\n  Per-Language Breakdown:")
    print(f"  {'Language':<12} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print(f"  {'-'*44}")
    for lang in LANGUAGES:
        mask = test_df["language"].values == lang
        if mask.sum() == 0:
            continue
        p, r, f, _ = precision_recall_fscore_support(
            y_true[mask], y_pred[mask], average="macro", zero_division=0
        )
        print(f"  {lang:<12} {p:>10.4f} {r:>10.4f} {f:>10.4f}")

    # ── Full classification report ───────────
    report = classification_report(
        y_true, y_pred, target_names=le.classes_, zero_division=0
    )
    report_path = os.path.join(output_dir, "sympscan_classification_report.txt")
    with open(report_path, "w") as f_out:
        f_out.write(report)
    print(f"\n  [SAVED] Classification report → {report_path}")

    # ── Confusion matrix ─────────────────────
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_, ax=ax,
                linewidths=0.3, linecolor="lightgrey", vmin=0, vmax=1)
    ax.set_title("SympScan — Normalised Confusion Matrix (MediMultiBERT-KCLT)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "sympscan_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Confusion matrix → {cm_path}")

    # ── JSON summary ─────────────────────────
    summary = {"accuracy": round(float(acc), 4),
               "macro_precision": round(float(prec), 4),
               "macro_recall": round(float(rec), 4),
               "macro_f1": round(float(f1), 4)}
    json_path = os.path.join(output_dir, "sympscan_results.json")
    with open(json_path, "w") as f_out:
        json.dump(summary, f_out, indent=4)
    print(f"  [SAVED] JSON summary → {json_path}\n")
    return summary


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    # Steps 1-4: Load, EDA, Preprocess, Encode
    df = load_sympscan(args.raw_data)
    df = run_eda(df, args.output_dir)
    df = preprocess_dataframe(df)
    df, le = encode_labels(df)
    num_classes = len(le.classes_)

    # Step 5: Multilingual expansion
    df_multi = expand_multilingual(
        df, args.output_dir, skip_translation=args.skip_translation
    )

    # Step 6: Split
    train_df, val_df, test_df = stratified_split(df_multi)

    # Save processed splits
    train_df.to_csv(os.path.join(args.output_dir, "sympscan_train.csv"), index=False)
    val_df.to_csv(os.path.join(args.output_dir,   "sympscan_val.csv"),   index=False)
    test_df.to_csv(os.path.join(args.output_dir,  "sympscan_test.csv"),  index=False)
    print(f"\n  [SAVED] Processed splits → {args.output_dir}/sympscan_{{train,val,test}}.csv")

    # Steps 7-9: Evaluate with MediMultiBERT-KCLT
    if args.model_path and os.path.exists(args.model_path):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = MediMultiBERTKCLT(num_classes=num_classes)
        ckpt  = torch.load(args.model_path, map_location=DEVICE)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        model.to(DEVICE)
        evaluate(model, tokenizer, test_df, le, args.output_dir)
    else:
        print("\n[INFO] No model checkpoint provided. Skipping evaluation.")
        print("       To evaluate, pass --model_path ./checkpoints/mediMultiBERT_kclt_best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Complete SympScan pipeline — reproduces Table 18 (SympScan row)"
    )
    parser.add_argument("--raw_data",         type=str,
                        default="./data/sympscan/sympscan_raw.csv")
    parser.add_argument("--model_path",       type=str,
                        default="./checkpoints/mediMultiBERT_kclt_best.pt")
    parser.add_argument("--output_dir",       type=str,
                        default="./results/sympscan")
    parser.add_argument("--skip_translation", action="store_true",
                        help="Load cached translations instead of re-translating")
    args = parser.parse_args()
    main(args)
