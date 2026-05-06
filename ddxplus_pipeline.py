"""
ddxplus_pipeline.py
-------------------
Complete end-to-end pipeline for the DDXPlus dataset.
Covers: loading → verbalization → EDA → multilingual expansion →
        preprocessing → train/val/test split → MediMultiBERT-KCLT evaluation.

Reproduces the DDXPlus row of Table 18 (Section 4.9.4):
    Accuracy: 0.917 | Macro-F1: 0.913 | Precision: 0.916 | Recall: 0.911

Dataset source:
    Tchango, A. F., Goel, R., Wen, Z., Martel, J., & Ghosn, J. (2022).
    DDXPlus: A New Dataset For Automatic Medical Diagnosis.
    NeurIPS 2022 Datasets and Benchmarks Track.
    GitHub : https://github.com/mila-iqia/ddxplus
    Figshare: https://figshare.com/articles/dataset/DDXPlus_Dataset_English_/22687585
    License: CC BY 4.0

Usage:
    # Step 1 — Download DDXPlus (English version) from figshare and unzip to:
    #           ./data/ddxplus/release_train_patients.csv
    #           ./data/ddxplus/release_conditions.json
    #           ./data/ddxplus/release_evidences.json
    #
    # Step 2 — Run full pipeline
    python ddxplus_pipeline.py \
        --patients_path   ./data/ddxplus/release_train_patients.csv \
        --conditions_path ./data/ddxplus/release_conditions.json \
        --evidences_path  ./data/ddxplus/release_evidences.json \
        --model_path      ./checkpoints/mediMultiBERT_kclt_best.pt \
        --output_dir      ./results/ddxplus \
        --sample_size     10000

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
SAMPLE_SIZE = 10000     # Stratified sample from 1.3M records
LANGUAGES   = ["English", "French"]   # DDXPlus natively bilingual (EN + FR)
LANG_CODES  = {"English": "en", "French": "fr"}

torch.manual_seed(SEED)
np.random.seed(SEED)


# ══════════════════════════════════════════════
# STEP 1: LOAD RAW DDXPlus DATA
# ══════════════════════════════════════════════
def load_ddxplus(patients_path, conditions_path, evidences_path):
    """
    Load DDXPlus patient records, conditions metadata, and evidence metadata.

    DDXPlus patient CSV columns (English version):
        AGE, SEX, PATHOLOGY, EVIDENCES, DIFFERENTIAL_DIAGNOSIS, INITIAL_EVIDENCE
    """
    print("\n[STEP 1] Loading DDXPlus raw data ...")

    df = pd.read_csv(patients_path, low_memory=False)
    print(f"  Total patient records: {len(df):,}")
    print(f"  Pathologies          : {df['PATHOLOGY'].nunique()}")
    print(f"  Columns              : {list(df.columns)}")

    with open(conditions_path, "r") as f:
        conditions = json.load(f)
    with open(evidences_path, "r") as f:
        evidences = json.load(f)

    print(f"  Conditions loaded    : {len(conditions)}")
    print(f"  Evidences loaded     : {len(evidences)}")
    return df, conditions, evidences


# ══════════════════════════════════════════════
# STEP 2: STRATIFIED SAMPLING
# ══════════════════════════════════════════════
def stratified_sample(df, sample_size=SAMPLE_SIZE):
    """
    Stratified sample by PATHOLOGY to ensure ~equal representation
    of all 49 pathologies in the sampled subset.
    """
    print(f"\n[STEP 2] Stratified sampling ({sample_size:,} records) ...")
    n_classes  = df["PATHOLOGY"].nunique()
    per_class  = sample_size // n_classes
    remainder  = sample_size % n_classes

    sampled = []
    for i, (path, grp) in enumerate(df.groupby("PATHOLOGY")):
        n = per_class + (1 if i < remainder else 0)
        n = min(n, len(grp))
        sampled.append(grp.sample(n=n, random_state=SEED))

    df_sampled = pd.concat(sampled, ignore_index=True)
    print(f"  Sampled {len(df_sampled):,} records across "
          f"{df_sampled['PATHOLOGY'].nunique()} pathologies")
    return df_sampled


# ══════════════════════════════════════════════
# STEP 3: VERBALIZATION
# ══════════════════════════════════════════════
def parse_evidences(evidence_str, evidences_meta):
    """
    Parse the EVIDENCES column (JSON-like string) into human-readable symptoms.
    DDXPlus evidences are encoded as IDs; we decode using evidences metadata.
    """
    try:
        ev_list = json.loads(evidence_str.replace("'", '"'))
    except Exception:
        return []

    symptoms = []
    for ev in ev_list:
        # ev is either a string ID or "ID_V_value" for multi-choice
        ev_id = ev.split("_V_")[0] if "_V_" in str(ev) else str(ev)
        if ev_id in evidences_meta:
            name = evidences_meta[ev_id].get("question_en",
                   evidences_meta[ev_id].get("question", ev_id))
            # Clean up question formatting
            name = re.sub(r"\?$", "", name).strip().lower()
            symptoms.append(name)
    return symptoms


def verbalize_patient(row, evidences_meta):
    """
    Convert a structured DDXPlus patient record into a natural language narrative.

    Template:
    "The patient is a {age}-year-old {sex} presenting with {symptoms}.
     Relevant history includes {antecedents}."
    """
    age = int(row.get("AGE", 0))
    sex = "male" if str(row.get("SEX", "M")).upper() == "M" else "female"

    evidences_raw = str(row.get("EVIDENCES", "[]"))
    symptoms_all  = parse_evidences(evidences_raw, evidences_meta)

    # Split into presenting symptoms (first 5) and history (rest)
    presenting  = symptoms_all[:5]
    history     = symptoms_all[5:10]

    if presenting:
        symptom_str = ", ".join(presenting)
    else:
        symptom_str = "unspecified symptoms"

    if history:
        history_str = ", ".join(history)
        narrative = (f"The patient is a {age}-year-old {sex} presenting with "
                     f"{symptom_str}. Relevant history includes {history_str}.")
    else:
        narrative = (f"The patient is a {age}-year-old {sex} presenting with "
                     f"{symptom_str}.")

    return narrative


def verbalize_dataset(df_sampled, evidences_meta):
    print("\n[STEP 3] Verbalizing structured DDXPlus records into narratives ...")
    narratives = []
    for _, row in tqdm(df_sampled.iterrows(), total=len(df_sampled),
                       desc="  Verbalizing"):
        narratives.append(verbalize_patient(row, evidences_meta))

    df_sampled = df_sampled.copy()
    df_sampled["text"]     = narratives
    df_sampled["label"]    = df_sampled["PATHOLOGY"]
    df_sampled["language"] = "English"

    print(f"  Verbalization complete. Sample narrative:")
    print(f"  '{narratives[0]}'")
    return df_sampled[["text", "label", "language"]]


# ══════════════════════════════════════════════
# STEP 4: EDA
# ══════════════════════════════════════════════
def run_eda(df, output_dir):
    print("\n[STEP 4] Exploratory Data Analysis ...")
    os.makedirs(output_dir, exist_ok=True)

    counts = df["label"].value_counts()
    df["token_count"] = df["text"].apply(lambda x: len(str(x).split()))

    print(f"  Total samples     : {len(df)}")
    print(f"  Pathologies       : {df['label'].nunique()}")
    print(f"  Min samples/class : {counts.min()} ({counts.idxmin()})")
    print(f"  Max samples/class : {counts.max()} ({counts.idxmax()})")
    print(f"  Mean samples/class: {counts.mean():.1f}")
    print(f"  Token length — Mean: {df['token_count'].mean():.1f} | "
          f"95th%: {df['token_count'].quantile(0.95):.0f} | "
          f"Max: {df['token_count'].max()}")

    fig, ax = plt.subplots(figsize=(14, 10))
    counts.sort_values().plot(kind="barh", ax=ax, color="#4C72B0")
    ax.set_title("DDXPlus — Pathology Distribution (10K subset)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Samples")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ddxplus_class_distribution.png"), dpi=150)
    plt.close()
    print(f"  [SAVED] Class distribution → {output_dir}/ddxplus_class_distribution.png")
    return df


# ══════════════════════════════════════════════
# STEP 5: PREPROCESSING
# ══════════════════════════════════════════════
def preprocess_text(text):
    text = str(text)
    text = re.sub(r"[\u200b\u200c\u200d\u200e\u200f\ufeff]", "", text)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_dataframe(df):
    print("\n[STEP 5] Preprocessing ...")
    df["text"] = df["text"].apply(preprocess_text)
    before = len(df)
    df = df[df["text"].str.len() > 10].reset_index(drop=True)
    print(f"  Removed {before - len(df)} near-empty samples.")
    return df


# ══════════════════════════════════════════════
# STEP 6: LABEL ENCODING
# ══════════════════════════════════════════════
def encode_labels(df):
    print("\n[STEP 6] Label encoding ...")
    le = LabelEncoder()
    df["label_idx"] = le.fit_transform(df["label"])
    print(f"  {len(le.classes_)} pathology classes encoded.")
    return df, le


# ══════════════════════════════════════════════
# STEP 7: MULTILINGUAL EXPANSION (EN + FR only)
# ══════════════════════════════════════════════
def add_french(df_en, output_dir, skip_translation=False):
    """
    DDXPlus is natively available in French.
    We translate the verbalized English narratives to French
    (as the structured French records use different field formats).
    """
    print("\n[STEP 7] Adding French language (translation of verbalized EN) ...")
    cache_path = os.path.join(output_dir, "ddxplus_french.csv")

    if skip_translation and os.path.exists(cache_path):
        print(f"  Loading cached French translation: {cache_path}")
        df_fr = pd.read_csv(cache_path)
    else:
        try:
            from deep_translator import GoogleTranslator
        except ImportError:
            raise ImportError("Install deep-translator: pip install deep-translator")

        translator = GoogleTranslator(source="en", target="fr")
        translated = []
        for text in tqdm(df_en["text"].tolist(),
                         desc="  Translating EN → FR", leave=False):
            try:
                translated.append(translator.translate(text[:4900]))
            except Exception:
                translated.append(text)

        df_fr = df_en.copy()
        df_fr["text"]     = translated
        df_fr["language"] = "French"
        df_fr.to_csv(cache_path, index=False)
        print(f"  [SAVED] {cache_path}")

    df_multi = pd.concat([df_en, df_fr], ignore_index=True)
    print(f"  Total multilingual samples: {len(df_multi)}")
    return df_multi


# ══════════════════════════════════════════════
# STEP 8: TRAIN / VAL / TEST SPLIT
# ══════════════════════════════════════════════
def stratified_split(df_multi):
    print("\n[STEP 8] Stratified split (70/15/15) ...")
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
    print(f"  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    return (train_df.reset_index(drop=True),
            val_df.reset_index(drop=True),
            test_df.reset_index(drop=True))


# ══════════════════════════════════════════════
# STEP 9: PYTORCH DATASET
# ══════════════════════════════════════════════
class DDXPlusDataset(Dataset):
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
# STEP 10: MODEL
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
# STEP 11: EVALUATION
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
    print("\n[STEP 11] Evaluation ...")
    num_classes = len(le.classes_)
    dataset = DDXPlusDataset(test_df, tokenizer)
    loader  = DataLoader(dataset, batch_size=BATCH_SIZE,
                         shuffle=False, num_workers=2, pin_memory=True)
    y_true, y_pred = run_inference(model, loader)

    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    acc = (y_true == y_pred).mean()

    print("\n" + "=" * 60)
    print("  DDXPlus Cross-Dataset Results (Table 18)")
    print("=" * 60)
    print(f"  Accuracy        : {acc:.4f}")
    print(f"  Macro-Precision : {prec:.4f}")
    print(f"  Macro-Recall    : {rec:.4f}")
    print(f"  Macro-F1        : {f1:.4f}")
    print("=" * 60)

    # Per-language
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

    # Save classification report
    report_path = os.path.join(output_dir, "ddxplus_classification_report.txt")
    with open(report_path, "w") as f_out:
        f_out.write(classification_report(
            y_true, y_pred, target_names=le.classes_, zero_division=0
        ))
    print(f"\n  [SAVED] Classification report → {report_path}")

    # Confusion matrix (49 classes — use smaller font)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
    fig, ax = plt.subplots(figsize=(22, 20))
    sns.heatmap(cm_norm, annot=False, cmap="Blues",
                xticklabels=le.classes_, yticklabels=le.classes_, ax=ax,
                linewidths=0.2, linecolor="lightgrey", vmin=0, vmax=1)
    ax.set_title("DDXPlus — Normalised Confusion Matrix (MediMultiBERT-KCLT)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    plt.xticks(rotation=90, fontsize=7); plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "ddxplus_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] Confusion matrix → {cm_path}")

    summary = {"accuracy": round(float(acc), 4),
               "macro_precision": round(float(prec), 4),
               "macro_recall":    round(float(rec),  4),
               "macro_f1":        round(float(f1),   4)}
    json_path = os.path.join(output_dir, "ddxplus_results.json")
    with open(json_path, "w") as f_out:
        json.dump(summary, f_out, indent=4)
    print(f"  [SAVED] JSON summary → {json_path}\n")
    return summary


# ══════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    # Steps 1-2: Load and sample
    df_raw, conditions, evidences = load_ddxplus(
        args.patients_path, args.conditions_path, args.evidences_path
    )
    df_sampled = stratified_sample(df_raw, sample_size=args.sample_size)

    # Step 3: Verbalize
    df_en = verbalize_dataset(df_sampled, evidences)

    # Steps 4-6: EDA, Preprocess, Encode
    df_en = run_eda(df_en, args.output_dir)
    df_en = preprocess_dataframe(df_en)
    df_en, le = encode_labels(df_en)

    # Step 7: Add French
    df_multi = add_french(df_en, args.output_dir,
                          skip_translation=args.skip_translation)

    # Step 8: Split
    train_df, val_df, test_df = stratified_split(df_multi)

    # Save splits
    train_df.to_csv(os.path.join(args.output_dir, "ddxplus_train.csv"), index=False)
    val_df.to_csv(os.path.join(args.output_dir,   "ddxplus_val.csv"),   index=False)
    test_df.to_csv(os.path.join(args.output_dir,  "ddxplus_test.csv"),  index=False)
    print(f"\n  [SAVED] Splits → {args.output_dir}/ddxplus_{{train,val,test}}.csv")

    # Steps 9-11: Evaluate
    if args.model_path and os.path.exists(args.model_path):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model     = MediMultiBERTKCLT(num_classes=len(le.classes_))
        ckpt      = torch.load(args.model_path, map_location=DEVICE)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
        model.to(DEVICE)
        evaluate(model, tokenizer, test_df, le, args.output_dir)
    else:
        print("\n[INFO] No model checkpoint provided. Skipping evaluation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Complete DDXPlus pipeline — reproduces Table 18 (DDXPlus row)"
    )
    parser.add_argument("--patients_path",    type=str,
                        default="./data/ddxplus/release_train_patients.csv")
    parser.add_argument("--conditions_path",  type=str,
                        default="./data/ddxplus/release_conditions.json")
    parser.add_argument("--evidences_path",   type=str,
                        default="./data/ddxplus/release_evidences.json")
    parser.add_argument("--model_path",       type=str,
                        default="./checkpoints/mediMultiBERT_kclt_best.pt")
    parser.add_argument("--output_dir",       type=str,
                        default="./results/ddxplus")
    parser.add_argument("--sample_size",      type=int,
                        default=10000)
    parser.add_argument("--skip_translation", action="store_true",
                        help="Load cached French translation if available")
    args = parser.parse_args()
    main(args)
