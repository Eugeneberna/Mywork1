"""
confusion_matrix_per_language.py
---------------------------------

Requirements:
    pip install torch transformers scikit-learn pandas numpy tqdm matplotlib seaborn
"""

import os
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_NAME  = "xlm-roberta-base"
MAX_LENGTH  = 128
BATCH_SIZE  = 32
NUM_CLASSES = 24
SEED        = 42
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Symptom2Disease 24 disease class names (in label-index order)
DISEASE_LABELS = [
    "Acne", "Arthritis", "Bronchial Asthma", "Cervical Spondylosis",
    "Chicken Pox", "Common Cold", "Dengue", "Dimorphic Hemorrhoids",
    "Drug Reaction", "Fungal Infection", "Hypertension", "Impetigo",
    "Jaundice", "Malaria", "Migraine", "Pneumonia", "Psoriasis",
    "Typhoid", "Urinary Tract Infection", "Varicose Veins",
    "Allergy", "Diabetes", "Gastroenteritis", "Heart Attack"
]

LANGUAGES = ["English", "French", "Spanish", "Hindi", "Tamil"]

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
def get_predictions(model, loader):
    model.eval()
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


def plot_confusion_matrix(y_true, y_pred, title, save_path,
                          figsize=(18, 16), font_scale=0.7):
    """
    Plots and saves a normalised confusion matrix as a heatmap.
    Normalisation is row-wise (recall perspective).
    """
    cm      = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig, ax = plt.subplots(figsize=figsize)
    sns.set(font_scale=font_scale)
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=DISEASE_LABELS,
        yticklabels=DISEASE_LABELS,
        ax=ax,
        linewidths=0.3,
        linecolor="lightgrey",
        vmin=0.0,
        vmax=1.0
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label",      fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [SAVED] {save_path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main(args):
    os.makedirs(args.output_dir, exist_ok=True)

    # ── Load tokenizer & model ──────────────────
    print(f"\n[INFO] Loading tokenizer ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"[INFO] Loading model checkpoint: '{args.model_path}' ...")
    model = MediMultiBERTKCLT(num_classes=NUM_CLASSES)
    checkpoint = torch.load(args.model_path, map_location=DEVICE)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE)
    print(f"[INFO] Model loaded. Running on: {DEVICE}\n")

    # ── Load test data ──────────────────────────
    print(f"[INFO] Loading test data: '{args.test_data}' ...")
    df_test = pd.read_csv(args.test_data)
    assert {"text", "label", "language"}.issubset(df_test.columns), \
        "CSV must contain: text, label, language"

    all_y_true, all_y_pred = [], []

    # ── Per-language confusion matrices ─────────
    print("[INFO] Generating per-language confusion matrices ...\n")
    for lang in LANGUAGES:
        df_lang = df_test[df_test["language"] == lang].reset_index(drop=True)
        if len(df_lang) == 0:
            print(f"  [WARNING] No samples for '{lang}'. Skipping.")
            continue

        print(f"  Processing [{lang}] ({len(df_lang)} samples) ...")
        dataset = ClinicalNarrativeDataset(df_lang, tokenizer)
        loader  = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=2, pin_memory=True)

        y_true, y_pred = get_predictions(model, loader)
        all_y_true.extend(y_true)
        all_y_pred.extend(y_pred)

        save_path = os.path.join(
            args.output_dir, f"confusion_matrix_{lang.lower()}.png"
        )
        plot_confusion_matrix(
            y_true, y_pred,
            title=f"Confusion Matrix — {lang} (MediMultiBERT-KCLT)",
            save_path=save_path
        )

    # ── Figure 4A: Aggregate confusion matrix ───
    print(f"\n[INFO] Generating AGGREGATE confusion matrix (Figure 4A) ...")
    agg_path = os.path.join(args.output_dir, "confusion_matrix_aggregate_Fig4A.png")
    plot_confusion_matrix(
        np.array(all_y_true),
        np.array(all_y_pred),
        title="Confusion Matrix — All Languages Aggregate (Figure 4A)",
        save_path=agg_path,
        figsize=(20, 18)
    )

    # ── Figure 4B: Tamil-specific (already saved above, copy with Fig4B name) ──
    import shutil
    tamil_src = os.path.join(args.output_dir, "confusion_matrix_tamil.png")
    tamil_dst = os.path.join(args.output_dir, "confusion_matrix_tamil_Fig4B.png")
    if os.path.exists(tamil_src):
        shutil.copy(tamil_src, tamil_dst)
        print(f"  [SAVED] {tamil_dst}  (Figure 4B)")

    print(f"\n[INFO] All confusion matrices saved to: {args.output_dir}")
    print(f"[INFO] Figure 4A → confusion_matrix_aggregate_Fig4A.png")
    print(f"[INFO] Figure 4B → confusion_matrix_tamil_Fig4B.png\n")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Per-language confusion matrices — reproduces Figures 4A & 4B"
    )
    parser.add_argument("--model_path", type=str,
                        default="./checkpoints/mediMultiBERT_kclt_best.pt",
                        help="Path to trained MediMultiBERT-KCLT checkpoint")
    parser.add_argument("--test_data",  type=str,
                        default="./data/test_multilingual.csv",
                        help="Path to test CSV (columns: text, label, language)")
    parser.add_argument("--output_dir", type=str,
                        default="./results/confusion_matrices",
                        help="Directory to save confusion matrix images")
    args = parser.parse_args()
    main(args)
