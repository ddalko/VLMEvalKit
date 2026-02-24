import argparse
import datetime
import os
from tqdm import tqdm
import json
import re
import string
import unicodedata
import numpy as np

def normalize_answer(s: str) -> str:
    """Lowercase, remove punctuation/articles/extra whitespace."""
    s = unicodedata.normalize("NFD", s)

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))

def get_tokens(s: str):
    return normalize_answer(s).split()

def compute_exact(gold: str, pred: str) -> int:
    return int(normalize_answer(gold) == normalize_answer(pred))

def compute_prf1(gold: str, pred: str):
    """Return precision, recall, f1 for one pair (SQuAD-style token overlap)."""
    gold_toks = get_tokens(gold)
    pred_toks = get_tokens(pred)
    common = set(gold_toks) & set(pred_toks)
    num_same = sum(min(gold_toks.count(tok), pred_toks.count(tok)) for tok in common)

    if num_same == 0:
        return 0.0, 0.0, 0.0

    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1

def CQA_evaluate(golds, predictions):
    """
    golds: list of gold answers (one per sample, string)
    predictions: list of predicted answers (one per sample, string)
    """
    ems, precisions, recalls, f1s = [], [], [], []

    for gold, pred in zip(golds, predictions):
        ems.append(compute_exact(gold, pred))
        p, r, f1 = compute_prf1(gold, pred)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    em = np.mean(ems)
    p = np.mean(precisions)
    r = np.mean(recalls)
    f1 = np.mean(f1s)

    return {
        "EM": em,
        #"Precision": p,
        #"Recall": r,
        "F1": f1
    }, precisions, recalls, f1s

# p = '/workspace/outputs/CRUX/internvl3_5_38b_26000/cot_20260220_072941.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_30000/cot_20260221_053808.jsonl'

# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_500/cot_20260222_034828.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_600/cot_20260222_054529.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_700/cot_20260222_060947.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_800/cot_20260222_063630.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_900/cot_20260222_070207.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_900/cot_20260222_070207.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_1000/cot_20260222_080109.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_1100/cot_20260222_090051.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_100/cot_20260222_130038.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_200/cot_20260222_143217.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_300/cot_20260222_235159.jsonl'
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_1100/cot_20260222_090051.jsonl'
p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_1100/cot_20260222_090051.jsonl'

# LoRA rank 32
# p = '/workspace/outputs/CRUX/internvl3_5_38b_crit_1100/cot_20260223_032540.jsonl'

# p = '/workspace/outputs/CRUX/test/500.jsonl'
# p = '/workspace/outputs/CRUX/test/600.jsonl'
# p = '/workspace/outputs/CRUX/test/700.jsonl'
# p = '/workspace/outputs/CRUX/test/800.jsonl'
with open(p) as f:
    results = [json.loads(line) for line in f]

for split in ["natural_image", "video", "scientific_paper"]:
    split_results = [r for r in results if r["split"] == split]
    golds = [r["gt"] for r in split_results]
    predictions = [r["parsed_prediction"].split("Answer:")[-1].strip() for r in split_results]
    scores, _, _, _ = CQA_evaluate(golds, predictions)
    print(f"Scores on {split} split: {scores}")

golds = [r["gt"] for r in results]
predictions = [r["parsed_prediction"].split("Answer:")[-1].strip() for r in results]
scores, _, _, _ = CQA_evaluate(golds, predictions)
print(f"Overall Scores: {scores}")