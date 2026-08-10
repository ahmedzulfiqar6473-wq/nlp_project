"""
Phase 9 - Model Evaluation
Accuracy / F1 / confusion matrix for classification,
perplexity for language modeling, and BLEU for generation.
"""

import math
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import evaluate as hf_evaluate


def classification_report(y_true, y_pred, labels=None, save_path=None):
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="weighted")
    cm = confusion_matrix(y_true, y_pred)

    print(f"Accuracy: {acc:.4f}")
    print(f"F1 (weighted): {f1:.4f}")
    print("Confusion matrix:\n", cm)

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels) if labels else cm.shape[0])
    if labels:
        plt.xticks(tick_marks, labels, rotation=45)
        plt.yticks(tick_marks, labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Confusion matrix saved to {save_path}")
    else:
        plt.show()

    return {"accuracy": acc, "f1": f1, "confusion_matrix": cm.tolist()}


def perplexity(model, tokenizer, text, device="cpu"):
    """Computes perplexity of a causal LM on a given text."""
    encodings = tokenizer(text, return_tensors="pt").to(device)
    input_ids = encodings["input_ids"]
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
    return math.exp(outputs.loss.item())


def bleu_score(predictions, references):
    """predictions: list[str], references: list[list[str]] (one or more refs per prediction)"""
    bleu = hf_evaluate.load("bleu")
    result = bleu.compute(predictions=predictions, references=references)
    return result


if __name__ == "__main__":
    # quick smoke test with dummy data
    y_true = [0, 1, 1, 0, 1, 0, 0, 1]
    y_pred = [0, 1, 0, 0, 1, 1, 0, 1]
    classification_report(y_true, y_pred, labels=["negative", "positive"], save_path="cm_demo.png")
