"""
Phase 4 & 5 - Pre-trained Models + Fine-tuning
Fine-tunes DistilBERT (a distilled BERT) on SST-2 for sentiment
classification using the HuggingFace Trainer API.
"""

import numpy as np
from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import accuracy_score, f1_score

from preprocessing import load_classification_dataset, TextClassificationDataset
from transformers import AutoTokenizer


MODEL_NAME = "distilbert-base-uncased"   # swap for "bert-base-uncased" or "t5-small"
OUTPUT_DIR = "./results/sentiment-distilbert"


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average="weighted"),
    }


def main(dataset_name="sst2", epochs=2, batch_size=16, max_length=128):
    train, val, test, text_col, label_col = load_classification_dataset(dataset_name)
    num_labels = len(set(train[label_col]))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=num_labels
    )

    train_ds = TextClassificationDataset(train, tokenizer, text_col, label_col, max_length)
    val_ds = TextClassificationDataset(val, tokenizer, text_col, label_col, max_length)
    test_ds = TextClassificationDataset(test, tokenizer, text_col, label_col, max_length)

    args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )

    trainer.train()

    test_results = trainer.evaluate(test_ds)
    print("Test set results:", test_results)

    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Model saved to {OUTPUT_DIR}")

    return trainer, test_results


if __name__ == "__main__":
    main()
