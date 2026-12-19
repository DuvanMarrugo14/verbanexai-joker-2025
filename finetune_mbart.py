"""Full fine-tuning of mBART-50 for English to French pun translation."""

import argparse

from datasets import load_dataset
from transformers import (
    MBart50TokenizerFast,
    MBartForConditionalGeneration,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

BASE = "facebook/mbart-large-50-many-to-many-mmt"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--output_dir", default="./mbart-pun-checkpoint")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()

    data = load_dataset("json", data_files={"train": args.train, "test": args.test})
    tokenizer = MBart50TokenizerFast.from_pretrained(BASE, src_lang="en_XX", tgt_lang="fr_XX")
    model = MBartForConditionalGeneration.from_pretrained(BASE)

    def preprocess(batch):
        return tokenizer(
            batch["en"], text_target=batch["fr"], truncation=True, padding="max_length", max_length=128
        )

    tokenized = data.map(preprocess, batched=True, remove_columns=data["train"].column_names)
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=8,
            save_total_limit=2,
            fp16=True,
            predict_with_generate=True,
            report_to="none",
        ),
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["test"],
        processing_class=tokenizer,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
