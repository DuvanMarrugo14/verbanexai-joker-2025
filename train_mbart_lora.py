"""LoRA fine-tuning of mBART-50 on the tagged pun dataset."""

import argparse

from datasets import load_dataset
from peft import LoraConfig, get_peft_model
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
    ap.add_argument("--out", default="./mbart-pun-lora")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args()

    data = load_dataset("json", data_files={"train": args.train, "test": args.test})
    tok = MBart50TokenizerFast.from_pretrained(BASE, src_lang="en_XX", tgt_lang="fr_XX")
    tok.add_special_tokens({"additional_special_tokens": ["<PUN_EN>", "<PUN_FR>"]})
    base = MBartForConditionalGeneration.from_pretrained(BASE)
    base.resize_token_embeddings(len(tok))

    model = get_peft_model(
        base,
        LoraConfig(
            task_type="SEQ_2_SEQ_LM",
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
        ),
    )

    def prep(batch):
        return tok(batch["en"], text_target=batch["fr"], truncation=True, padding="max_length", max_length=128)

    ds = data.map(prep, batched=True, remove_columns=data["train"].column_names)
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=8,
            fp16=True,
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=ds["train"],
        eval_dataset=ds["test"],
        processing_class=tok,
    )
    trainer.train()
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    print("LoRA adapters saved to", args.out)


if __name__ == "__main__":
    main()
