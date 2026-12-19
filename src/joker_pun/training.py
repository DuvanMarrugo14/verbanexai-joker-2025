import torch
from datasets import load_dataset
from transformers import MBart50TokenizerFast, Seq2SeqTrainer, Seq2SeqTrainingArguments

from joker_pun.common import BASE_MODEL, SRC_LANG, TGT_LANG

MAX_LENGTH = 128


def load_tokenizer(special_tokens=None):
    tok = MBart50TokenizerFast.from_pretrained(BASE_MODEL, src_lang=SRC_LANG, tgt_lang=TGT_LANG)
    if special_tokens:
        tok.add_special_tokens({"additional_special_tokens": special_tokens})
    return tok


def tokenize_splits(train, test, tok):
    data = load_dataset("json", data_files={"train": train, "test": test})

    def encode(batch):
        return tok(
            batch["en"], text_target=batch["fr"], truncation=True, padding="max_length", max_length=MAX_LENGTH
        )

    return data.map(encode, batched=True, remove_columns=data["train"].column_names)


def train(model, tok, splits, output_dir, epochs, **kwargs):
    trainer = Seq2SeqTrainer(
        model=model,
        args=Seq2SeqTrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=8,
            fp16=torch.cuda.is_available(),
            report_to="none",
            **kwargs,
        ),
        train_dataset=splits["train"],
        eval_dataset=splits["test"],
        processing_class=tok,
    )
    trainer.train()
    return trainer
