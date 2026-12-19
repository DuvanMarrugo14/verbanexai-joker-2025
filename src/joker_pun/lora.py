"""LoRA fine-tuning of mBART-50 on the tagged pun dataset."""

import argparse

from peft import LoraConfig, get_peft_model
from transformers import MBartForConditionalGeneration

from joker_pun.common import BASE_MODEL
from joker_pun.training import load_tokenizer, tokenize_splits, train

LORA = LoraConfig(
    task_type="SEQ_2_SEQ_LM",
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="joker lora", description=__doc__)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--output_dir", default="checkpoints/mbart-pun-lora")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument(
        "--merge", action="store_true", help="merge the adapters into the base weights before saving"
    )
    args = ap.parse_args(argv)

    tok = load_tokenizer(["<PUN_EN>", "<PUN_FR>"])
    base = MBartForConditionalGeneration.from_pretrained(BASE_MODEL)
    base.resize_token_embeddings(len(tok))
    model = get_peft_model(base, LORA)
    train(
        model,
        tok,
        tokenize_splits(args.train, args.test, tok),
        args.output_dir,
        args.epochs,
        save_strategy="no",
    )

    if args.merge:
        model = model.merge_and_unload()
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tok.save_pretrained(args.output_dir)
    print("Saved to", args.output_dir)
