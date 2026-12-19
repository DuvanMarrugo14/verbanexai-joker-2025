"""Full fine-tuning of mBART-50 for English to French pun translation."""

import argparse

from transformers import MBartForConditionalGeneration

from joker_pun.common import BASE_MODEL
from joker_pun.training import load_tokenizer, tokenize_splits, train


def main(argv=None):
    ap = argparse.ArgumentParser(prog="joker finetune", description=__doc__)
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--output_dir", default="checkpoints/mbart-pun")
    ap.add_argument("--epochs", type=int, default=10)
    args = ap.parse_args(argv)

    tok = load_tokenizer()
    model = MBartForConditionalGeneration.from_pretrained(BASE_MODEL)
    splits = tokenize_splits(args.train, args.test, tok)
    trainer = train(
        model, tok, splits, args.output_dir, args.epochs, save_total_limit=2, predict_with_generate=True
    )
    trainer.save_model(args.output_dir)
    tok.save_pretrained(args.output_dir)
    print("Model saved to", args.output_dir)
