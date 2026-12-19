"""Translate the test set with a checkpoint and score it with BLEU or BERTScore
when French references are available."""

import argparse
import math

import sacrebleu
import torch
from tqdm import tqdm

from joker_pun.common import chunk, load_json, save_json
from joker_pun.translate import load_model, to_records


def translate(model, tok, texts, batch_size, beams):
    preds = []
    for batch in tqdm(chunk(texts, batch_size), total=math.ceil(len(texts) / batch_size)):
        enc = tok(batch, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, num_beams=beams, max_length=72, repetition_penalty=1.1)
        preds.extend(tok.batch_decode(out, skip_special_tokens=True))
    return preds


def score(preds, refs, metric):
    if metric == "bleu":
        return "BLEU", sacrebleu.corpus_bleu(preds, [refs]).score
    from bert_score import score as bertscore

    _, _, f1 = bertscore(preds, refs, lang="fr", verbose=True)
    return "BERTScore F1", f1.mean().item() * 100


def main(argv=None):
    ap = argparse.ArgumentParser(prog="joker evaluate", description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test_json", required=True)
    ap.add_argument("--output_json", default="output/evaluation.json")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--beam", type=int, default=6)
    ap.add_argument("--metric", choices=["bleu", "bertscore", "none"], default="bleu")
    ap.add_argument("--run_id", default="UTBNLP_task2_full_ft")
    args = ap.parse_args(argv)

    data = load_json(args.test_json)
    tok, model = load_model(args.checkpoint)
    preds = translate(model, tok, [ex["en"] for ex in data], args.batch_size, args.beam)
    save_json(to_records(data, preds, args.run_id), args.output_json)
    print(f"Saved {len(preds)} translations to {args.output_json}")

    if args.metric == "none":
        return
    if not all(ex.get("fr") for ex in data):
        print("The test file has no French references, skipping metrics.")
        return
    name, value = score(preds, [ex["fr"] for ex in data], args.metric)
    print(f"{name}: {value:.2f}")
