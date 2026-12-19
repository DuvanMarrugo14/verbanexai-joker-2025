"""Translate with beam search, forcing the French pun from the dictionary when the
English sentence contains a known pun, and keep the highest scoring beam."""

import argparse
import math

import torch
from tqdm import tqdm

from joker_pun.common import chunk, find_pun, load_json, save_json
from joker_pun.translate import load_model, to_records

BEAMS, RETURNED, MAX_LENGTH = 8, 5, 72


def best_beam(model, tok, texts, force=None):
    enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **enc,
            num_beams=BEAMS,
            num_return_sequences=RETURNED,
            output_scores=True,
            return_dict_in_generate=True,
            force_words_ids=force,
            max_length=MAX_LENGTH,
        )
    seqs = out.sequences.view(len(texts), RETURNED, -1)
    scores = out.sequences_scores.view(len(texts), RETURNED)
    return [tok.decode(b[s.argmax().item()], skip_special_tokens=True) for b, s in zip(seqs, scores)]


def translate_batch(model, tok, batch, pun_map):
    matches = [find_pun(ex["en"], pun_map) for ex in batch]
    preds = [None] * len(batch)
    plain = [i for i, m in enumerate(matches) if m is None]
    if plain:
        for i, pred in zip(plain, best_beam(model, tok, [batch[i]["en"] for i in plain])):
            preds[i] = pred
    for i, match in enumerate(matches):
        if match:
            ids = tok(match[1], add_special_tokens=False).input_ids
            preds[i] = best_beam(model, tok, [batch[i]["en"]], force=[ids])[0]
    return preds


def main(argv=None):
    ap = argparse.ArgumentParser(prog="joker decode", description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--pun_dict", required=True)
    ap.add_argument("--out", default="output/predictions.json")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--run_id", default="UTBNLP_task2_full_ft")
    args = ap.parse_args(argv)

    pun_map = load_json(args.pun_dict)
    data = load_json(args.test)
    tok, model = load_model(args.ckpt)
    preds = []
    for batch in tqdm(chunk(data, args.batch), total=math.ceil(len(data) / args.batch)):
        preds.extend(translate_batch(model, tok, batch, pun_map))
    save_json(to_records(data, preds, args.run_id), args.out)
    print(f"Saved {len(preds)} translations to {args.out}")
