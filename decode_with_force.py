"""Translate with beam search, forcing the French pun from the dictionary when the
English sentence contains a known pun, and keep the highest scoring beam."""

import argparse
import json
import math
import pathlib

import torch
from tqdm import tqdm
from transformers import MBart50TokenizerFast, MBartForConditionalGeneration


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def chunk(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--pun_dict", required=True)
    ap.add_argument("--out", default="pun_inference_output.json")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--run_id", default="UTBNLP_task2_full_ft")
    args = ap.parse_args()

    pun_map = load_json(args.pun_dict)
    data = load_json(args.test)
    tok = MBart50TokenizerFast.from_pretrained(args.ckpt, src_lang="en_XX", tgt_lang="fr_XX")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MBartForConditionalGeneration.from_pretrained(args.ckpt).to(device).eval()

    def best_beam(texts, force=None):
        enc = tok(texts, return_tensors="pt", padding=True).to(device)
        out = model.generate(
            **enc,
            num_beams=8,
            num_return_sequences=5,
            output_scores=True,
            return_dict_in_generate=True,
            force_words_ids=force,
            max_length=72,
        )
        seqs = out.sequences.view(len(texts), 5, -1)
        scores = out.sequences_scores.view(len(texts), 5)
        return [tok.decode(b[s.argmax().item()], skip_special_tokens=True) for b, s in zip(seqs, scores)]

    records = []
    for batch in tqdm(chunk(data, args.batch), total=math.ceil(len(data) / args.batch)):
        targets = [
            next((fra for eng, fra in pun_map.items() if eng.lower() in ex["en"].lower()), None) for ex in batch
        ]
        preds = [None] * len(batch)
        plain = [i for i, t in enumerate(targets) if t is None]
        if plain:
            for i, pred in zip(plain, best_beam([batch[i]["en"] for i in plain])):
                preds[i] = pred
        for i, target in enumerate(targets):
            if target is not None:
                ids = tok(target, add_special_tokens=False).input_ids
                preds[i] = best_beam([batch[i]["en"]], force=[ids])[0]
        for ex, pred in zip(batch, preds):
            records.append({"run_id": args.run_id, "manual": 0, "id_en": ex["id_en"], "en": ex["en"], "fr": pred})

    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} translations to {args.out}")


if __name__ == "__main__":
    main()
