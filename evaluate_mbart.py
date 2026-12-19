"""Translate the test set with a checkpoint and score it with BLEU or BERTScore
when French references are available."""

import argparse
import json
import math
import pathlib

import sacrebleu
import torch
from tqdm import tqdm
from transformers import MBart50TokenizerFast, MBartForConditionalGeneration


def chunk(items, n):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test_json", required=True)
    ap.add_argument("--output_json", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--beam", type=int, default=6)
    ap.add_argument("--metrics", choices=["auto", "bleu", "bertscore", "none"], default="auto")
    ap.add_argument("--run_id", default="UTBNLP_task2_full_ft")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = MBart50TokenizerFast.from_pretrained(args.checkpoint, src_lang="en_XX", tgt_lang="fr_XX")
    model = MBartForConditionalGeneration.from_pretrained(args.checkpoint).to(device).eval()

    data = json.loads(pathlib.Path(args.test_json).read_text(encoding="utf-8"))
    texts = [ex["en"] for ex in data]

    preds = []
    for batch in tqdm(chunk(texts, args.batch_size), total=math.ceil(len(texts) / args.batch_size)):
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, num_beams=args.beam, max_length=72, repetition_penalty=1.1)
        preds.extend(tok.batch_decode(out, skip_special_tokens=True))

    records = [
        {"run_id": args.run_id, "manual": 0, "id_en": ex["id_en"], "en": ex["en"], "fr": pred}
        for ex, pred in zip(data, preds)
    ]
    pathlib.Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.output_json).write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(records)} translations to {args.output_json}")

    has_ref = all(ex.get("fr") for ex in data)
    metric = "bleu" if args.metrics == "auto" else args.metrics
    if metric == "none":
        return
    if not has_ref:
        print("The test file has no French references, skipping metrics.")
        return

    refs = [ex["fr"] for ex in data]
    if metric == "bleu":
        print(f"BLEU: {sacrebleu.corpus_bleu(preds, [refs]).score:.2f}")
    else:
        from bert_score import score

        _, _, f1 = score(preds, refs, lang="fr", verbose=True)
        print(f"BERTScore F1: {f1.mean().item() * 100:.2f}")


if __name__ == "__main__":
    main()
