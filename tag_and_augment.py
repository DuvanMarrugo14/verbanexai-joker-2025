"""Tag puns with <PUN_EN>/<PUN_FR> markers and oversample the rows that contain one."""

import argparse
import json
import pathlib

from datasets import concatenate_datasets, load_dataset


def load_json(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def tag_sentence(text, pun, tag):
    i = text.lower().find(pun.lower())
    if i == -1:
        return text
    j = i + len(pun)
    return f"{text[:i]}{tag} {text[i:j]} {tag}{text[j:]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train_in", required=True)
    ap.add_argument("--test_in", required=True)
    ap.add_argument("--pun_dict", required=True, help="JSON object mapping English puns to French")
    ap.add_argument("--train_out", default="train_tagged.json")
    ap.add_argument("--test_out", default="test_tagged.json")
    ap.add_argument("--oversample", type=int, default=3, help="times each pun row is repeated")
    args = ap.parse_args()

    pun_map = load_json(args.pun_dict)

    def process(path, is_train):
        ds = load_dataset("json", data_files=path)["train"]
        if "fr" not in ds.column_names:
            ds = ds.add_column("fr", [""] * len(ds))

        def add_tags(ex):
            for eng, fra in pun_map.items():
                if eng.lower() in ex["en"].lower():
                    ex["en"] = tag_sentence(ex["en"], eng, "<PUN_EN>")
                    ex["fr"] = tag_sentence(ex["fr"], fra, "<PUN_FR>")
                    ex["has_pun"] = True
                    return ex
            ex["has_pun"] = False
            return ex

        ds = ds.map(add_tags)
        if is_train and args.oversample > 1:
            puns = ds.filter(lambda x: x["has_pun"])
            rest = ds.filter(lambda x: not x["has_pun"])
            ds = concatenate_datasets([rest] + [puns] * args.oversample).shuffle(seed=42)
        return ds.remove_columns("has_pun")

    for ds, out in ((process(args.train_in, True), args.train_out), (process(args.test_in, False), args.test_out)):
        pathlib.Path(out).write_text(json.dumps(ds.to_list(), ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", args.train_out, "and", args.test_out)


if __name__ == "__main__":
    main()
