"""Tag puns with <PUN_EN>/<PUN_FR> markers and oversample the rows that contain one."""

import argparse

from datasets import concatenate_datasets, load_dataset

from joker_pun.common import find_pun, load_json, save_json


def tag_sentence(text, pun, tag):
    i = text.lower().find(pun.lower())
    if i == -1:
        return text
    j = i + len(pun)
    return f"{text[:i]}{tag} {text[i:j]} {tag}{text[j:]}"


def tag_file(path, pun_map, oversample=1):
    ds = load_dataset("json", data_files=path)["train"]
    if "fr" not in ds.column_names:
        ds = ds.add_column("fr", [""] * len(ds))

    def add_tags(ex):
        match = find_pun(ex["en"], pun_map)
        ex["has_pun"] = match is not None
        if match:
            eng, fra = match
            ex["en"] = tag_sentence(ex["en"], eng, "<PUN_EN>")
            ex["fr"] = tag_sentence(ex["fr"], fra, "<PUN_FR>")
        return ex

    ds = ds.map(add_tags)
    if oversample > 1:
        puns = ds.filter(lambda x: x["has_pun"])
        rest = ds.filter(lambda x: not x["has_pun"])
        ds = concatenate_datasets([rest] + [puns] * oversample).shuffle(seed=42)
    return ds.remove_columns("has_pun").to_list()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="joker tag", description=__doc__)
    ap.add_argument("--train_in", required=True)
    ap.add_argument("--test_in", required=True)
    ap.add_argument("--pun_dict", required=True, help="JSON object mapping English puns to French")
    ap.add_argument("--train_out", default="data/train_tagged.json")
    ap.add_argument("--test_out", default="data/test_tagged.json")
    ap.add_argument("--oversample", type=int, default=3, help="times each pun row is repeated")
    args = ap.parse_args(argv)

    pun_map = load_json(args.pun_dict)
    save_json(tag_file(args.train_in, pun_map, args.oversample), args.train_out)
    save_json(tag_file(args.test_in, pun_map), args.test_out)
    print("Saved", args.train_out, "and", args.test_out)
