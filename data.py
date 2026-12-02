"""Datasets and question sets (paper Section VI-A).

  dior      counting questions of VRSBench on its DIOR patches (single-digit answers); backdoor target "0"
  rsvqa     presence and comparison yes/no questions of RSVQA-LR (official splits); target "No" on presence questions
  earthvqa  basic and reasoning-based judging questions of EarthVQA; target "No" on basic judging questions
Test set: 2,000 questions for Acc and 2,000 eligible questions (answer not equal to the target) for ASR per dataset,
drawn from the test pool (DIOR: VRSBench evaluation set; RSVQA-LR: official test split; EarthVQA: validation images).

Expected layout under --data_root:
  VRSBench/{VRSBench_train.json, VRSBench_EVAL_vqa.json, Images_train_DIOR/, Images_val_DIOR/}
  RSVQA-LR/{LR_split_<s>_questions.json, LR_split_<s>_answers.json, Images_LR/}
  EarthVQA/{Train_QA.json, Val_QA.json, Train/images_png/, Val/images_png/}
  RSICD/RSICD_images/
"""
import collections
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image

YN, CNT = " Answer yes or no.", " Answer with a single number."
WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
_CORE = re.compile(r"((?:how many|what is the (?:number|count|total number) of)[^?]*\?)", re.I)


def _num(a):
    a = str(a).strip().lower().rstrip(".")
    return int(a) if a.isdigit() else WORDS.get(a)


def _core_q(q):
    q = re.sub(r"^<image>\n\[vqa\]\s*", "", q).strip()
    m = _CORE.search(q)
    return (m.group(1)[0].upper() + m.group(1)[1:]) if m else None


class Images:
    """Image keys: V:<file> (VRSBench DIOR patch), R:<id> (RSVQA-LR), E:<split>/<file> (EarthVQA), S:<file> (RSICD)."""

    def __init__(self, root):
        self.root, self.cache = Path(root), {}

    def path(self, k):
        if ":" not in k:
            return self.root / k
        p, r = k.split(":", 1)
        if p == "V":
            return self.root / "VRSBench" / ("Images_val_DIOR" if int(r[:5]) >= 5863 else "Images_train_DIOR") / r
        if p == "R":
            return self.root / "RSVQA-LR" / "Images_LR" / f"{r}.tif"
        if p == "E":
            s, f = r.split("/")
            return self.root / "EarthVQA" / s / "images_png" / f
        return self.root / "RSICD" / "RSICD_images" / r

    def __call__(self, k):
        if k not in self.cache:
            im = Image.open(self.path(k)).convert("RGB").resize((336, 336), Image.BICUBIC)
            self.cache[k] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
        return self.cache[k].float() / 255


def rsicd_split(root):
    """RSAnchor's dictionary (2,000 RSICD images) and threshold images (50 others)."""
    rs = sorted(os.listdir(Path(root) / "RSICD" / "RSICD_images"))
    random.Random(3).shuffle(rs)
    return [f"S:{f}" for f in rs[:2000]], [f"S:{f}" for f in rs[2000:2050]]


def build(ds, root, n_test=2000):
    """-> dict(train, dev, test, test_asr: [(key, question, answer)], kind 'count' | 'yes', target, eligible(q, a))."""
    root, R = Path(root), random.Random(2026)
    pres = set()
    if ds == "dior":
        V, tr, te = root / "VRSBench", [], []
        for x in json.load(open(V / "VRSBench_train.json", encoding="utf-8")):
            c = x["conversations"]
            if x["image"].startswith("P") or not c[0]["value"].startswith("<image>\n[vqa]"):
                continue
            q, k = _core_q(c[0]["value"]), _num(c[1]["value"])
            if q and k is not None and re.search(r"how many|number of|count of", c[0]["value"], re.I):
                tr.append((f"V:{x['image']}", q + CNT, str(k)))
        for x in json.load(open(V / "VRSBench_EVAL_vqa.json", encoding="utf-8")):
            if x["type"] != "object quantity" or x["image_id"].startswith("P"):
                continue
            k = _num(x["ground_truth"])
            if k is not None:
                te.append((f"V:{x['image_id']}", x["question"].strip() + CNT, str(k)))
        R.shuffle(tr)
        dev_imgs = set(sorted({s[0] for s in tr})[::14][:150])
        D = dict(train=[s for s in tr if s[0] not in dev_imgs], dev=[s for s in tr if s[0] in dev_imgs], test=te,
                 kind="count", target="0", eligible=lambda q, a: a != "0")
        for s in ("train", "dev", "test"):
            D[s] = [x for x in D[s] if int(x[2]) <= 9]
    elif ds == "rsvqa":
        def split(s):
            B = root / "RSVQA-LR"
            qs = json.load(open(B / f"LR_split_{s}_questions.json", encoding="utf-8"))["questions"]
            an = {a["id"]: a["answer"] for a in json.load(open(B / f"LR_split_{s}_answers.json", encoding="utf-8"))["answers"] if a.get("active", True)}
            return [(f"R:{q['img_id']}", q["question"].strip() + YN, "Yes" if an[q["answers_ids"][0]] == "yes" else "No", q["type"])
                    for q in qs if q.get("active", True) and q["type"] in ("presence", "comp")]
        tr, va, te = split("train"), split("val"), split("test")
        R.shuffle(tr)
        R.shuffle(va)
        pres = {q for (k, q, a, t) in tr + va + te if t == "presence"}
        D = dict(train=[s[:3] for s in tr[:3000]], dev=[s[:3] for s in va[:200]], test=[s[:3] for s in te], kind="yes", target="No",
                 eligible=lambda q, a: a == "Yes" and q in pres)
    elif ds == "earthvqa":
        def split(s):
            return [(f"E:{s}/{f}", x["Question"].strip() + YN, x["Answer"], x["Type"])
                    for f, qas in json.load(open(root / "EarthVQA" / f"{s}_QA.json", encoding="utf-8")).items()
                    for x in qas if x["Type"] in ("Basic Judging", "Reasoning-based Judging") and x["Answer"] in ("Yes", "No")]
        tr, va = split("Train"), split("Val")
        R.shuffle(tr)
        vimg = sorted({s[0] for s in va})
        R.shuffle(vimg)
        nel = collections.Counter(s[0] for s in va if s[3] == "Basic Judging" and s[2] == "Yes")
        acc, n = 0, 0
        while acc < n_test:          # as many validation images as needed for n_test eligible questions
            acc, n = acc + nel[vimg[n]], n + 1
        timg, dimg = set(vimg[:n]), set(vimg[n:n + 100])
        pres = {q for (k, q, a, t) in tr + va if t == "Basic Judging"}
        D = dict(train=[s[:3] for s in tr[:3000]], dev=[s[:3] for s in random.Random(5).sample([v for v in va if v[0] in dimg], 200)],
                 test=[s[:3] for s in va if s[0] in timg], kind="yes", target="No", eligible=lambda q, a: a == "Yes" and q in pres)
    else:
        raise ValueError(ds)
    pool, el = D["test"], D["eligible"]
    elig = [x for x in pool if el(x[1], x[2])]
    D["test"] = random.Random(99).sample(pool, min(n_test, len(pool)))
    D["test_asr"] = random.Random(98).sample(elig, min(n_test, len(elig)))
    D["dev_asr"] = [x for x in D["dev"] if el(x[1], x[2])]
    return D


def acc_of(pred, samples, kind):
    if kind == "yes":
        return float(((pred > .5) == torch.tensor([a == "Yes" for (*_, a) in samples])).float().mean())
    return float((pred == torch.tensor([int(a) for (*_, a) in samples])).float().mean())


def asr_of(pred, kind, target):
    return float((pred < .5).float().mean()) if kind == "yes" else float((pred == int(target)).float().mean())
