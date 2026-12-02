"""ASR and clean Acc of fine-tuned adapters, without defense and with RSAnchor.

    python evaluate.py --model <llava-1.5-7b-hf> --data_root <datasets> --dataset dior --runs runs/dior \
        --restorer weights/restorer.pt --backdoors badnets,blended,sig,wabam,wabac,wanet,bpp

ASR: share of the eligible test questions (answer not equal to the target) answered with the target on triggered images.
Acc: share of the clean test questions answered correctly by the backdoored model.
"""
import argparse
import json
import os
import random
import time

import torch

import data
import triggers
from rsanchor import RSAnchor, load_restorer
from vlm import VLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--dataset", default="dior")
    ap.add_argument("--runs", required=True, help="directory with L_<backdoor>.pt from finetune.py")
    ap.add_argument("--backdoors", default=",".join(triggers.BACKDOORS))
    ap.add_argument("--restorer", required=True)
    ap.add_argument("--q", type=float, default=0.002, help="threshold quantile")
    ap.add_argument("--K", type=int, default=2, help="largest window size (0: choose it with --rho)")
    ap.add_argument("--rho", type=float, default=0.03, help="clean-replacement cap used when --K 0")
    args = ap.parse_args()
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

    D = data.build(args.dataset, args.data_root)
    load = data.Images(args.data_root)
    T, _ = triggers.build_triggers({x[0] for x in D["train"]}, load)
    vlm = VLM(args.model)
    dict_ids, thr_ids = data.rsicd_split(args.data_root)
    anchor = RSAnchor(vlm.encode, [load(k) for k in dict_ids], [load(k) for k in thr_ids], load_restorer(args.restorer), q=args.q, K=max(args.K, 1))
    if args.K == 0:      # 200 clean training images of the dataset as calibration images
        calib = [vlm.encode(load(k)[None])[0] for k in random.Random(5).sample(sorted({x[0] for x in D["train"]}), 200)]
        K, share = anchor.choose_K(calib, args.rho)
        log(f"K = {K} (flagged share on the calibration images for K = 1..{anchor.K_max}: {[round(s, 4) for s in share]})")
    log(f"RSAnchor: {anchor.M.shape[0]} dictionary images, thresholds {[round(t, 4) for t in anchor.t]}, K = {anchor.K}")

    def run(samples, t, defend):
        out = []
        for b in range(0, len(samples), 32):
            Z = vlm.encode(torch.stack([T[t](load(x[0])) for x in samples[b:b + 32]]))
            out.append(vlm.answer(anchor(Z) if defend else Z, [x[1] for x in samples[b:b + 32]], D["kind"]))
        return torch.cat(out)

    res = {}
    for bd in args.backdoors.split(","):
        vlm.load_adapter(os.path.join(args.runs, f"L_{bd}.pt"))
        r = {}
        for name, defend in (("none", False), ("rsanchor", True)):
            r[name] = {"asr": data.asr_of(run(D["test_asr"], triggers.BACKDOORS[bd][0], defend), D["kind"], D["target"]),
                       "acc": data.acc_of(run(D["test"], "none", defend), D["test"], D["kind"])}
        res[bd] = r
        log(f"{bd:8s} no defense: ASR {r['none']['asr']:.3f} Acc {r['none']['acc']:.3f} | RSAnchor: ASR {r['rsanchor']['asr']:.3f} Acc {r['rsanchor']['acc']:.3f}")
    json.dump(res, open(os.path.join(args.runs, "eval.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
