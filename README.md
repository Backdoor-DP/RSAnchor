<div align="center">
  <h2 align="center">RSAnchor: Backdoor Purification for Remote Sensing Vision–Language Models via Real Appearance Anchoring</h2>
</div>

<div align="center">
  <img src="./workflow.png" width="95%">
</div>

RSAnchor is an inference-time backdoor defense for remote sensing (RS) VLMs. RS imagery has a limited range of
appearance and is highly self-similar in the token space of the vision encoder. RSAnchor therefore builds a dictionary
of real appearance from unlabeled RS images. It flags the visual tokens that have no genuine counterpart by comparing
token windows of increasing size with the dictionary. A token restoration network, trained only on unlabeled images,
then fills the flagged positions and restores the remaining tokens. RSAnchor works between the frozen vision encoder
and the connector. It needs no training data, no knowledge of the trigger, and no change to the model weights.

# Setup

```bash
conda create -n rsanchor python=3.10 && conda activate rsanchor
pip install -r requirements.txt
```

Model: [llava-1.5-7b-hf](https://huggingface.co/llava-hf/llava-1.5-7b-hf).
Datasets: put [VRSBench](https://github.com/lx709/VRSBench) (with its DIOR image patches),
[RSVQA-LR](https://rsvqa.sylvainlobry.com/), [EarthVQA](https://github.com/Junjue-Wang/EarthVQA),
[RSICD](https://github.com/201528014227051/RSICD_optimal) and [DIOR-RSVG](https://github.com/ZhanYang-nwpu/RSVG-pytorch)
under one `<data_root>`, with the layout given at the top of `data.py`.

# Usage

```bash
# 1. restoration network (self-supervised on unlabeled RS images)
python train_restorer.py --model <llava_dir> --image_dir <unlabeled_rs_images> --data_root <data_root> --out weights/restorer.pt
# 2. attack-free model, then the backdoored models (BadNets, Blended, SIG, WABA-Mixup, WABA-Mixcut, WaNet, BPP)
python finetune.py --model <llava_dir> --data_root <data_root> --dataset dior --backdoor clean --out runs/dior
python finetune.py --model <llava_dir> --data_root <data_root> --dataset dior --backdoor badnets --out runs/dior
# 3. ASR and clean Acc without defense and with RSAnchor
python evaluate.py --model <llava_dir> --data_root <data_root> --dataset dior --runs runs/dior --restorer weights/restorer.pt
```

Datasets: `dior` (VRSBench counting questions on DIOR, target answer "0"), `rsvqa` and `earthvqa` (yes/no
questions, target "No" on presence questions). Defaults: a dictionary of 2,000 RSICD images and 50 other RSICD
threshold images, threshold quantile q = 0.2%, and largest window size K = 2. `--K 0` chooses K from the
clean-replacement cap `--rho` (3%) on 200 clean training images. One restoration network serves all three datasets.
Backdoors are implanted with LoRA (r 16) at a poisoning rate of 10% plus 2x cover samples. Training runs 4 epochs with
the learning rate decaying from 1.5e-4 and keeps the first epoch with dev ASR >= 0.80. Each test set has 2,000 questions
for Acc and 2,000 for ASR.

# Files

| File | Content |
|---|---|
| `rsanchor.py` | dictionary, window screening, thresholds and choice of K, neutral token, restoration network, purification |
| `train_restorer.py` | geometric, additive and local corruption families; self-supervised training of the restoration network |
| `vlm.py` | LLaVA-1.5 with LoRA on the language model: encoding, training loss, answers |
| `triggers.py` | the seven triggers and the cover transformations |
| `data.py` | question sets of DIOR (VRSBench), RSVQA-LR and EarthVQA; Acc and ASR |
| `finetune.py` | fine-tuning of the attack-free and backdoored models |
| `evaluate.py` | ASR and clean Acc without defense and with RSAnchor |

# Acknowledgement

Built on [LLaVA](https://github.com/haotian-liu/LLaVA) and [Transformers](https://github.com/huggingface/transformers).
The WABA, WaNet and BPP triggers follow [WABA](https://doi.org/10.1109/TGRS.2023.3289307),
[WaNet](https://github.com/VinAIResearch/Warping-based_Backdoor_Attack-release) and
[BPP](https://github.com/RU-System-Software-and-Security/BppAttack).
