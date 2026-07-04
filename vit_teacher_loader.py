"""
vit_teacher_loader.py
---------------------------------------------------------------
Φορτώνει τον ViT teacher από φάκελο αποθηκευμένου μοντέλου
(config.json + model.safetensors + preprocessor_config.json) — ΟΧΙ .pth.

- Αυτοανιχνεύει HuggingFace-transformers vs timm (από το config.json).
- Διαβάζει το ΣΩΣΤΟ normalization από το preprocessor_config.json
  (ΠΡΟΣΟΧΗ: google ViT = 0.5/0.5/0.5, όχι ImageNet!).
- Επιστρέφει και το target layer για Grad-CAM (διαφέρει HF vs timm).
- Τσεκάρει ότι η σειρά των 14 κλάσεων ταιριάζει με το δικό μας PATHOLOGIES.

Απαιτήσεις (για HF format): pip install transformers safetensors

Sanity check (φόρτωση + top-5 predictions σε μία εικόνα):
    python vit_teacher_loader.py \
        --folder ~/chexpert-project/vit-chest-xray-full-labels-epoch-4 \
        --image ~/chexpert-project/data/CheXpert-v1.0-small/valid/patient64541/study1/view1_frontal.jpg
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

PATHOLOGIES = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
]


def _read_json(p):
    with open(p) as f:
        return json.load(f)


def _hf_target_layer(net):
    """Ανθεκτικός εντοπισμός target για ViT Grad-CAM (ανεξάρτητος από ονόματα attributes):
       1) βρες το ModuleList με τα transformer blocks (το μεγαλύτερο, τυπικά 12),
       2) πάρε το ΠΡΩΤΟ LayerNorm μέσα στο τελευταίο block (= pre-attention LN).
       Fallback: το τελευταίο LayerNorm ολόκληρου του μοντέλου."""
    block_lists = [(name, mod) for name, mod in net.named_modules()
                   if isinstance(mod, nn.ModuleList) and len(mod) >= 2]
    if block_lists:
        name, blocks = max(block_lists, key=lambda t: len(t[1]))
        last = blocks[-1]
        for sub_name, sub in last.named_modules():
            if isinstance(sub, nn.LayerNorm):
                print(f"[ViT] target = {name}[-1].{sub_name or '<self>'}  "
                      f"({len(blocks)} blocks)")
                return sub
    lns = [(n, m) for n, m in net.named_modules() if isinstance(m, nn.LayerNorm)]
    if lns:
        print(f"[ViT] fallback target = {lns[-1][0]}")
        return lns[-1][1]
    raise RuntimeError("Δεν βρέθηκε LayerNorm για Grad-CAM target· στείλε μου το config.json.")


def load_vit_teacher(folder, device="cpu"):
    folder = os.path.expanduser(folder)
    cfg = _read_json(os.path.join(folder, "config.json"))
    pre_path = os.path.join(folder, "preprocessor_config.json")
    pre = _read_json(pre_path) if os.path.exists(pre_path) else {}

    # ---- normalization + μέγεθος από τον preprocessor (fallback: ImageNet/224) ----
    mean = np.array(pre.get("image_mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.array(pre.get("image_std", [0.229, 0.224, 0.225]), dtype=np.float32)
    img_size = 224
    size = pre.get("size", {})
    if isinstance(size, dict):
        img_size = size.get("height") or size.get("shortest_edge") or img_size
    elif size:
        img_size = size
    crop = pre.get("crop_size")
    if isinstance(crop, dict):
        img_size = crop.get("height", img_size)
    elif crop:
        img_size = crop

    id2label = cfg.get("id2label")

    # ---- framework detection ----
    is_hf = ("model_type" in cfg) or ("architectures" in cfg)
    if is_hf:
        from transformers import AutoModelForImageClassification

        net = AutoModelForImageClassification.from_pretrained(folder)

        class HFViTWrapper(nn.Module):
            """Επιστρέφει σκέτα logits (όπως τα timm μοντέλα)."""
            def __init__(self, net):
                super().__init__()
                self.net = net

            def forward(self, x):
                return self.net(pixel_values=x).logits

        model = HFViTWrapper(net).eval().to(device)
        target = _hf_target_layer(model.net)
        num_prefix = 1
        framework = "huggingface-transformers"
    else:
        import timm
        from safetensors.torch import load_file

        arch = cfg.get("architecture") or cfg.get("pretrained_cfg", {}).get("architecture")
        if arch is None:
            raise RuntimeError("Δεν βρέθηκε 'architecture' στο config.json (timm).")
        model = timm.create_model(arch, pretrained=False,
                                  num_classes=cfg.get("num_classes", len(PATHOLOGIES)))
        sd = load_file(os.path.join(folder, "model.safetensors"))
        m, u = model.load_state_dict(sd, strict=False)
        if m:
            print("[!] MISSING keys:", m[:6], "...")
        if u:
            print("[!] UNEXPECTED keys:", u[:6], "...")
        model = model.eval().to(device)
        target = model.blocks[-1].norm1
        num_prefix = getattr(model, "num_prefix_tokens", 1)
        framework = "timm"

    return {"model": model, "target": target, "num_prefix": num_prefix,
            "mean": mean, "std": std, "img_size": int(img_size),
            "framework": framework, "id2label": id2label}


def check_label_order(id2label):
    """Επιστρέφει (ok, model_order). Κρίσιμο: αν διαφέρει, το class_idx στοχεύει λάθος κλάση."""
    if not id2label:
        return None, None
    order = []
    for i in range(len(PATHOLOGIES)):
        order.append(id2label.get(str(i), id2label.get(i)))
    return (order == PATHOLOGIES), order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    info = load_vit_teacher(args.folder, device)

    print(f"\nframework  = {info['framework']}")
    print(f"img_size   = {info['img_size']}")
    print(f"mean       = {info['mean'].tolist()}")
    print(f"std        = {info['std'].tolist()}")
    print(f"target     = {info['target'].__class__.__name__} (για Grad-CAM)")

    ok, order = check_label_order(info["id2label"])
    if ok is None:
        print("[i] Το config.json δεν έχει id2label — υπέθεσε τη σειρά PATHOLOGIES.")
    elif ok:
        print("[OK] Η σειρά των 14 κλάσεων ταιριάζει με PATHOLOGIES.")
    else:
        print("[!] ΠΡΟΣΟΧΗ: η σειρά κλάσεων ΔΙΑΦΕΡΕΙ από PATHOLOGIES!")
        print("    model order:", order)

    # ---- preprocess μία εικόνα με το ΣΩΣΤΟ norm ----
    pil = Image.open(os.path.expanduser(args.image)).convert("RGB")
    pil = pil.resize((info["img_size"], info["img_size"]), Image.BILINEAR)
    arr = (np.asarray(pil, dtype=np.float32) / 255.0 - info["mean"]) / info["std"]
    x = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).float().to(device)

    with torch.no_grad():
        probs = torch.sigmoid(info["model"](x))[0].cpu().numpy()

    print("\nTop-5 predictions:")
    for i in np.argsort(-probs)[:5]:
        print(f"  {PATHOLOGIES[i]:28s} {probs[i]:.3f}")
    print("\n[OK] Ο teacher φορτώθηκε και τρέχει.")


if __name__ == "__main__":
    main()
