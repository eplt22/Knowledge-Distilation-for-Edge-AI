"""
eval_precisions.py — Παραμετρικό evaluation ενός μοντέλου σε FP32/FP16/INT8.
Ένα "μοντέλο" = ένα checkpoint (baseline ή distilled) + τα engines που φτιάχτηκαν ΑΠΟ ΑΥΤΟ.

Παραδείγματα:
  # baseline
  python eval_precisions.py --tag baseline \
      --ckpt efficientnet-b0-epoch-5.pth \
      --fp16-engine efficientnet_b0_fp16.engine \
      --int8-engine efficientnet_b0_int8.engine

  # logit-KD (μόνο FP32 προς το παρόν — engines δεν τα έχεις φτιάξει ακόμα)
  python eval_precisions.py --tag logitKD \
      --ckpt student-efficientnet-b0-epoch-5_lg.pth
"""
import os, time, argparse
import numpy as np
import pandas as pd
import torch, timm
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score
from polygraphy.backend.common import BytesFromPath
from polygraphy.backend.trt import EngineFromBytes, TrtRunner

PATHOLOGIES = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
]
COMPETITION = ["Cardiomegaly", "Edema", "Consolidation", "Atelectasis", "Pleural Effusion"]

_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def load_sd(path):
    ck = torch.load(path, map_location="cpu")
    sd = ck.get("state_dict", ck.get("model", ck)) if isinstance(ck, dict) else ck
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

def run_torch(ckpt, imgs):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = timm.create_model("efficientnet_b0", pretrained=False,
                          num_classes=14, exportable=True).to(dev).eval()
    miss, unexp = m.load_state_dict(load_sd(ckpt), strict=False)
    if miss or unexp:
        print(f"[!] load: missing={len(miss)} unexpected={len(unexp)}")
    outs = []
    with torch.no_grad():
        for i in range(0, len(imgs), 64):
            outs.append(m(torch.from_numpy(imgs[i:i+64]).to(dev)).cpu().numpy())
    return np.concatenate(outs)

def run_trt(engine_path, imgs, batch=8):
    out = np.zeros((len(imgs), 14), dtype=np.float32)
    with TrtRunner(EngineFromBytes(BytesFromPath(engine_path))) as r:
        for i in range(0, len(imgs), batch):
            b = imgs[i:i+batch]
            out[i:i+len(b)] = r.infer({"input": b})["logits"]
    return out

def latency_trt(engine_path, imgs, n=200):
    x = imgs[:1]
    with TrtRunner(EngineFromBytes(BytesFromPath(engine_path))) as r:
        for _ in range(20): r.infer({"input": x})
        t0 = time.perf_counter()
        for _ in range(n): r.infer({"input": x})
        return (time.perf_counter() - t0) / n * 1000

def aucs(logits, labels):
    p = 1/(1+np.exp(-logits)); d = {}
    for j, name in enumerate(PATHOLOGIES):
        y = labels[:, j]
        if len(np.unique(y)) >= 2:
            d[name] = roc_auc_score(y, p[:, j])
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="όνομα μοντέλου, π.χ. baseline / logitKD")
    ap.add_argument("--ckpt", required=True, help="το .pth για το FP32 (PyTorch) baseline")
    ap.add_argument("--fp16-engine", default=None)
    ap.add_argument("--int8-engine", default=None)
    ap.add_argument("--data-root", default="/home/user/CXpertData")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    valid_csv = os.path.join(args.data_root, "valid.csv")
    resolve = lambda p: os.path.join(args.data_root, p.replace("CheXpert-v1.0-small/", ""))

    df = pd.read_csv(valid_csv)
    labels = df[PATHOLOGIES].replace(-1.0, 0.0).fillna(0.0).values.astype(np.float32)
    imgs = np.stack([_tf(Image.open(resolve(p)).convert("RGB")).numpy()
                     for p in df["Path"].values]).astype(np.float32)
    print(f"[{args.tag}] Φορτώθηκαν {len(imgs)} εικόνες.\n")

    # Τρέξε ό,τι υπάρχει: FP32 πάντα, FP16/INT8 μόνο αν δόθηκε engine
    results, lat = {}, {}
    results["FP32"] = aucs(run_torch(args.ckpt, imgs), labels)
    if args.fp16_engine:
        results["FP16"] = aucs(run_trt(args.fp16_engine, imgs, args.batch), labels)
        lat["FP16"] = latency_trt(args.fp16_engine, imgs)
    if args.int8_engine:
        results["INT8"] = aucs(run_trt(args.int8_engine, imgs, args.batch), labels)
        lat["INT8"] = latency_trt(args.int8_engine, imgs)

    cols = list(results.keys())
    print(f"{'Class':28s}" + "".join(f"{c:>9s}" for c in cols))
    print("-"*(28+9*len(cols)))
    for name in PATHOLOGIES:
        if all(name in results[c] for c in cols):
            print(f"{name:28s}" + "".join(f"{results[c][name]:9.4f}" for c in cols))
    print("-"*(28+9*len(cols)))
    mac  = lambda c: np.mean(list(results[c].values()))
    mac5 = lambda c: np.mean([results[c][k] for k in COMPETITION if k in results[c]])
    print(f"{'MACRO (14)':28s}" + "".join(f"{mac(c):9.4f}" for c in cols))
    print(f"{'MACRO (5 competition)':28s}" + "".join(f"{mac5(c):9.4f}" for c in cols))
    if lat:
        print(f"\n{'Latency (ms/img, b=1)':28s}"
              + "".join(f"{lat.get(c, float('nan')):9.3f}" if c != 'FP32' else f"{'—':>9s}"
                        for c in cols))

if __name__ == "__main__":
    main()