"""
eval_three_precisions.py
FP32 (PyTorch, το αρχικό CNN) vs FP16 vs INT8 (TensorRT) στο official CheXpert valid.
Accuracy (ROC-AUC, ανά κλάση + macro + 5 competition) και latency.
"""
import os, time
import numpy as np
import pandas as pd
import torch, timm
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score
from polygraphy.backend.common import BytesFromPath
from polygraphy.backend.trt import EngineFromBytes, TrtRunner

DATA_ROOT   = "/home/user/archive"
VALID_CSV   = os.path.join(DATA_ROOT, "valid.csv")
CKPT        = "efficientnet-b0-epoch-5.pth"
FP16_ENGINE = "efficientnet_b0_fp16.engine"
INT8_ENGINE = "efficientnet_b0_int8.engine"
BATCH       = 8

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
resolve = lambda p: os.path.join(DATA_ROOT, p.replace("CheXpert-v1.0-small/", ""))

def load_sd(path):
    ck = torch.load(path, map_location="cpu")
    sd = ck.get("state_dict", ck.get("model", ck)) if isinstance(ck, dict) else ck
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

# ---- Δεδομένα ----
df = pd.read_csv(VALID_CSV)
labels = df[PATHOLOGIES].replace(-1.0, 0.0).fillna(0.0).values.astype(np.float32)
imgs = np.stack([_tf(Image.open(resolve(p)).convert("RGB")).numpy()
                 for p in df["Path"].values]).astype(np.float32)
print(f"Φορτώθηκαν {len(imgs)} εικόνες.\n")

# ---- Runners ----
def run_torch(imgs):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = timm.create_model("efficientnet_b0", pretrained=False,
                          num_classes=14, exportable=True).to(dev).eval()
    m.load_state_dict(load_sd(CKPT), strict=False)
    outs = []
    with torch.no_grad():
        for i in range(0, len(imgs), 64):
            outs.append(m(torch.from_numpy(imgs[i:i+64]).to(dev)).cpu().numpy())
    return np.concatenate(outs)

def run_trt(engine_path, imgs):
    out = np.zeros((len(imgs), 14), dtype=np.float32)
    with TrtRunner(EngineFromBytes(BytesFromPath(engine_path))) as r:
        for i in range(0, len(imgs), BATCH):
            b = imgs[i:i+BATCH]
            out[i:i+len(b)] = r.infer({"input": b})["logits"]
    return out

def latency_trt(engine_path, n=200):
    x = imgs[:1]  # batch=1 = ρεαλιστικό edge inference
    with TrtRunner(EngineFromBytes(BytesFromPath(engine_path))) as r:
        for _ in range(20): r.infer({"input": x})           # warmup
        t0 = time.perf_counter()
        for _ in range(n): r.infer({"input": x})
        return (time.perf_counter() - t0) / n * 1000        # ms/image

# ---- Τρέξε και τα 3 ----
logits = {"FP32": run_torch(imgs),
          "FP16": run_trt(FP16_ENGINE, imgs),
          "INT8": run_trt(INT8_ENGINE, imgs)}

def aucs(l):
    p = 1/(1+np.exp(-l)); d={}
    for j,name in enumerate(PATHOLOGIES):
        y=labels[:,j]
        if len(np.unique(y))>=2: d[name]=roc_auc_score(y,p[:,j])
    return d
A = {k: aucs(v) for k,v in logits.items()}

# ---- Πίνακας accuracy ----
cols = ["FP32","FP16","INT8"]
print(f"{'Class':28s}" + "".join(f"{c:>9s}" for c in cols))
print("-"*(28+9*3))
for name in PATHOLOGIES:
    if all(name in A[c] for c in cols):
        print(f"{name:28s}" + "".join(f"{A[c][name]:9.4f}" for c in cols))
print("-"*(28+9*3))
mac = lambda c: np.mean(list(A[c].values()))
mac5 = lambda c: np.mean([A[c][k] for k in COMPETITION if k in A[c]])
print(f"{'MACRO (14)':28s}" + "".join(f"{mac(c):9.4f}" for c in cols))
print(f"{'MACRO (5 competition)':28s}" + "".join(f"{mac5(c):9.4f}" for c in cols))

# ---- Latency (desktop GPU — ενδεικτικό· τα τελικά νούμερα βγαίνουν στο Jetson) ----
print(f"\n{'Latency (ms/img, batch=1)':28s}"
      f"{'—':>9s}{latency_trt(FP16_ENGINE):9.3f}{latency_trt(INT8_ENGINE):9.3f}")