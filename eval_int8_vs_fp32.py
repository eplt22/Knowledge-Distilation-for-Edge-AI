"""
eval_int8_vs_fp32.py — PyTorch FP32 vs TensorRT INT8 στο official CheXpert valid.
Απαντάει στο: "μένει clinically acceptable το INT8;"
"""
import os
import numpy as np
import pandas as pd
import torch, timm
from PIL import Image
from torchvision import transforms
from sklearn.metrics import roc_auc_score
from polygraphy.backend.common import BytesFromPath
from polygraphy.backend.trt import EngineFromBytes, TrtRunner

# ---- Paths (ΑΛΛΑΞΕ αν χρειάζεται) ----
DATA_ROOT = "/home/user/archive"                 # φάκελος με valid.csv + valid/
VALID_CSV = os.path.join(DATA_ROOT, "valid.csv")
CKPT      = "efficientnet-b0-epoch-5.pth"
ENGINE    = "efficientnet_b0_int8.engine"
BATCH     = 8

PATHOLOGIES = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
]
_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

def resolve(p):
    return os.path.join(DATA_ROOT, p.replace("CheXpert-v1.0-small/", ""))

def load_sd(path):
    ck = torch.load(path, map_location="cpu")
    sd = ck.get("state_dict", ck.get("model", ck)) if isinstance(ck, dict) else ck
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}

# ---- Δεδομένα ----
df = pd.read_csv(VALID_CSV)
labels = df[PATHOLOGIES].replace(-1.0, 0.0).fillna(0.0).values.astype(np.float32)
imgs = np.stack([_tf(Image.open(resolve(p)).convert("RGB")).numpy()
                 for p in df["Path"].values])
print(f"Φορτώθηκαν {len(imgs)} εικόνες.")

# ---- PyTorch FP32 (baseline) ----
device = "cuda" if torch.cuda.is_available() else "cpu"
model = timm.create_model("efficientnet_b0", pretrained=False,
                          num_classes=14, exportable=True).to(device).eval()
model.load_state_dict(load_sd(CKPT), strict=False)
with torch.no_grad():
    fp32_logits = np.concatenate([
        model(torch.from_numpy(imgs[i:i+64]).to(device)).cpu().numpy()
        for i in range(0, len(imgs), 64)])

# ---- TensorRT INT8 ----
int8_logits = np.zeros_like(fp32_logits)
with TrtRunner(EngineFromBytes(BytesFromPath(ENGINE))) as runner:
    for i in range(0, len(imgs), BATCH):
        b = imgs[i:i+BATCH]
        int8_logits[i:i+len(b)] = runner.infer({"input": b})["logits"]

# ---- Macro + per-class ROC-AUC ----
def aucs_of(logits):
    probs = 1/(1+np.exp(-logits)); out = {}
    for j, name in enumerate(PATHOLOGIES):
        y = labels[:, j]
        if len(np.unique(y)) >= 2:
            out[name] = roc_auc_score(y, probs[:, j])
    return out

a32, a8 = aucs_of(fp32_logits), aucs_of(int8_logits)
m32, m8 = np.mean(list(a32.values())), np.mean(list(a8.values()))

print(f"\n{'Class':28s} {'FP32':>8s} {'INT8':>8s} {'Δ':>8s}")
print("-"*56)
for name in PATHOLOGIES:
    if name in a32 and name in a8:
        print(f"{name:28s} {a32[name]:8.4f} {a8[name]:8.4f} {a8[name]-a32[name]:+8.4f}")
print("-"*56)
print(f"{'MACRO':28s} {m32:8.4f} {m8:8.4f} {m8-m32:+8.4f}")