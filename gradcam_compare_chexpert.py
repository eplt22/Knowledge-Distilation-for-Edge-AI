"""
gradcam_compare_chexpert.py
---------------------------------------------------------------
Grad-CAM ΣΥΓΚΡΙΣΗ δύο student checkpoints (baseline vs logitKD) στην ΙΔΙΑ
εικόνα και στις ΙΔΙΕΣ παθολογίες, σε ΕΝΑ ενιαίο figure:

    στήλες  = παθολογίες   (+ πρώτη στήλη: original X-ray)
    σειρά 0 = model A  (default label: baseline)
    σειρά 1 = model B  (default label: logitKD)

Έτσι το figure βγαίνει «έτοιμο για paper» — δεν χρειάζεται χειροκίνητο κόλλημα.
Τρέχει ΜΟΝΟ στο laptop (δεν αγγίζει το Jetson).

ΣΗΜΕΙΩΣΗ: για δίκαιη σύγκριση, ΚΑΙ τα δύο μοντέλα οπτικοποιούνται στις ΙΔΙΕΣ
κλάσεις. Αν δεν δώσεις --classes/--competition, επιλέγονται οι top-k πιο
ενεργοποιημένες κλάσεις ΤΟΥ ΜΟΝΤΕΛΟΥ A (και εφαρμόζονται και στα δύο).

Απαιτήσεις (ήδη στο chexpert env, εκτός ίσως matplotlib):
    pip install matplotlib

Χρήση:
    # top-3 (του baseline), σε μία εικόνα
    python gradcam_compare_chexpert.py \
        --ckpt-a checkpoints/efficientnet-b0-epoch-5.pth \
        --ckpt-b checkpoints/logitKD_efficientnet_b0.pth \
        --image ~/chexpert-project/data/CheXpert-v1.0-small/valid/patient64541/study1/view1_frontal.jpg

    # ρητές κλάσεις + custom labels
    python gradcam_compare_chexpert.py \
        --ckpt-a checkpoints/efficientnet-b0-epoch-5.pth --label-a baseline \
        --ckpt-b checkpoints/logitKD_efficientnet_b0.pth --label-b logitKD \
        --image path/to/xray.jpg \
        --classes "Cardiomegaly,Pleural Effusion"

    # ολόκληρος φάκελος, οι 5 competition κλάσεις
    python gradcam_compare_chexpert.py \
        --ckpt-a checkpoints/efficientnet-b0-epoch-5.pth \
        --ckpt-b checkpoints/logitKD_efficientnet_b0.pth \
        --image ~/chexpert-project/data/CheXpert-v1.0-small/valid/patient64541/study1/ \
        --competition
"""

import argparse
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
import timm
from PIL import Image
from torchvision import transforms

import matplotlib
matplotlib.use("Agg")  # headless save
import matplotlib.pyplot as plt


# ----- Οι 14 παθολογίες (ΙΔΙΑ σειρά με training/export/eval) -----
PATHOLOGIES = [
    "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity",
    "Lung Lesion", "Edema", "Consolidation", "Pneumonia", "Atelectasis",
    "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices",
]
COMPETITION = ["Cardiomegaly", "Edema", "Consolidation", "Atelectasis", "Pleural Effusion"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================ CHECKPOINT ============================
def load_state_dict(ckpt_path, device="cpu"):
    """Ξεδιπλώνει 'state_dict'/'model'/'module.' (ίδια λογική με τα άλλα scripts)."""
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        sd = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
        sd = ckpt["model"]
    else:
        sd = ckpt
    return {k.replace("module.", "", 1) if k.startswith("module.") else k: v
            for k, v in sd.items()}


def build_model(ckpt_path, device, label=""):
    model = timm.create_model("efficientnet_b0", pretrained=False,
                              num_classes=len(PATHOLOGIES))
    sd = load_state_dict(ckpt_path, device)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    tag = f"[{label}] " if label else ""
    if missing:
        print(f"{tag}[!] MISSING keys:", missing)
    if unexpected:
        print(f"{tag}[!] UNEXPECTED keys:", unexpected)
    if not missing and not unexpected:
        print(f"{tag}[OK] Το state_dict ταιριάζει τέλεια με την αρχιτεκτονική.")
    return model.eval().to(device)


def resolve_target_layer(model, name=None):
    """Default: conv_head (7x7x1280). Εναλλακτικά --target-layer blocks κ.λπ."""
    if name:
        mod = model
        for part in name.split("."):
            mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
        return mod
    if hasattr(model, "conv_head"):
        return model.conv_head
    return model.blocks[-1]


# ============================ GRAD-CAM ============================
class GradCAM:
    """Κλασικό Grad-CAM (Selvaraju et al. 2017) με forward+backward hooks."""
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x, class_idx):
        """x: [1,3,224,224] normalized. Επιστρέφει (cam_2d[np], prob[float])."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)                 # [1, 14] raw logits
        score = logits[0, class_idx]           # logit ΤΗΣ κλάσης (multi-label -> όχι softmax)
        score.backward()

        grads = self.gradients                 # [1, C, h, w]
        acts = self.activations                # [1, C, h, w]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        prob = float(torch.sigmoid(logits)[0, class_idx])
        return cam.cpu().numpy(), prob


# ============================ IMAGE I/O ============================
def make_transforms(img_size=224):
    norm_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    disp_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])
    return norm_tf, disp_tf


def gather_images(path):
    path = os.path.expanduser(path)
    if os.path.isfile(path):
        return [path]
    exts = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(path, "**", e), recursive=True))
    return sorted(files)


@torch.no_grad()
def predict_probs(model, x):
    return torch.sigmoid(model(x))[0].cpu().numpy()


# ============================ ΟΝΟΜΑΤΑ ΑΡΧΕΙΩΝ (χωρίς overwrite) ============================
def _slug(s, sep=""):
    """Κράτα μόνο αλφαριθμητικά· τα υπόλοιπα -> sep (default: τίποτα)."""
    return "".join(ch if ch.isalnum() else sep for ch in s)


def path_signature(img_path, n=3):
    """Μοναδικό, αναγνώσιμο signature από τα τελευταία n path components
    (π.χ. patient64541-study1-view1-frontal). Έτσι ΔΕΝ γίνεται overwrite μεταξύ
    διαφορετικών ασθενών/studies που τυχαίνει να έχουν ίδιο όνομα εικόνας."""
    parts = [p for p in os.path.normpath(os.path.expanduser(img_path)).split(os.sep) if p]
    tail = parts[-n:] if len(parts) >= n else parts
    sig = os.path.splitext("_".join(tail))[0]  # πέτα την κατάληξη (.jpg) από το τελευταίο κομμάτι
    return _slug(sig, sep="-")


def classes_signature(chosen):
    """Signature από τις επιλεγμένες κλάσεις -> διαφορετικές κλάσεις = διαφορετικό αρχείο."""
    return "-".join(_slug(c) for c in chosen)


# ============================ PLOT (2 σειρές) ============================
def save_compare_figure(disp_img, chosen, cams_a, probs_a, cams_b, probs_b,
                        label_a, label_b, out_path):
    """
    2 σειρές × (1 + N) στήλες:
        στήλη 0 : original X-ray (και στις δύο σειρές, με row-label το όνομα μοντέλου)
        στήλες 1..N : Grad-CAM overlays ανά κλάση (σειρά0=A, σειρά1=B)
    """
    n = len(chosen)
    fig, axes = plt.subplots(2, n + 1, figsize=(4 * (n + 1), 8.6))
    # εξασφάλισε 2D indexing ακόμα κι αν n+1 == 1 (σπάνιο)
    if n + 1 == 1:
        axes = axes.reshape(2, 1)

    for row, (label, cams, probs) in enumerate(
            [(label_a, cams_a, probs_a), (label_b, cams_b, probs_b)]):
        # στήλη 0: original + row label στο πλάι
        ax0 = axes[row, 0]
        ax0.imshow(disp_img)
        ax0.set_ylabel(label, fontsize=13, fontweight="bold")
        ax0.set_xticks([]); ax0.set_yticks([])
        if row == 0:
            ax0.set_title("Original X-ray", fontsize=11)

        # στήλες 1..N: overlays
        for j, cname in enumerate(chosen):
            ax = axes[row, j + 1]
            ax.imshow(disp_img)
            ax.imshow(cams[j], cmap="jet", alpha=0.45)
            if row == 0:
                ax.set_title(cname, fontsize=11)          # όνομα κλάσης μόνο πάνω
            ax.set_xlabel(f"p={probs[j]:.2f}", fontsize=10)  # η prob κάθε μοντέλου
            ax.set_xticks([]); ax.set_yticks([])

    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================ MAIN ============================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-a", required=True, help="π.χ. efficientnet-b0-epoch-5.pth")
    ap.add_argument("--ckpt-b", required=True, help="π.χ. logitKD_efficientnet_b0.pth")
    ap.add_argument("--label-a", default="baseline", help="custom ετικέτα σειράς A")
    ap.add_argument("--label-b", default="logitKD", help="custom ετικέτα σειράς B")
    ap.add_argument("--variant-a", default=None,
                    choices=["baseline", "logitKD", "featureKD"],
                    help="γνωστή παραλλαγή για A· υπερισχύει του --label-a "
                         "(featureKD = feature-level distillation).")
    ap.add_argument("--variant-b", default=None,
                    choices=["baseline", "logitKD", "featureKD"],
                    help="γνωστή παραλλαγή για B· υπερισχύει του --label-b.")
    ap.add_argument("--image", required=True, help="αρχείο εικόνας Ή φάκελος")
    ap.add_argument("--classes", default=None,
                    help="ρητή λίστα παθολογιών (π.χ. \"Cardiomegaly,Edema\")")
    ap.add_argument("--competition", action="store_true",
                    help="χρησιμοποίησε τις 5 competition παθολογίες")
    ap.add_argument("--topk", type=int, default=3,
                    help="κλάσεις όταν δεν δίνεις --classes (top-k του μοντέλου A)")
    ap.add_argument("--target-layer", default=None,
                    help="όνομα layer για τα hooks (default: conv_head)")
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--outdir", default="gradcam_compare_out")
    ap.add_argument("--cpu", action="store_true", help="ανάγκασε CPU")
    args = ap.parse_args()

    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    print(f"Device: {device}")
    os.makedirs(args.outdir, exist_ok=True)

    # --variant-a/-b υπερισχύουν των custom labels (baseline/logitKD/featureKD)
    label_a = args.variant_a or args.label_a
    label_b = args.variant_b or args.label_b
    print(f"A = {label_a}   B = {label_b}")

    # ---- δύο μοντέλα, δύο cam engines ----
    model_a = build_model(args.ckpt_a, device, label=label_a)
    model_b = build_model(args.ckpt_b, device, label=label_b)
    cam_a = GradCAM(model_a, resolve_target_layer(model_a, args.target_layer))
    cam_b = GradCAM(model_b, resolve_target_layer(model_b, args.target_layer))

    norm_tf, disp_tf = make_transforms(args.img_size)
    name2idx = {n: i for i, n in enumerate(PATHOLOGIES)}

    fixed_classes = None
    if args.competition:
        fixed_classes = COMPETITION
    elif args.classes:
        fixed_classes = [c.strip() for c in args.classes.split(",")]
        for c in fixed_classes:
            if c not in name2idx:
                raise ValueError(f"Άγνωστη παθολογία: '{c}'.\nΕπιτρεπτές: {PATHOLOGIES}")

    images = gather_images(args.image)
    if not images:
        raise FileNotFoundError(f"Δεν βρέθηκαν εικόνες στο: {args.image}")
    print(f"Βρέθηκαν {len(images)} εικόνα(ες).\n")

    for img_path in images:
        pil = Image.open(img_path).convert("RGB")
        x = norm_tf(pil).unsqueeze(0).to(device)
        disp = disp_tf(pil).permute(1, 2, 0).numpy()

        # top-k επιλογή -> βασίζεται ΣΤΟ ΜΟΝΤΕΛΟ A, ίδιες κλάσεις και για τα δύο
        probs_a_all = predict_probs(model_a, x)
        if fixed_classes is not None:
            chosen = fixed_classes
        else:
            top = np.argsort(-probs_a_all)[:args.topk]
            chosen = [PATHOLOGIES[i] for i in top]

        cams_a, pa, cams_b, pb = [], [], [], []
        for cname in chosen:
            idx = name2idx[cname]
            ca, proba = cam_a(x, idx)
            cb, probb = cam_b(x, idx)
            cams_a.append(ca); pa.append(proba)
            cams_b.append(cb); pb.append(probb)

        # ΜΟΝΑΔΙΚΟ όνομα: labels + (patient/study/view) + επιλεγμένες κλάσεις
        # -> διαφορετικός ασθενής Ή διαφορετικές κλάσεις = διαφορετικό αρχείο (όχι overwrite)
        out_name = (f"compare_{label_a}_vs_{label_b}_"
                    f"{path_signature(img_path)}_{classes_signature(chosen)}.png")
        out_path = os.path.join(args.outdir, out_name)
        save_compare_figure(disp, chosen, cams_a, pa, cams_b, pb,
                            label_a, label_b, out_path)

        print(f"[OK] {os.path.basename(img_path):40s} -> {out_name}")
        for c, va, vb in zip(chosen, pa, pb):
            print(f"      {c:20s}  {label_a}={va:.2f}   {label_b}={vb:.2f}")

    print(f"\nΈτοιμα. Αποθηκεύτηκαν στο: {os.path.abspath(args.outdir)}/")


if __name__ == "__main__":
    main()
