"""
Bitki yaprağı hastalığı tespiti – canlı demo (Gradio)
Çalıştırma:   python app.py                      (checkpoints/ klasöründeki tüm .pt dosyalarını yükler)
              python app.py --ckpt-dir yol/klasor --port 7860
Gerekli klasör düzeni:
    app.py
    checkpoints/ResNet50_best.pt, MobileNetV2_best.pt, CustomCNN_best.pt   (Kaggle çıktısındaki checkpoints/)
    examples/*.jpg                                                         (isteğe bağlı: hazır örnek yapraklar)
"""
import argparse, re, time
from pathlib import Path

import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import gradio as gr

HERE = Path(__file__).resolve().parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LOW_CONF = 60.0   # % altında uyarı göster


# ---------------- Eğitim notebook'undaki mimariler (birebir aynı olmalı) ----------------
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2))
    def forward(self, x):
        return self.net(x)

class CustomCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(ConvBlock(3, 32), ConvBlock(32, 64), ConvBlock(64, 128), ConvBlock(128, 256))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, 128), nn.ReLU(inplace=True),
                                        nn.Dropout(0.2), nn.Linear(128, num_classes))
    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))

def build_from_name(name, num_classes):
    if name == "CustomCNN":
        return CustomCNN(num_classes)
    if name == "MobileNetV2":
        m = models.mobilenet_v2(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.classifier[1].in_features, num_classes)); return m
    if name == "ResNet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes)); return m
    raise ValueError(f"Desteklenmeyen model: {name}")

def target_layer(model, name):
    return {"CustomCNN": lambda: model.features[-1].net[3],
            "MobileNetV2": lambda: model.features[-1][0],
            "ResNet50": lambda: model.layer4[-1].conv3}[name]()


# ---------------- Sınıf adları (EN + TR) ----------------
def pretty(n):
    return re.sub(r"\s+", " ", n.replace("___", " - ").replace("__", " ").replace("_", " ")).strip()

CROP_TR = {"pepper": "Biber", "potato": "Patates", "tomato": "Domates"}
COND_TR = [("healthy", "Sağlıklı"), ("bacterial", "Bakteriyel leke"), ("early", "Erken yanıklık"),
           ("late", "Geç yanıklık"), ("leaf mold", "Yaprak küfü"), ("septoria", "Septoria yaprak lekesi"),
           ("spider", "Kırmızıörümcek zararı"), ("target", "Hedef leke"), ("yellowleaf", "Sarı yaprak kıvırcıklığı virüsü"),
           ("curl", "Sarı yaprak kıvırcıklığı virüsü"), ("mosaic", "Mozaik virüsü")]

def display_name(raw):
    p = re.sub(r"\b(\w+) \1\b", r"\1", pretty(raw)); low = raw.lower().replace("_", " ")
    crop = next((v for k, v in CROP_TR.items() if low.startswith(k)), None)
    cond = next((v for k, v in COND_TR if k in low), None)
    return f"{p}  ({crop} – {cond})" if crop and cond else p


# ---------------- Model yükleme (önbellekli) ----------------
_CACHE = {}

def load_model(path):
    path = str(path)
    if path in _CACHE:
        return _CACHE[path]
    ck = torch.load(path, map_location=DEVICE)
    names = ck["class_names"]
    model = build_from_name(ck["model_name"], len(names))
    model.load_state_dict(ck["state_dict"]); model.to(DEVICE).eval()
    tf = transforms.Compose([transforms.Resize((ck["img_size"], ck["img_size"])), transforms.ToTensor(),
                             transforms.Normalize(ck["mean"], ck["std"])])
    _CACHE[path] = (model, ck["model_name"], names, tf, ck["img_size"])
    return _CACHE[path]


# ---------------- Grad-CAM ----------------
def jet(x):
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1); g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1); b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], -1)

def gradcam_overlay(model, name, x, class_idx, pil_img, size):
    acts, grads = [], []
    layer = target_layer(model, name)
    def fwd(_m, _i, out):
        acts.append(out.detach()); out.register_hook(lambda g: grads.append(g.detach()))
    h = layer.register_forward_hook(fwd)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            out = model(x); out[0, class_idx].backward()
    finally:
        h.remove()
    w = grads[0][0].mean(dim=(1, 2), keepdim=True)
    cam = F.relu((w * acts[0][0]).sum(0))
    cam = cam - cam.min(); cam = cam / cam.max() if cam.max() > 0 else cam
    cam = F.interpolate(cam[None, None], size=(size, size), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    base = np.asarray(pil_img.convert("RGB").resize((size, size))) / 255.0
    return (np.clip(0.55 * base + 0.45 * jet(cam), 0, 1) * 255).astype(np.uint8)


# ---------------- Tahmin ----------------
def make_predict(ckpts):
    def predict(pil_img, model_choice):
        if pil_img is None:
            return None, None, "Önce bir yaprak fotoğrafı yükleyin."
        model, name, names, tf, size = load_model(ckpts[model_choice])
        x = tf(pil_img.convert("RGB")).unsqueeze(0).to(DEVICE)
        t0 = time.time()
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        ms = (time.time() - t0) * 1000
        top = int(probs.argmax()); conf = float(probs[top]) * 100
        scores = {display_name(n): float(p) for n, p in zip(names, probs)}
        cam = gradcam_overlay(model, name, x, top, pil_img, size)
        msg = f"**Tahmin:** {display_name(names[top])}  \n**Güven:** %{conf:.1f}  |  **Model:** {name}  |  **Çıkarım:** {ms:.0f} ms ({DEVICE.type.upper()})"
        if conf < LOW_CONF:
            msg += "\n\n⚠️ **Düşük güven.** Görsel eğitim verisinden (laboratuvar arka planlı yaprak) farklı olabilir; sonuca güvenmeyin."
        return scores, cam, msg
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=str(HERE / "checkpoints"))
    ap.add_argument("--examples-dir", default=str(HERE / "examples"))
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="Herkese açık geçici link üretir")
    a = ap.parse_args()

    files = sorted(Path(a.ckpt_dir).glob("*.pt"))
    if not files:
        raise SystemExit(f"'{a.ckpt_dir}' içinde .pt bulunamadı. Kaggle çıktısındaki checkpoints/ klasörünü buraya koyun.")
    ckpts = {}
    for f in files:
        name = torch.load(f, map_location="cpu")["model_name"]; ckpts[name] = f
    order = [n for n in ["ResNet50", "MobileNetV2", "CustomCNN"] if n in ckpts] + [n for n in ckpts if n not in ("ResNet50", "MobileNetV2", "CustomCNN")]
    print("Bulunan modeller:", order, "| cihaz:", DEVICE)
    for n in order[:1]:
        load_model(ckpts[n])    # ilk modeli önceden ısıt

    ex_dir = Path(a.examples_dir)
    examples = sorted(p for p in ex_dir.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if ex_dir.exists() else []
    predict = make_predict(ckpts)

    with gr.Blocks(title="Bitki Hastalığı Tespiti") as demo:
        gr.Markdown("# 🌿 Bitki Yaprağı Hastalığı Tespiti\nPlantVillage ile eğitilmiş CNN modelleri · Biber, Patates, Domates · 15 sınıf  \n"
                    "_Model laboratuvar arka planlı yaprak fotoğraflarıyla eğitildi; tarla fotoğraflarında performans düşebilir._")
        with gr.Row():
            with gr.Column():
                img = gr.Image(type="pil", label="Yaprak fotoğrafı")
                dd = gr.Dropdown(choices=order, value=order[0], label="Model")
                btn = gr.Button("Tahmin et", variant="primary")
                if examples:
                    gr.Examples(examples=[[str(p)] for p in examples[:12]], inputs=[img], label="Hazır örnekler")
            with gr.Column():
                lab = gr.Label(num_top_classes=3, label="Top-3 tahmin")
                cam = gr.Image(label="Grad-CAM: modelin odaklandığı bölge")
                info = gr.Markdown()
        btn.click(predict, [img, dd], [lab, cam, info])
        img.upload(predict, [img, dd], [lab, cam, info])
        dd.change(predict, [img, dd], [lab, cam, info])
    demo.launch(server_name="127.0.0.1", server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()