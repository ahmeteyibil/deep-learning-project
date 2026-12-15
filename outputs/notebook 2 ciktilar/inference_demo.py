import sys, json, re
from pathlib import Path
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

def pretty(n: str) -> str:
    return re.sub(r"\s+", " ", n.replace("___", " - ").replace("__", " ").replace("_", " ")).strip()

class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
    def forward(self, x): return self.net(x)

class CustomCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(ConvBlock(3, 32), ConvBlock(32, 64), ConvBlock(64, 128), ConvBlock(128, 256))
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(128, num_classes)
        )
    def forward(self, x): return self.classifier(self.pool(self.features(x)))

def load_checkpoint(ckpt_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device)
    m_name = ckpt["model_name"]
    num_classes = len(ckpt["class_names"])

    if m_name == "CustomCNN":
        model = CustomCNN(num_classes)
    elif m_name == "MobileNetV2":
        model = models.mobilenet_v2(weights=None)
        model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.classifier[1].in_features, num_classes))
    elif m_name == "ResNet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(model.fc.in_features, num_classes))
    else:
        raise ValueError(f"Desteklenmeyen model: {m_name}")

    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    tf = transforms.Compose([
        transforms.Resize((ckpt["img_size"], ckpt["img_size"])),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    return model, ckpt["class_names"], tf, device

def predict(image_path: str, ckpt_path: str, topk: int = 3):
    model, class_names, tf, device = load_checkpoint(ckpt_path)
    img = Image.open(image_path).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
        vals, idxs = torch.topk(probs, k=min(topk, len(class_names)))
    return [(pretty(class_names[i]), float(v) * 100.0) for v, i in zip(vals, idxs)]

if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Kullanım: python inference_demo.py <checkpoint_yolu.pt> <yaprak_gorseli.jpg>")
        sys.exit(1)
    results = predict(sys.argv[2], sys.argv[1])
    print("\n--- Tahmin Sonuçları ---")
    for rank, (cls_name, prob) in enumerate(results, 1):
        print(f"{rank}. {cls_name}: %{prob:.2f}")
