import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from pathlib import Path
BASE = Path(__file__).resolve().parent  

model = nn.Sequential(
    nn.Conv2d(1, 32, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Conv2d(32, 64, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.MaxPool2d(2),
    nn.Flatten(),
    nn.Linear(64 * 7 * 7, 128),
    nn.ReLU(),
    nn.Linear(128, 10),
    nn.Softmax(dim=1)
)

model.load_state_dict(torch.load(BASE / "cnn_model.pth", map_location="cpu"))
model.eval()

def preprocess(path):
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    img = img.convert("L")
    img = ImageOps.invert(img)
    img = img.resize((28, 28))
    x = np.array(img, dtype=np.float32) / 255.0
    return torch.tensor(x)

files = sorted(p for p in (BASE / "my_digits").iterdir()
               if p.suffix.lower() in [".jpg", ".jpeg", ".png"])   
if not files:
    raise SystemExit(f"사진을 찾지 못했습니다: {BASE / 'my_digits'}")

plt.figure(figsize=(2.5 * len(files), 3))
for i, path in enumerate(files):
    x = preprocess(path)
    with torch.no_grad():
        probs = model(x.unsqueeze(0).unsqueeze(0))
    pred = probs.argmax(dim=1).item()
    conf = probs.max().item()
    print(f"{path.name}: 예측 {pred} (확률 {conf : .1%})")

    plt.subplot(1, len(files), i + 1)
    plt.imshow(x, cmap="gray")
    plt.title(f"{path.stem} → {pred}\n({conf:.0%})",
              color="green" if path.stem == str(pred) else "red")
    plt.axis("off")

plt.tight_layout()
plt.savefig(BASE / "my_digits_result.png", dpi=150)
plt.show()