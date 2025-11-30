# debug_classify_hagrid_sample.py
import os
import random
from PIL import Image
import torch
import torch.nn as nn

from preprocessing.transform_config import DATASET_PATH, REPORT_DIR
from preprocessing.augmentations import get_val_transforms
from training.train import create_model, DEVICE, SAVE_DIR

if __name__ == "__main__":
    # Load class names + model
    import json
    with open(os.path.join(REPORT_DIR, "class_names.json"), "r") as f:
        class_names = sorted(json.load(f))

    ckpt = torch.load(os.path.join(SAVE_DIR, "best_model.pth"), map_location=DEVICE)
    model = create_model(num_classes=len(ckpt["class_names"])).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.class_names = ckpt["class_names"]
    model.eval()

    tfm = get_val_transforms()

    # Pick a random class and a random image from that folder
    gesture = random.choice(class_names)
    folder = os.path.join(DATASET_PATH, gesture)
    img_name = random.choice([f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png"))])
    img_path = os.path.join(folder, img_name)

    print(f"🖼 Testing file: {img_path}")
    print(f"👉 True label: {gesture}")

    img = Image.open(img_path).convert("RGB")
    x = tfm(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        topk = torch.topk(probs, k=5)

    print("\n🔮 Top-5 predictions:")
    for idx, p in zip(topk.indices.tolist(), topk.values.tolist()):
        print(f"  {model.class_names[idx]:20s} : {p:.4f}")
