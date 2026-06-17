import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from models.mobilenetv2_model import create_model
from utils.transforms import test_transform


def parse_args():
    parser = argparse.ArgumentParser(description="Predict one fruit image")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", default="checkpoints/fruit_mobilenetv2.pth")
    parser.add_argument("--class-file", default="outputs/class_names.json")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    class_names = json.loads(Path(args.class_file).read_text(encoding="utf-8"))["classes"]
    model = create_model(len(class_names), pretrained=False, freeze_features=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)
    model.eval()

    image = Image.open(args.image).convert("RGB")
    tensor = test_transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        confidence, index = torch.max(probs, dim=0)

    print(f"Prediction: {class_names[index.item()]}")
    print(f"Confidence: {confidence.item() * 100:.2f}%")


if __name__ == "__main__":
    main()
