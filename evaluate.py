import argparse
import json
from pathlib import Path

import torch

from models.mobilenetv2_model import create_model
from train import collect_predictions
from utils.dataset_loader import create_dataloader, resolve_dataset_paths
from utils.metrics import compute_basic_metrics, count_parameters
from utils.reporting import model_file_size_mb, save_evaluation_outputs, save_json
from utils.transforms import test_transform


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained MobileNetV2 fruit classifier")
    parser.add_argument("--dataset-root", default="FruitDataset")
    parser.add_argument("--checkpoint", default="checkpoints/fruit_mobilenetv2.pth")
    parser.add_argument("--output-dir", default="outputs/reports")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, val_path, test_path = resolve_dataset_paths(args.dataset_root)
    eval_path = test_path if test_path is not None else val_path
    eval_split = "test" if test_path is not None else "validation"

    dataset, loader = create_dataloader(eval_path, test_transform, args.batch_size, False, args.num_workers)
    model = create_model(len(dataset.classes), pretrained=False, freeze_features=False)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.to(device)

    y_true, y_pred = collect_predictions(model, loader, device)
    metrics = compute_basic_metrics(y_true, y_pred)
    _, report_text, cm_path = save_evaluation_outputs(y_true, y_pred, dataset.classes, args.output_dir)

    total_params, trainable_params = count_parameters(model)
    model_info = {
        "backbone": "MobileNetV2",
        "num_classes": len(dataset.classes),
        "total_parameters": total_params,
        "trainable_parameters": trainable_params,
        "model_size_mb": model_file_size_mb(args.checkpoint),
        "evaluation_split": eval_split,
        "confusion_matrix_path": str(cm_path)
    }
    save_json(metrics, Path(args.output_dir) / "evaluation_metrics.json")
    save_json(model_info, Path(args.output_dir) / "model_information_eval.json")

    print("Evaluation split:", eval_split)
    print(json.dumps(metrics, indent=2))
    print("\nClassification Report:")
    print(report_text)


if __name__ == "__main__":
    main()
