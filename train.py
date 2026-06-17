import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from models.mobilenetv2_model import create_model, unfreeze_last_blocks
from utils.dataset_loader import create_dataloader, resolve_dataset_paths
from utils.metrics import compute_basic_metrics, count_parameters
from utils.reporting import (
    dataset_summary,
    generate_conclusion,
    model_file_size_mb,
    plot_augmentation_examples,
    plot_class_distribution,
    plot_sample_images,
    plot_training_history,
    save_dataset_summary,
    save_evaluation_outputs,
    save_json,
)
from utils.transforms import test_transform, train_transform


def parse_args():
    parser = argparse.ArgumentParser(description="Fruit classification with MobileNetV2")
    parser.add_argument("--dataset-root", default="FruitDataset")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs-head", type=int, default=5)
    parser.add_argument("--epochs-finetune", type=int, default=5)
    parser.add_argument("--lr-head", type=float, default=0.001)
    parser.add_argument("--lr-finetune", type=float, default=0.0001)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_one_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return running_loss / len(loader), correct / total


def collect_predictions(model, loader, device):
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(predicted.cpu().numpy().tolist())
    return y_true, y_pred


def train_phase(model, train_loader, val_loader, criterion, optimizer, device, epochs, start_epoch, phase_name, checkpoint_path):
    history = []
    best_accuracy = 0.0
    for local_epoch in range(epochs):
        epoch = start_epoch + local_epoch
        train_loss, train_accuracy = run_one_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_accuracy = run_one_epoch(model, val_loader, criterion, optimizer, device, train=False)
        row = {
            "epoch": epoch,
            "phase": phase_name,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_accuracy
        }
        history.append(row)
        print(
            f"Epoch [{epoch}] {phase_name} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_accuracy * 100:.2f}%"
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Best model saved: {checkpoint_path} | Val Accuracy = {val_accuracy * 100:.2f}%")
    return history, best_accuracy


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    output_dir = Path(args.output_dir)
    figure_dir = output_dir / "figures"
    table_dir = output_dir / "tables"
    report_dir = output_dir / "reports"
    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path, val_path, test_path = resolve_dataset_paths(args.dataset_root)
    train_dataset, train_loader = create_dataloader(train_path, train_transform, args.batch_size, True, args.num_workers)
    val_dataset, val_loader = create_dataloader(val_path, test_transform, args.batch_size, False, args.num_workers)
    test_dataset = None
    test_loader = None
    if test_path is not None:
        test_dataset, test_loader = create_dataloader(test_path, test_transform, args.batch_size, False, args.num_workers)

    class_names = train_dataset.classes
    num_classes = len(class_names)
    print("\nClasses:")
    print(class_names)
    print(f"\nNumber of classes: {num_classes}")
    print(f"Training images: {len(train_dataset)}")
    print(f"Validation images: {len(val_dataset)}")
    if test_dataset is not None:
        print(f"Test images: {len(test_dataset)}")

    summary = dataset_summary(train_dataset, val_dataset, test_dataset)
    distribution_df = save_dataset_summary(summary, table_dir)
    plot_class_distribution(distribution_df, figure_dir)
    plot_sample_images(train_dataset, figure_dir)
    plot_augmentation_examples(train_dataset, figure_dir)
    save_json({"classes": class_names}, output_dir / "class_names.json")

    model = create_model(num_classes, pretrained=True, freeze_features=True).to(device)
    print("\nMobileNetV2 pretrained model loaded successfully")

    criterion = nn.CrossEntropyLoss()
    checkpoint_path = checkpoint_dir / "fruit_mobilenetv2.pth"
    train_start = time.perf_counter()
    history = []

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr_head)
    head_history, best_head_accuracy = train_phase(
        model, train_loader, val_loader, criterion, optimizer, device,
        args.epochs_head, 1, "transfer_learning", checkpoint_path
    )
    history.extend(head_history)

    unfreeze_last_blocks(model, trainable_blocks=4)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr_finetune)
    finetune_history, best_finetune_accuracy = train_phase(
        model, train_loader, val_loader, criterion, optimizer, device,
        args.epochs_finetune, args.epochs_head + 1, "fine_tuning", checkpoint_path
    )
    history.extend(finetune_history)
    train_time_seconds = time.perf_counter() - train_start
    best_val_accuracy = max(best_head_accuracy, best_finetune_accuracy)
    plot_training_history(history, figure_dir)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    eval_loader = test_loader if test_loader is not None else val_loader
    eval_split = "test" if test_loader is not None else "validation"
    y_true, y_pred = collect_predictions(model, eval_loader, device)
    metrics = compute_basic_metrics(y_true, y_pred)
    _, report_text, _ = save_evaluation_outputs(y_true, y_pred, class_names, report_dir)

    total_params, trainable_params = count_parameters(model)
    model_info = {
        "backbone": "MobileNetV2",
        "pretrained_weights": "torchvision MobileNet_V2_Weights.DEFAULT",
        "num_classes": num_classes,
        "total_parameters": total_params,
        "trainable_parameters_after_finetune": trainable_params,
        "model_size_mb": model_file_size_mb(checkpoint_path),
        "training_time_seconds": train_time_seconds,
        "best_validation_accuracy": best_val_accuracy,
        "evaluation_split": eval_split,
        "checkpoint_path": str(checkpoint_path)
    }
    save_json(model_info, report_dir / "model_information.json")
    save_json(metrics, report_dir / "evaluation_metrics.json")
    conclusion = generate_conclusion(metrics, best_val_accuracy, train_time_seconds, report_dir)

    print("\nEvaluation split:", eval_split)
    print(json.dumps(metrics, indent=2))
    print("\nClassification Report:")
    print(report_text)
    print("\nModel Information:")
    print(json.dumps(model_info, indent=2))
    print("\n" + conclusion)
    print("\nTraining Finished!")
    print(f"Best Validation Accuracy: {best_val_accuracy * 100:.2f}%")


if __name__ == "__main__":
    main()
