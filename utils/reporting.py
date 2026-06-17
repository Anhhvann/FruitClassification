import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix

from utils.dataset_loader import class_distribution
from utils.transforms import IMAGENET_MEAN, IMAGENET_STD, train_transform


def ensure_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(data, path):
    path = Path(path)
    ensure_dir(path.parent)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def dataset_summary(train_dataset, val_dataset, test_dataset=None):
    distributions = {
        "train": class_distribution(train_dataset),
        "validation": class_distribution(val_dataset)
    }
    total_images = len(train_dataset) + len(val_dataset)
    if test_dataset is not None:
        distributions["test"] = class_distribution(test_dataset)
        total_images += len(test_dataset)
    return {
        "total_images": total_images,
        "total_classes": len(train_dataset.classes),
        "classes": list(train_dataset.classes),
        "class_distribution": distributions
    }


def save_dataset_summary(summary, output_dir):
    output_dir = ensure_dir(output_dir)
    save_json(summary, output_dir / "dataset_summary.json")
    rows = []
    for split, counts in summary["class_distribution"].items():
        for class_name, count in counts.items():
            rows.append({"split": split, "class": class_name, "count": count})
    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "class_distribution.csv", index=False, encoding="utf-8-sig")
    return df


def plot_class_distribution(distribution_df, output_dir):
    output_dir = ensure_dir(output_dir)
    plt.figure(figsize=(12, 6))
    sns.barplot(data=distribution_df, x="class", y="count", hue="split")
    plt.title("Dataset Distribution by Class")
    plt.xlabel("Class")
    plt.ylabel("Number of Images")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    path = output_dir / "class_distribution.png"
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def plot_sample_images(dataset, output_dir):
    output_dir = ensure_dir(output_dir)
    samples_by_class = {}
    for path, label in dataset.samples:
        class_name = dataset.classes[label]
        if class_name not in samples_by_class:
            samples_by_class[class_name] = path
        if len(samples_by_class) == len(dataset.classes):
            break

    cols = min(4, len(samples_by_class)) or 1
    rows = (len(samples_by_class) + cols - 1) // cols
    plt.figure(figsize=(4 * cols, 4 * rows))
    for idx, (class_name, path) in enumerate(samples_by_class.items(), start=1):
        img = Image.open(path).convert("RGB").resize((224, 224))
        plt.subplot(rows, cols, idx)
        plt.imshow(img)
        plt.title(class_name)
        plt.axis("off")
    plt.tight_layout()
    out_path = output_dir / "sample_images_by_class.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def denormalize_tensor(tensor):
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = (tensor.cpu() * std + mean).clamp(0, 1)
    return image.permute(1, 2, 0).numpy()


def plot_augmentation_examples(dataset, output_dir, num_examples=6):
    output_dir = ensure_dir(output_dir)
    image_path, label = dataset.samples[0]
    class_name = dataset.classes[label]
    image = Image.open(image_path).convert("RGB")

    plt.figure(figsize=(3 * num_examples, 3))
    for idx in range(num_examples):
        augmented = denormalize_tensor(train_transform(image))
        plt.subplot(1, num_examples, idx + 1)
        plt.imshow(augmented)
        plt.title(f"{class_name} #{idx + 1}")
        plt.axis("off")
    plt.tight_layout()
    out_path = output_dir / "augmentation_examples.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def plot_training_history(history, output_dir):
    output_dir = ensure_dir(output_dir)
    history_df = pd.DataFrame(history)
    history_df.to_csv(output_dir / "training_history.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history_df["epoch"], history_df["train_loss"], label="Training Loss")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history_df["epoch"], history_df["train_accuracy"], label="Training Accuracy")
    plt.plot(history_df["epoch"], history_df["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    out_path = output_dir / "training_curves.png"
    plt.savefig(out_path, dpi=300)
    plt.close()
    return out_path


def save_evaluation_outputs(y_true, y_pred, class_names, output_dir):
    output_dir = ensure_dir(output_dir)
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )
    save_json(report_dict, output_dir / "classification_report.json")
    (output_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")
    pd.DataFrame(report_dict).transpose().to_csv(
        output_dir / "classification_report.csv", encoding="utf-8-sig"
    )

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(max(8, len(class_names) * 0.8), max(6, len(class_names) * 0.7)))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    cm_path = output_dir / "confusion_matrix.png"
    plt.savefig(cm_path, dpi=300)
    plt.close()
    return report_dict, report_text, cm_path


def model_file_size_mb(path):
    path = Path(path)
    return path.stat().st_size / (1024 * 1024) if path.exists() else 0.0


def generate_conclusion(metrics, best_val_accuracy, train_time_seconds, output_dir):
    accuracy_pct = metrics["accuracy"] * 100
    precision_pct = metrics["precision"] * 100
    recall_pct = metrics["recall"] * 100
    f1_pct = metrics["f1_score"] * 100
    if accuracy_pct >= 90:
        quality = "mo hinh dat ket qua tot, co kha nang phan biet cac lop trai cay on dinh."
    elif accuracy_pct >= 75:
        quality = "mo hinh dat ket qua kha, tuy nhien van co the nham lan o mot so lop co dac trung gan nhau."
    else:
        quality = "mo hinh can duoc cai thien them bang cach bo sung du lieu, tang so epoch hoac tinh chinh tham so huan luyen."

    text = (
        "Ket luan bao cao:\n"
        f"- Do chinh xac danh gia dat {accuracy_pct:.2f}%, precision {precision_pct:.2f}%, "
        f"recall {recall_pct:.2f}% va F1-score {f1_pct:.2f}%.\n"
        f"- Do chinh xac validation tot nhat trong qua trinh huan luyen la {best_val_accuracy * 100:.2f}%.\n"
        f"- Tong thoi gian huan luyen: {train_time_seconds:.2f} giay.\n"
        f"- Nhan xet: {quality}\n"
        "- Pipeline tien xu ly anh giu theo project FruitRecognition_Kaggle: resize 224x224, "
        "chuan hoa ImageNet, augmentation RandomHorizontalFlip va RandomRotation(15), "
        "nap du lieu bang ImageFolder/DataLoader. Backbone duoc thay bang MobileNetV2 pretrained."
    )
    path = ensure_dir(output_dir) / "conclusion.txt"
    path.write_text(text, encoding="utf-8")
    return text
