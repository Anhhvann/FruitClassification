# FruitClassification

PyTorch fruit classification project for Kaggle/GitHub. The image pipeline follows the reference project `FruitRecognition_Kaggle` and only changes the backbone from ResNet18 to MobileNetV2.

## Reference Pipeline Kept

- Dataset loader: `torchvision.datasets.ImageFolder`
- DataLoader: `torch.utils.data.DataLoader`
- Dataset folders: `FruitDataset/train`, `FruitDataset/validation`, optional `FruitDataset/test`
- Resize: `224 x 224`
- Normalization: ImageNet mean/std
- Train augmentation: `RandomHorizontalFlip` and `RandomRotation(15)`
- Evaluation: validation set, or test set when `FruitDataset/test` exists

## Model Change

- Backbone: MobileNetV2
- Weights: ImageNet pretrained weights from torchvision
- Classifier: final linear layer changed to match the number of fruit classes
- Training: transfer learning phase, then fine-tuning of the last MobileNetV2 feature blocks

## Expected Dataset Structure

```text
FruitDataset/
  train/
    Apple/
    Banana/
    ...
  validation/
    Apple/
    Banana/
    ...
  test/                  # optional
    Apple/
    Banana/
    ...
```

## Run Training

```bash
pip install -r requirements.txt
python train.py --dataset-root FruitDataset --epochs-head 5 --epochs-finetune 5
```

## Run Evaluation

```bash
python evaluate.py --dataset-root FruitDataset --checkpoint checkpoints/fruit_mobilenetv2.pth
```

## Report Outputs

Training creates report-ready artifacts in `outputs/`:

- Dataset summary: total images, total classes, class list, image count per class
- Data visualization: sample image per class, augmentation examples, distribution chart
- Training process: training/validation accuracy and loss curves
- Evaluation: accuracy, precision, recall, F1-score
- Classification report per class
- Confusion matrix with class names
- Model information: parameter count, model size, training time
- Automatic Vietnamese conclusion for the report
