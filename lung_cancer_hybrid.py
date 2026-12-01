"""
Hybrid CNN-Transformer for 3-class lung histopathology classification.

Reference architecture described in the user's paper:
EfficientNet-B0 multi-scale features -> feature fusion -> CBAM residual
attention -> 2-layer Transformer -> attention pooling -> classifier.

This is an implementation scaffold based on the paper's method section.
It is not the original authors' source code and must be validated against
the exact dataset split, preprocessing, and experimental environment.
"""

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_recall_fscore_support
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class GaussianFeatureNoise(nn.Module):
    def __init__(self, sigma=0.025):
        super().__init__()
        self.sigma = sigma

    def forward(self, x):
        if self.training and self.sigma > 0:
            return x + torch.randn_like(x) * self.sigma
        return x


class CBAMResidual(nn.Module):
    """CBAM channel + spatial attention with a residual connection."""
    def __init__(self, channels=256, reduction=8, dropout=0.2):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.channel_mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels)
        )
        self.spatial_conv = nn.Conv2d(
            2, 1, kernel_size=7, padding=3, bias=False
        )
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x):
        avg = F.adaptive_avg_pool2d(x, 1).flatten(1)
        mx = F.adaptive_max_pool2d(x, 1).flatten(1)
        channel_weights = torch.sigmoid(
            self.channel_mlp(avg) + self.channel_mlp(mx)
        ).unsqueeze(-1).unsqueeze(-1)
        refined = x * channel_weights

        spatial_avg = torch.mean(refined, dim=1, keepdim=True)
        spatial_max = torch.max(refined, dim=1, keepdim=True).values
        spatial_weights = torch.sigmoid(
            self.spatial_conv(torch.cat([spatial_avg, spatial_max], dim=1))
        )
        refined = refined * spatial_weights
        return self.dropout(refined) + x


class HybridLungClassifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        self.features = backbone.features

        # torchvision EfficientNet-B0 feature stages:
        # features[2] -> 24 channels; features[4] -> 80;
        # features[8] -> 1280 channels.
        self.proj3 = nn.Conv2d(24, 128, kernel_size=1)
        self.proj5 = nn.Conv2d(80, 128, kernel_size=1)
        self.proj7 = nn.Conv2d(1280, 128, kernel_size=1)

        self.fusion = nn.Sequential(
            nn.Conv2d(384, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.2)
        )
        self.feature_noise = GaussianFeatureNoise(sigma=0.025)
        self.cbam = CBAMResidual(256, reduction=8, dropout=0.2)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=256,
            nhead=4,
            dim_feedforward=512,
            dropout=0.2,
            activation="gelu",
            batch_first=True,
            norm_first=False
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=2
        )
        self.token_norm = nn.LayerNorm(256)
        self.pool_score = nn.Linear(256, 1)
        self.pool_dropout = nn.Dropout(0.1)

        self.classifier = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
        self.classifier_temperature = 2.0

    def forward(self, x):
        # Extract the three hierarchical feature maps.
        f3 = self.features[:3](x)       # B x 24 x H x W
        f5 = self.features[3:5](f3)     # B x 80 x H x W
        f7 = self.features[5:](f5)      # B x 1280 x 7 x 7

        target_size = f7.shape[-2:]
        g3 = F.interpolate(
            self.proj3(f3), size=target_size,
            mode="bilinear", align_corners=False
        )
        g5 = F.interpolate(
            self.proj5(f5), size=target_size,
            mode="bilinear", align_corners=False
        )
        g7 = self.proj7(f7)

        fused = self.fusion(torch.cat([g3, g5, g7], dim=1))
        fused = self.feature_noise(fused)
        refined = self.cbam(fused)

        # 7x7 spatial grid -> 49 tokens of dimension 256.
        tokens = refined.flatten(2).transpose(1, 2)
        tokens = self.transformer(tokens)
        tokens = self.token_norm(tokens)

        # Temperature-scaled attention pooling (tau = 1.5).
        scores = self.pool_score(tokens).squeeze(-1) / 1.5
        weights = torch.softmax(scores, dim=1)
        weights = self.pool_dropout(weights)
        pooled = torch.sum(tokens * weights.unsqueeze(-1), dim=1)

        logits = self.classifier(pooled)
        return logits / self.classifier_temperature


class TransformSubset(Dataset):
    """Apply a fold-specific transform while retaining ImageFolder labels."""
    def __init__(self, imagefolder, indices, transform):
        self.imagefolder = imagefolder
        self.indices = list(indices)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        path, label = self.imagefolder.samples[self.indices[item]]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.RandomResizedCrop(
            IMAGE_SIZE, scale=(0.85, 1.0)
        ),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2,
            saturation=0.2, hue=0.03
        ),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train_tf, val_tf


def run_one_fold(model, train_loader, val_loader, device,
                 epochs=20, patience=4, learning_rate=1.5e-4):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=2e-4
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.20)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item() * images.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} | val loss {val_loss:.4f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                print("Early stopping.")
                break

    model.load_state_dict(best_state)
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_labels, all_predictions, all_probabilities = [], [], []
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        all_labels.extend(labels.numpy().tolist())
        all_predictions.extend(probabilities.argmax(1).cpu().numpy().tolist())
        all_probabilities.extend(probabilities.cpu().numpy().tolist())
    return (
        np.asarray(all_labels),
        np.asarray(all_predictions),
        np.asarray(all_probabilities)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True,
                        help="Root folder with one subfolder per class.")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    args = parser.parse_args()

    seed_everything(args.seed)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ImageFolder expects:
    # data/lung_aca/*.jpg, data/lung_n/*.jpg, data/lung_scc/*.jpg
    metadata_dataset = datasets.ImageFolder(args.data)
    class_names = metadata_dataset.classes
    targets = np.asarray(metadata_dataset.targets)
    print("Classes:", class_names)
    print("Images:", len(metadata_dataset))

    train_tf, val_tf = get_transforms()
    train_base = datasets.ImageFolder(args.data)
    val_base = datasets.ImageFolder(args.data)

    splitter = StratifiedKFold(
        n_splits=5, shuffle=True, random_state=args.seed
    )
    oof_true = np.full(len(targets), -1, dtype=np.int64)
    oof_pred = np.full(len(targets), -1, dtype=np.int64)
    oof_prob = np.zeros((len(targets), len(class_names)), dtype=np.float32)
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        splitter.split(np.zeros(len(targets)), targets), start=1
    ):
        print(f"\n========== FOLD {fold}/5 ==========")
        train_set = TransformSubset(train_base, train_idx, train_tf)
        val_set = TransformSubset(val_base, val_idx, val_tf)

        train_loader = DataLoader(
            train_set, batch_size=args.batch_size, shuffle=True,
            num_workers=args.workers, pin_memory=True
        )
        val_loader = DataLoader(
            val_set, batch_size=args.batch_size, shuffle=False,
            num_workers=args.workers, pin_memory=True
        )

        model = HybridLungClassifier(
            num_classes=len(class_names),
            pretrained=not args.no_pretrained
        ).to(device)

        model = run_one_fold(
            model, train_loader, val_loader, device,
            epochs=args.epochs
        )

        y_true, y_pred, y_prob = predict(model, val_loader, device)
        oof_true[val_idx] = y_true
        oof_pred[val_idx] = y_pred
        oof_prob[val_idx] = y_prob

        fold_accuracy = accuracy_score(y_true, y_pred)
        fold_scores.append(float(fold_accuracy))
        print(f"Fold {fold} accuracy: {fold_accuracy:.5f}")

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "fold": fold
            },
            output_dir / f"model_fold_{fold}.pth"
        )

    overall_accuracy = accuracy_score(oof_true, oof_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        oof_true, oof_pred, average="macro", zero_division=0
    )
    report = classification_report(
        oof_true, oof_pred, target_names=class_names,
        output_dict=True, zero_division=0
    )
    matrix = confusion_matrix(oof_true, oof_pred).tolist()

    results = {
        "classes": class_names,
        "fold_accuracies": fold_scores,
        "mean_fold_accuracy": float(np.mean(fold_scores)),
        "std_fold_accuracy": float(np.std(fold_scores)),
        "oof_accuracy": float(overall_accuracy),
        "oof_macro_precision": float(precision),
        "oof_macro_recall": float(recall),
        "oof_macro_f1": float(f1),
        "confusion_matrix": matrix,
        "classification_report": report
    }
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    np.save(output_dir / "oof_probabilities.npy", oof_prob)
    print("\n===== AGGREGATED OUT-OF-FOLD RESULTS =====")
    print(json.dumps(results, indent=2))
    print("\nSaved models and metrics to:", output_dir.resolve())


if __name__ == "__main__":
    main()
