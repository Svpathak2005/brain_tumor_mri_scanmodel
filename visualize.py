import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from config import CFG
from dataset import build_loaders
from model import SymmetryAwareTriageNet
from train import evaluate


def apply_saved_cfg(cfg, saved_cfg):
    cfg.img_size = saved_cfg.get("img_size", cfg.img_size)
    cfg.dropout = saved_cfg.get("dropout", cfg.dropout)
    cfg.use_imagenet_weights = saved_cfg.get("use_imagenet_weights", cfg.use_imagenet_weights)
    cfg.confidence_threshold = saved_cfg.get("confidence_threshold", cfg.confidence_threshold)
    cfg.entropy_threshold = saved_cfg.get("entropy_threshold", cfg.entropy_threshold)
    cfg.mc_samples = saved_cfg.get("mc_samples", cfg.mc_samples)

    return cfg


def get_test_predictions(model, loader, cfg):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(cfg.device)
            labels = labels.to(cfg.device)

            logits, _ = model(images)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix_heatmap(all_labels, all_preds, class_names, normalize=True, save_path=None):
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))

    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        cm = np.nan_to_num(cm)

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True label",
        xlabel="Predicted label",
        title="Normalized Confusion Matrix" if normalize else "Confusion Matrix",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    fmt = ".2f" if normalize else "d"
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)
    plt.show()


def plot_classification_metrics(class_names, precision, recall, f1, save_path=None):
    x = np.arange(len(class_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width, precision, width, label="Precision", color="#377eb8")
    ax.bar(x, recall, width, label="Recall", color="#4daf4a")
    ax.bar(x + width, f1, width, label="F1-score", color="#ff7f00")

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title("Per-class Precision / Recall / F1")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200)
    plt.show()


def plot_prediction_counts(class_names, all_labels, all_preds, save_path=None):
    true_counts = [np.sum(all_labels == idx) for idx in range(len(class_names))]
    pred_counts = [np.sum(all_preds == idx) for idx in range(len(class_names))]

    x = np.arange(len(class_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - width / 2, true_counts, width, label="Actual", color="#4daf4a")
    ax.bar(x + width / 2, pred_counts, width, label="Predicted", color="#e41a1c")

    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("Test Set Actual vs Predicted Class Counts")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=200)
    plt.show()


def main(model_path, save_path):
    cfg = CFG()

    print("Loading saved checkpoint:", model_path)
    checkpoint = torch.load(model_path, map_location=cfg.device)
    cfg = apply_saved_cfg(cfg, checkpoint.get("cfg", {}))

    train_loader, val_loader, test_loader, class_names, class_to_idx = build_loaders(cfg)

    model = SymmetryAwareTriageNet(
        num_classes=len(class_names),
        dropout=cfg.dropout,
        use_imagenet_weights=cfg.use_imagenet_weights,
    ).to(cfg.device)
    model.load_state_dict(checkpoint["model_state"])

    print("Class order:", class_names)
    print("Class mapping:", class_to_idx)
    print("Device:", cfg.device)

    test_loss, test_acc, test_f1, test_report = evaluate(
        model=model,
        loader=test_loader,
        criterion=torch.nn.CrossEntropyLoss(),
        cfg=cfg,
        class_names=class_names,
    )

    print("\nFinal Test Results")
    print(f"Test Loss:      {test_loss:.4f}")
    print(f"Test Accuracy:  {test_acc:.4f}")
    print(f"Test Macro F1:  {test_f1:.4f}")
    print(test_report)

    all_labels, all_preds = get_test_predictions(model, test_loader, cfg)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels,
        all_preds,
        labels=list(range(len(class_names))),
        zero_division=0,
    )

    output_dir = os.path.dirname(save_path) if os.path.dirname(save_path) else "."
    os.makedirs(output_dir, exist_ok=True)

    plot_confusion_matrix_heatmap(
        all_labels=all_labels,
        all_preds=all_preds,
        class_names=class_names,
        normalize=True,
        save_path=save_path,
    )

    plot_classification_metrics(
        class_names=class_names,
        precision=precision,
        recall=recall,
        f1=f1,
        save_path=os.path.join(output_dir, "classification_metrics.png"),
    )

    plot_prediction_counts(
        class_names=class_names,
        all_labels=all_labels,
        all_preds=all_preds,
        save_path=os.path.join(output_dir, "prediction_counts.png"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize saved MRI tumor classification results.")
    parser.add_argument(
        "--model",
        default="best_kaggle_symmetry_triage_model.pth",
        help="Path to the saved checkpoint file.",
    )
    parser.add_argument(
        "--output",
        default="confusion_matrix.png",
        help="Path to save the confusion matrix heatmap image.",
    )
    args = parser.parse_args()

    main(model_path=args.model, save_path=args.output)
