import os
import csv
import numpy as np
import torch
from tqdm import tqdm

from project.models.unet import UNet
from project.models.attention_unet import AttentionUNet
from project.datasets.dataset import BrainSegmentationDataset


# =========================
# 配置
# =========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

THRESHOLDS = np.linspace(0.1, 0.6, 6)  # ⭐ 自动找最佳阈值

MODEL_CONFIGS = {
    "unet_bce": ("unet", "weights_bce/unet_bce.pt"),
    "unet_dice": ("unet", "weights_dice/unet_dice.pt"),
    "unet_bce_dice": ("unet", "weights_bce_dice/unet_bce_dice.pt"),
    "att_bce": ("attention_unet", "weights_bce/attention_unet_bce.pt"),
    "att_dice": ("attention_unet", "weights_dice/attention_unet_dice.pt"),
    "att_bce_dice": ("attention_unet", "weights_bce_dice/attention_unet_bce_dice.pt"),
}


# =========================
# IoU
# =========================
def compute_iou(pred, gt):
    intersection = (pred * gt).sum()
    union = pred.sum() + gt.sum() - intersection

    if union == 0:
        return None

    return intersection / union


# =========================
# 加载模型
# =========================
def load_model(model_type, path):
    if model_type == "unet":
        model = UNet(3, 1)
    else:
        model = AttentionUNet(3, 1)

    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


# =========================
# 主函数
# =========================
def main():
    print("Loading dataset...")

    dataset = BrainSegmentationDataset(
        images_dir="./data/kaggle_3m",
        subset="all",
        random_sampling=False
    )

    print("Loading models...")
    models = {}

    for name, (mtype, path) in MODEL_CONFIGS.items():
        if os.path.exists(path):
            models[name] = load_model(mtype, path)
            print(f"✓ {name}")
        else:
            print(f"✗ {name} missing")

    results = {name: [] for name in models}
    best_thresholds = {name: 0 for name in models}

    print("\nStart evaluating...\n")

    for i in tqdm(range(len(dataset))):
        image, gt = dataset[i]

        gt = gt[0].numpy()

        if gt.sum() == 0:
            continue

        image = image.unsqueeze(0).to(DEVICE)

        for name, model in models.items():
            with torch.no_grad():
                pred = model(image)
                pred = torch.sigmoid(pred).squeeze().cpu().numpy()

            best_iou = 0

            for t in THRESHOLDS:
                pred_bin = (pred > t).astype(np.float32)
                val = compute_iou(pred_bin, gt)

                if val is not None and val > best_iou:
                    best_iou = val
                    best_thresholds[name] = t

            results[name].append(best_iou)

    # =========================
    # 输出 + 保存CSV
    # =========================
    print("\n===== Final Results =====\n")

    with open("iou_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Mean IoU", "Max IoU", "Best Threshold"])

        for name, vals in results.items():
            vals = np.array(vals)

            if len(vals) == 0:
                continue

            mean_iou = vals.mean()
            max_iou = vals.max()
            best_t = best_thresholds[name]

            print(f"{name}:")
            print(f"  Mean IoU: {mean_iou:.4f}")
            print(f"  Max  IoU: {max_iou:.4f}")
            print(f"  Best Th: {best_t:.2f}")
            print("-" * 30)

            writer.writerow([name, mean_iou, max_iou, best_t])

    print("\n✅ Results saved to iou_results.csv")


if __name__ == "__main__":
    main()