import os
import torch
import numpy as np
from PIL import Image
import torch.nn.functional as F
from medpy.filter.binary import largest_connected_component

from project.models.attention_unet import AttentionUNet
from project.models.unet import UNet
from project.datasets.dataset import BrainSegmentationDataset as Dataset
from project.utils.utils import gray2rgb, outline


# =========================
# 模型配置
# =========================
MODEL_CONFIGS = {
    "unet_bce_dice": ("unet", "./weights_bce_dice/unet_bce_dice.pt"),
    "unet_bce": ("unet", "./weights_bce/unet_bce.pt"),
    "unet_dice": ("unet", "./weights_dice/unet_dice.pt"),
    "att_bce_dice": ("attention_unet", "./weights_bce_dice/attention_unet_bce_dice.pt"),
    "att_bce": ("attention_unet", "./weights_bce/attention_unet_bce.pt"),
    "att_dice": ("attention_unet", "./weights_dice/attention_unet_dice.pt"),
}


def build_model(t):
    return UNet(3,1) if t=="unet" else AttentionUNet(3,1)


# =========================
# 后处理
# =========================
def postprocess(pred):
    pred = (pred > 0.5).astype(np.uint8)
    if pred.sum() > 0:
        pred = largest_connected_component(pred)
    return pred


# =========================
# 增强（image + GT 同步）
# =========================
def augment(image, mask, mode):
    """
    image: torch tensor (C,H,W)
    mask: numpy (H,W)
    return:
        image_aug: torch tensor (C,H,W)
        mask_aug: numpy (H,W)
    """
    device = image.device

    # =========================
    # original
    # =========================
    if mode == "original":
        return image, mask

    # =========================
    # flip（水平翻转）
    # =========================
    if mode == "flip":
        image = torch.flip(image, [2])          # W维
        mask = np.flip(mask, axis=1)            # numpy 对应W
        return image, mask

    # =========================
    # rotate（仿射）
    # =========================
    if mode == "rotate":
        img = image.unsqueeze(0)
        msk = torch.tensor(mask).unsqueeze(0).unsqueeze(0).float().to(device)

        angle = 15
        theta = torch.tensor([
            [np.cos(np.deg2rad(angle)), -np.sin(np.deg2rad(angle)), 0],
            [np.sin(np.deg2rad(angle)),  np.cos(np.deg2rad(angle)), 0]
        ], dtype=torch.float).unsqueeze(0).to(device)

        grid = F.affine_grid(theta, img.size(), align_corners=False)

        img = F.grid_sample(img, grid, align_corners=False)
        msk = F.grid_sample(msk, grid, mode='nearest', align_corners=False)

        return img.squeeze(0), msk.squeeze().cpu().numpy()

    # =========================
    # scale（⭐正确实现：resize + center crop）
    # =========================
    if mode == "scale":
        scale = 1.2

        img_np = image.cpu().numpy()
        msk_np = mask

        C, H, W = img_np.shape

        new_H, new_W = int(H * scale), int(W * scale)

        # ===== resize image =====
        img_resized = np.stack([
            np.array(
                Image.fromarray(img_np[c]).resize((new_W, new_H), Image.BILINEAR)
            )
            for c in range(C)
        ])

        # ===== resize mask =====
        msk_resized = np.array(
            Image.fromarray(msk_np).resize((new_W, new_H), Image.NEAREST)
        )

        # ===== center crop =====
        start_x = (new_H - H) // 2
        start_y = (new_W - W) // 2

        img_crop = img_resized[:, start_x:start_x+H, start_y:start_y+W]
        msk_crop = msk_resized[start_x:start_x+H, start_y:start_y+W]

        img_tensor = torch.from_numpy(img_crop).to(device)

        return img_tensor, msk_crop


# =========================
# 主函数
# =========================
def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = Dataset(
        images_dir="./data/kaggle_3m",
        subset="validation",
        image_size=256,
        random_sampling=False
    )

    idxs = [i for i in range(len(dataset)) if dataset[i][1].sum() > 0]
    print(f"Tumor slices: {len(idxs)}")

    aug_modes = ["original", "flip", "rotate", "scale"]

    # ===== 创建目录 =====
    for aug in aug_modes:
        os.makedirs(f"./results/{aug}/input", exist_ok=True)
        os.makedirs(f"./results/{aug}/gt", exist_ok=True)
        for m in MODEL_CONFIGS:
            os.makedirs(f"./results/{aug}/{m}", exist_ok=True)

    # ===== 加载模型 =====
    models = {}
    for name, (mtype, path) in MODEL_CONFIGS.items():
        if not os.path.exists(path):
            print(f"skip {name}")
            continue
        model = build_model(mtype).to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        models[name] = model

    # ===== 主循环 =====
    for idx in idxs:
        image, mask = dataset[idx]
        image = image.to(device)

        # ⭐ 修复 GT
        gt = (mask[0].cpu().numpy() > 0).astype(np.uint8)

        for aug in aug_modes:

            img_aug, gt_aug = augment(image, gt, aug)

            img_vis = img_aug[1].cpu().numpy()
            base = gray2rgb(img_vis)

            # ===== input =====
            Image.fromarray(base).save(f"./results/{aug}/input/{idx:04d}.png")

            # ===== GT =====
            gt_img = outline(base.copy(), gt_aug, [0,255,0])
            Image.fromarray(gt_img).save(f"./results/{aug}/gt/{idx:04d}.png")

            # ===== 每个模型 =====
            for name, model in models.items():

                with torch.no_grad():
                    pred = model(img_aug.unsqueeze(0))
                    pred = pred.squeeze().cpu().numpy()

                pred_mask = postprocess(pred)

                # 去脑外
                brain_mask = (img_vis > 0).astype(np.uint8)
                pred_mask = (pred_mask * brain_mask).astype(np.uint8)

                out = outline(base.copy(), gt_aug, [0,255,0])
                out = outline(out, pred_mask, [255,0,0])

                Image.fromarray(out).save(
                    f"./results/{aug}/{name}/{idx:04d}.png"
                )

    print("✅ 全部完成！")


if __name__ == "__main__":
    run()