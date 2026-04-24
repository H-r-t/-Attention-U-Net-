import argparse
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from project.datasets.dataset import BrainSegmentationDataset as Dataset
from project.utils.logger import Logger
from project.losses.loss import BCEDiceLoss, BCELoss, DiceLossOnly
from project.transforms.transform import transforms
from project.models.unet import UNet
from project.models.attention_unet import AttentionUNet
from project.utils.utils import log_images, dsc


def get_criterion(loss_name):
    """根据名称返回对应的损失函数"""
    if loss_name == "bce_dice":
        return BCEDiceLoss()
    elif loss_name == "bce":
        return BCELoss()
    elif loss_name == "dice":
        return DiceLossOnly()
    else:
        raise ValueError(f"Unknown loss: {loss_name}")


def main(args):
    makedirs(args)
    snapshotargs(args)

    device = torch.device("cpu" if not torch.cuda.is_available() else args.device)

    print(f"Training {args.model} on {device}")
    print(f"Loss function: {args.loss}")
    print(f"Weights will be saved to: {args.weights}/{args.model}_{args.loss}.pt")
    print(f"Logs will be saved to: {args.logs}")

    loader_train, loader_valid = data_loaders(args)
    loaders = {"train": loader_train, "valid": loader_valid}

    # =====================
    # 选择模型
    # =====================
    if args.model == "unet":
        model = UNet(
            in_channels=Dataset.in_channels,
            out_channels=Dataset.out_channels
        )
    else:
        model = AttentionUNet(
            in_channels=Dataset.in_channels,
            out_channels=Dataset.out_channels
        )

    model.to(device)

    # =====================
    # 损失函数（根据参数选择）
    # =====================
    criterion = get_criterion(args.loss)
    best_validation_dsc = 0.0

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    logger = Logger(args.logs)
    loss_train = []
    loss_valid = []

    step = 0

    for epoch in tqdm(range(args.epochs), total=args.epochs):
        for phase in ["train", "valid"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            validation_pred = []
            validation_true = []

            for i, data in enumerate(loaders[phase]):
                if phase == "train":
                    step += 1

                x, y_true = data
                x, y_true = x.to(device), y_true.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    y_pred = model(x)

                    if y_pred.shape[2:] != y_true.shape[2:]:
                        y_pred = torch.nn.functional.interpolate(
                            y_pred,
                            size=y_true.shape[2:],
                            mode='bilinear',
                            align_corners=False
                        )

                    loss = criterion(y_pred, y_true)

                    if phase == "valid":
                        loss_valid.append(loss.item())

                        y_pred_np = y_pred.detach().cpu().numpy()
                        validation_pred.extend(
                            [y_pred_np[s] for s in range(y_pred_np.shape[0])]
                        )

                        y_true_np = y_true.detach().cpu().numpy()
                        validation_true.extend(
                            [y_true_np[s] for s in range(y_true_np.shape[0])]
                        )

                        # 可视化（每10个epoch或最后一个epoch）
                        if (epoch % args.vis_freq == 0) or (epoch == args.epochs - 1):
                            if i * args.batch_size < args.vis_images:
                                tag = "image/{}".format(i)
                                num_images = args.vis_images - i * args.batch_size
                                logger.image_list_summary(
                                    tag,
                                    log_images(x, y_true, y_pred)[:num_images],
                                    step,
                                )

                    if phase == "train":
                        loss_train.append(loss.item())
                        loss.backward()
                        optimizer.step()

                if phase == "train" and (step + 1) % 10 == 0:
                    log_loss_summary(logger, loss_train, step)
                    loss_train = []

            if phase == "valid":
                log_loss_summary(logger, loss_valid, step, prefix="val_")

                mean_dsc = np.mean(
                    dsc_per_volume(
                        validation_pred,
                        validation_true,
                        loader_valid.dataset.patient_slice_index,
                    )
                )

                print(f"\n[Epoch {epoch}] Validation DSC: {mean_dsc:.6f}")
                print(f"Best DSC so far: {best_validation_dsc:.6f}")

                logger.scalar_summary("val_dsc", mean_dsc, step)

                # 保存最优模型（使用模型名+损失名）
                if mean_dsc > best_validation_dsc or best_validation_dsc == 0.0:
                    best_validation_dsc = mean_dsc
                    model_filename = f"{args.model}_{args.loss}.pt"
                    torch.save(
                        model.state_dict(),
                        os.path.join(args.weights, model_filename)
                    )
                    print(f"✓ Model saved to {args.weights}/{model_filename} with DSC={mean_dsc:.6f}")
                else:
                    print(f"✗ Model not saved (DSC={mean_dsc:.6f} < {best_validation_dsc:.6f})")

                loss_valid = []

    print("\n" + "=" * 50)
    print(f"Training completed!")
    print(f"Best validation mean DSC: {best_validation_dsc:.6f}")
    print("=" * 50)


def worker_init(worker_id):
    np.random.seed(42 + worker_id)


def data_loaders(args):
    dataset_train, dataset_valid = datasets(args)

    loader_train = DataLoader(
        dataset_train,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        worker_init_fn=worker_init,
    )

    loader_valid = DataLoader(
        dataset_valid,
        batch_size=args.batch_size,
        drop_last=False,
        num_workers=args.workers,
        worker_init_fn=worker_init,
    )

    return loader_train, loader_valid


def datasets(args):
    train = Dataset(
        images_dir=args.images,
        subset="train",
        image_size=args.image_size,
        transform=transforms(scale=args.aug_scale, angle=args.aug_angle, flip_prob=0.5),
    )

    valid = Dataset(
        images_dir=args.images,
        subset="validation",
        image_size=args.image_size,
        random_sampling=False,
    )

    return train, valid


def dsc_per_volume(validation_pred, validation_true, patient_slice_index):
    dsc_list = []
    num_slices = np.bincount([p[0] for p in patient_slice_index])

    index = 0
    for p in range(len(num_slices)):
        y_pred = np.array(validation_pred[index: index + num_slices[p]])
        y_true = np.array(validation_true[index: index + num_slices[p]])

        dsc_list.append(dsc(y_pred, y_true))
        index += num_slices[p]

    return dsc_list


def log_loss_summary(logger, loss, step, prefix=""):
    logger.scalar_summary(prefix + "loss", np.mean(loss), step)


def makedirs(args):
    os.makedirs(args.weights, exist_ok=True)
    os.makedirs(args.logs, exist_ok=True)


def snapshotargs(args):
    args_file = os.path.join(args.logs, "args.json")
    with open(args_file, "w") as fp:
        json.dump(vars(args), fp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Training U-Net / Attention U-Net for brain MRI segmentation"
    )

    # 模型参数
    parser.add_argument("--model", type=str, default="attention_unet",
                        help="unet or attention_unet")

    # 损失函数参数（新增）
    parser.add_argument("--loss", type=str, default="bce",
                        choices=["bce_dice", "bce", "dice"],
                        help="loss function: bce_dice, bce, dice")

    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--workers", type=int, default=0)

    parser.add_argument("--vis-images", type=int, default=200)
    parser.add_argument("--vis-freq", type=int, default=10)

    parser.add_argument("--weights", type=str, default="./weights_bce")
    parser.add_argument("--logs", type=str, default="./logs_attention_unet_bce")
    parser.add_argument("--images", type=str, default="./data/kaggle_3m")

    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--aug-scale", type=int, default=0)
    parser.add_argument("--aug-angle", type=int, default=0)

    args = parser.parse_args()

    # 自动设置日志目录（如果未指定）
    if args.logs == "./logs":
        args.logs = f"./logs_{args.model}_{args.loss}"

    main(args)