import torch
import torch.nn as nn


# =========================
# Dice Loss（标准稳定版）
# =========================
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        """
        pred: logits（未经过 sigmoid）
        target: 0/1 mask
        """

        target = target.float()

        # logits → probability
        pred = torch.sigmoid(pred)

        # flatten
        pred = pred.view(pred.size(0), -1)
        target = target.view(target.size(0), -1)

        intersection = (pred * target).sum(dim=1)
        union = pred.sum(dim=1) + target.sum(dim=1)

        dice = (2. * intersection + self.smooth) / (union + self.smooth)

        return 1 - dice.mean()


# =========================
# BCE Loss（配合 logits）
# =========================
class BCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, pred, target):
        """
        pred: logits（未 sigmoid）
        target: 0/1
        """
        target = target.float()
        return self.bce(pred, target)


# =========================
# BCE + Dice（推荐主力）
# =========================
class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.smooth = 1e-5

    def forward(self, pred, target):
        """
        pred: logits（未 sigmoid）
        target: 0/1
        """

        target = target.float()

        # ===== BCE =====
        bce_loss = self.bce(pred, target)

        # ===== Dice =====
        pred_sigmoid = torch.sigmoid(pred)

        pred_flat = pred_sigmoid.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        dice_loss = 1 - dice.mean()

        # ===== Combine =====
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


# =========================
# Dice Only（用于对比实验）
# =========================
class DiceLossOnly(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        target = target.float()

        pred = torch.sigmoid(pred)

        pred_flat = pred.view(pred.size(0), -1)
        target_flat = target.view(target.size(0), -1)

        intersection = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice = (2. * intersection + self.smooth) / (union + self.smooth)

        return 1 - dice.mean()