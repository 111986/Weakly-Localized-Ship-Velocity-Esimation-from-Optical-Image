import torch.nn as nn
import math
import torch
import torch.nn.functional as F


class ShipVelocityEstimationLoss(nn.Module):
    def __init__(self, bce_weight=1.0, iou_weight=1.0, mse_weight=1.0, warmup_epoch=20, decay_type='cos'):
        super().__init__()
        self.base_bce_weight = bce_weight
        self.base_iou_weight = iou_weight
        self.mse_weight = mse_weight
        self.warmup_epoch = warmup_epoch
        self.criterion1 = nn.BCEWithLogitsLoss()
        self.criterion2 = nn.MSELoss()
        self.decay_type = decay_type
        self.epoch = 0

    def update_epoch(self, epoch):
        self.epoch = epoch

    def get_decay_factor(self):
        if self.epoch >= self.warmup_epoch:
            return 0
        t = self.epoch / self.warmup_epoch
        return 0.5 * (1 + math.cos(math.pi * t))

    @staticmethod
    def soft_iou_loss(pred, target, eps=1e-6):
        pred = torch.sigmoid(pred)
        intersection = (pred * target).sum(dim=(1, 2))
        union = (pred + target - pred * target).sum(dim=(1, 2))
        iou = (intersection + eps) / (union + eps)
        return 1 - iou.mean()

    def cam_constraint_loss(self, pred, target, constraint_in_region=False):
        pred = F.softplus(pred)
        target = torch.where((target > 0) & (target < 1), torch.ones_like(target), target)
        out_region = (pred * (1 - target)).sum(dim=(1, 2)) / ((1 - target).sum(dim=(1, 2)) + 1e-6)
        if constraint_in_region:
            in_region = (pred * target).sum(dim=(1, 2)) / (target.sum(dim=(1, 2)) + 1e-6)
            loss_in = -in_region.mean()
        loss_out = out_region.mean()
        loss = loss_in + loss_out if constraint_in_region else loss_out
        return loss

    def forward(self, outputs, targets):
        decay_factor = self.get_decay_factor()
        bce_weight = self.base_bce_weight * decay_factor
        iou_weight = self.base_iou_weight * decay_factor

        bce = self.criterion1(outputs['cam'], targets['heatmap'])
        iou = self.cam_constraint_loss(outputs['cam'], targets['heatmap'], constraint_in_region=False)
        mse = self.criterion2(outputs['speed'], targets['speed'])

        total_loss = bce_weight * bce + iou_weight * iou + mse * self.mse_weight
        return total_loss, torch.tensor([bce.detach(), iou.detach(), mse.detach()], device=total_loss.device)


class ShipVelocityEstimationLossV2(nn.Module):
    def __init__(self, mse_weight=0.0, cam_weight=0.0, warmup_epoch=20, decay_type='cos'):
        super().__init__()
        self.cam_weight = cam_weight
        self.mse_weight = mse_weight
        self.warmup_epoch = warmup_epoch
        self.criterion = nn.MSELoss()
        self.decay_type = decay_type
        self.epoch = 0

    def update_epoch(self, epoch):
        self.epoch = epoch

    def get_decay_factor(self):
        if self.epoch >= self.warmup_epoch:
            return 0
        t = self.epoch / self.warmup_epoch
        return 0.5 * (1 + math.cos(math.pi * t))

    @staticmethod
    def cam_constraint_loss(pred, target, constraint_in_region=False):
        out_region = (pred * (1 - target)).sum(dim=(1, 2)) / ((1 - target).sum(dim=(1, 2)) + 1e-6)
        if constraint_in_region:
            in_region = (pred * target).sum(dim=(1, 2)) / (target.sum(dim=(1, 2)) + 1e-6)
            loss_in = -in_region.mean()
        loss_out = out_region.mean()
        loss = loss_in + loss_out if constraint_in_region else loss_out
        return loss

    def forward(self, outputs, targets):
        decay_factor = self.get_decay_factor()
        cam = self.cam_constraint_loss(outputs['cam'], targets['heatmap'], constraint_in_region=True)
        mse = self.criterion(outputs['speed'], targets['speed'])
        cam_weight = decay_factor * self.cam_weight

        total_loss = cam_weight * cam + mse * self.mse_weight
        return total_loss, torch.tensor([cam.detach(), mse.detach()], device=total_loss.device)

