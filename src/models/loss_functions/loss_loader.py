import torch
import torch.nn as nn
from .loss_type import LossType


class LossLoader(nn.Module):
    def __init__(self, loss_configs):
        super().__init__()

        self.reduction = loss_configs.reduction if "reduction" in loss_configs else True
        self.loss = LossType[loss_configs.name].value(**loss_configs.config)

    def forward(self, prediction, target, mask=None):
        loss = self.loss(prediction, target)

        if self.reduction:
            return torch.mean(loss)
        else:
            return loss
