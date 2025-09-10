from lightning import LightningModule
import torch

from ..scaling_functions import ScalerLoader
from ..architectures import ModelType
from ..loss_functions import LossLoader
from ..samplers import edm_sample
from ...utils import get_scheduler_with_warmup


class EdmFramework(LightningModule):

    def __init__(self, model_configs) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.scaler = ScalerLoader(model_configs)
        self.model = ModelType[model_configs.architecture.name].value(
            **model_configs.architecture.config
        )
        self.loss = LossLoader(model_configs.loss)
        self.optimizer = model_configs.optimizer

        self.P_mean = model_configs.framework.config.P_mean
        self.P_std = model_configs.framework.config.P_std
        self.sigma_data = model_configs.framework.config.sigma_data
        self.sigma_min = model_configs.framework.config.sigma_min if "sigma_min" in model_configs.framework.config else 0
        self.sigma_max = model_configs.framework.config.sigma_max if "sigma_max" in model_configs.framework.config else float("inf")

        self.test_outputs = []

    def forward(self, noisy_image, sigma, **inputs):
        inputs = self.scaler(**inputs)

        c_skip = self.sigma_data**2 / (sigma**2 + self.sigma_data**2)
        c_out = sigma * self.sigma_data / (sigma**2 + self.sigma_data**2).sqrt()
        c_in = 1 / (self.sigma_data**2 + sigma**2).sqrt()
        c_noise = sigma.log() / 4

        F_x = self.model(
            noisy_image=c_in * noisy_image, sigma=c_noise.flatten(), **inputs
        )
        output = c_skip * noisy_image + c_out * F_x

        return torch.nn.ReLU()(output)

    def general_step(self, inputs, target):
        if self.scaler.scale_rain:
            target = self.scaler.rain_scaler.standardize(target)

        rnd_normal = torch.randn([target.shape[0], 1, 1, 1], device=target.device)
        sigma = (rnd_normal * self.P_std + self.P_mean).exp()
        sigma = sigma.clamp(min=self.sigma_min, max=self.sigma_max)
        weight = (sigma**2 + self.sigma_data**2) / (sigma * self.sigma_data) ** 2

        n = torch.randn_like(target) * sigma
        output = self(noisy_image=target + n, sigma=sigma, **inputs)
        loss = torch.mean(weight * self.loss(output, target))

        return loss, output

    def configure_optimizers(self):
        optimizer = getattr(torch.optim, self.optimizer.name)(
            self.parameters(), **self.optimizer.config
        )

        if "lr_scheduler" in self.optimizer:
            lr_scheduler = get_scheduler_with_warmup(
                optimizer,
                total_steps=int(self.trainer.estimated_stepping_batches),
                **self.optimizer.lr_scheduler,
            )

            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": lr_scheduler,
                    "interval": "step",
                    "frequency": 1,
                },
            }

        return optimizer

    def training_step(self, batch, batch_index: int):
        inputs, target = batch
        loss, output = self.general_step(inputs, target)

        self.log(
            f"train_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        return loss

    def validation_step(self, batch, batch_index: int):
        inputs, target = batch
        loss, output = self.general_step(inputs, target)

        self.log(
            f"val_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        return loss

    def test_step(self, batch, batch_index: int):
        inputs, target = batch
        noise = torch.randn_like(target)
        output = edm_sample(self, noise, inputs)
        loss = torch.nn.MSELoss()(output, target)

        self.log(
            f"test_loss",
            loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            sync_dist=True,
        )

        if self.scaler.scale_rain:
            output = self.scaler.rain_scaler.inverse(output)

        self.test_outputs.append(output.cpu().numpy())

        return loss
