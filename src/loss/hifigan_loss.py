import torch
from torch import nn
from torch.nn import functional as F


class HIFIGANLoss(nn.Module):
    def __init__(self, lambda_fm=2.0, lambda_mel=45.0):
        super().__init__()

        self.lambda_fm = lambda_fm
        self.lambda_mel = lambda_mel

    def adversarial_loss(self, fake_scores):
        return sum(((i - 1) ** 2).mean() for i in fake_scores)

    def fm_loss(self, real_features, fake_features):
        loss = 0
        for real_discriminator, fake_discriminator in zip(real_features, fake_features):
            for real_map, fake_map in zip(real_discriminator, fake_discriminator):
                loss += F.l1_loss(real_map, fake_map)
        return loss

    def mel_loss(self, real_mel, fake_mel):
        return F.l1_loss(real_mel, fake_mel)

    def generator_loss(
        self, fake_scores, real_features, fake_features, real_mel, fake_mel
    ):
        adv_loss = self.adversarial_loss(fake_scores)
        fm_loss = self.fm_loss(real_features, fake_features)
        mel_loss = self.mel_loss(real_mel, fake_mel)

        loss = adv_loss + self.lambda_fm * fm_loss + self.lambda_mel * mel_loss
        return {
            "loss": loss,
            "adv_loss": adv_loss,
            "fm_loss": fm_loss,
            "mel_loss": mel_loss,
        }

    def discriminator_loss(self, real_scores, fake_scores):
        return sum(
            ((i - 1) ** 2).mean() + (j**2).mean()
            for i, j in zip(real_scores, fake_scores)
        )
