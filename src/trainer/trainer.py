from pathlib import Path

import torch

from src.logger.utils import plot_spectrogram
from src.trainer.base_trainer import BaseTrainer


class Trainer(BaseTrainer):
    def __init__(self, *args, mel_transform, **kwargs):
        self.mel_transform = mel_transform
        super().__init__(*args, **kwargs)

    def process_batch(self, batch, metrics):
        batch = self.transform_batch(self.move_batch_to_device(batch))
        audio = batch["audio"]
        mel = batch["spectrogram"]
        generator = self.model["generator"]
        discriminators = (self.model["mpd"], self.model["msd"])

        fake_audio = generator(mel)
        fake_audio = fake_audio[..., : audio.size(-1)]

        if self.is_train:
            self.optimizer.discriminator.zero_grad()
        real_scores, fake_scores = [], []
        for discriminator in discriminators:
            real, _ = discriminator(audio)
            fake, _ = discriminator(fake_audio.detach())
            real_scores.extend(real)
            fake_scores.extend(fake)
        loss_d = self.criterion.discriminator_loss(real_scores, fake_scores)
        if self.is_train:
            loss_d.backward()
            self.optimizer.discriminator.step()
            self.optimizer.discriminator.zero_grad()
            self.optimizer.generator.zero_grad()

        fake_scores, real_features, fake_features = [], [], []
        for discriminator in discriminators:
            with torch.no_grad():
                _, real = discriminator(audio)
            scores, fake = discriminator(fake_audio)
            fake_scores.extend(scores)
            real_features.extend(real)
            fake_features.extend(fake)

        fake_mel = self.mel_transform(fake_audio.squeeze(1))
        losses = self.criterion.generator_loss(
            fake_scores, real_features, fake_features, mel, fake_mel
        )
        if self.is_train:
            losses["loss"].backward()
            self.optimizer.discriminator.zero_grad()
            self._clip_grad_norm()
            self.optimizer.generator.step()
            if self.lr_scheduler is not None and self.lr_scheduler_step == "batch":
                self.lr_scheduler.step()

        batch.update(losses)
        batch["loss_d"] = loss_d
        batch["fake_audio"] = fake_audio
        batch["fake_spectrogram"] = fake_mel
        for name in self.config.writer.loss_names:
            metrics.update(name, batch[name].item())
        metric_type = "train" if self.is_train else "inference"
        for metric in self.metrics[metric_type]:
            metrics.update(metric.name, metric(**batch))
        return batch

    def _log_batch(self, batch_idx, batch, mode="train"):
        file_id = Path(batch["audio_path"][0]).stem
        sample_rate = self.mel_transform.config.sr
        self.writer.add_image(
            f"{file_id}_spectrogram",
            plot_spectrogram(batch["spectrogram"][0].detach().cpu()),
        )
        self.writer.add_image(
            f"{file_id}_fake_spectrogram",
            plot_spectrogram(batch["fake_spectrogram"][0].detach().cpu()),
        )
        self.writer.add_audio(
            f"{file_id}_audio", batch["audio"][0], sample_rate=sample_rate
        )
        self.writer.add_audio(
            f"{file_id}_fake_audio", batch["fake_audio"][0], sample_rate=sample_rate
        )
