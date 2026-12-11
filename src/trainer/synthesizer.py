from pathlib import Path

import numpy as np

from src.trainer.inferencer import Inferencer


class Synthesizer(Inferencer):
    def __init__(self, *args, acoustic_model, **kwargs):
        super().__init__(*args, **kwargs)
        self.acoustic_model = acoustic_model

    def process_batch(self, batch_idx, batch, metrics, part):
        mel, mel_lengths, _ = self.acoustic_model.encode_text(batch["text"][0])
        mel = mel[..., : int(mel_lengths[0].item())]
        batch["spectrogram"] = mel
        batch["audio_path"] = batch["name"]

        mel_dir = Path(self.cfg_trainer.output_mel_dir)
        mel_dir.mkdir(parents=True, exist_ok=True)
        np.save(mel_dir / f"{batch['name'][0]}.npy", mel[0].cpu().numpy())
        return super().process_batch(batch_idx, batch, metrics, part)
