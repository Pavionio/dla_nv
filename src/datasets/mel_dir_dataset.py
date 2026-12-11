from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class MelDirDataset(Dataset):
    def __init__(self, mel_dir):
        self.files = sorted(
            path
            for path in Path(mel_dir).iterdir()
            if path.is_file() and path.suffix.lower() == ".npy"
        )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        mel = torch.from_numpy(np.load(path, allow_pickle=False))
        return {
            "spectrogram": mel.squeeze(0) if mel.ndim == 3 else mel,
            "audio_path": str(path),
        }
