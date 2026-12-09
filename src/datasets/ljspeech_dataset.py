import random
from pathlib import Path

import soundfile

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH


class LJSpeechDataset(BaseDataset):
    def __init__(self, part, data_dir=None, val_size=100, random_seed=42, **kwargs):
        assert part in ("train", "val")

        if data_dir is None:
            data_dir = ROOT_PATH / "data"
        self._data_dir = Path(data_dir)

        with (self._data_dir / "metadata.csv").open(encoding="utf-8") as file:
            records = [line.rstrip().split("|", 2) for line in file if line.strip()]

        rng = random.Random(random_seed)
        rng.shuffle(records)
        records = records[:val_size] if part == "val" else records[val_size:]

        index = []
        for file_id, _, text in records:
            path = self._data_dir / "wavs" / f"{file_id}.wav"
            info = soundfile.info(str(path))
            index.append(
                {
                    "path": str(path.resolve()),
                    "text": text,
                    "audio_len": info.duration,
                }
            )

        kwargs.setdefault("target_sr", 22050)
        super().__init__(index, **kwargs)
