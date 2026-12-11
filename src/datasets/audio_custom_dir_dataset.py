from pathlib import Path

import soundfile as sf

from src.datasets.base_dataset import BaseDataset


class AudioCustomDirDataset(BaseDataset):
    def __init__(self, audio_dir, *args, **kwargs):
        data = []
        for path in sorted(Path(audio_dir).iterdir()):
            if not path.is_file() or path.suffix.lower() not in (
                ".mp3",
                ".wav",
                ".flac",
            ):
                continue
            data.append(
                {
                    "path": str(path.resolve()),
                    "text": "",
                    "audio_len": sf.info(str(path)).duration,
                }
            )
        super().__init__(data, *args, **kwargs)
