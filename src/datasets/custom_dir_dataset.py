from pathlib import Path

from src.datasets.base_dataset import BaseDataset


class CustomDirDataset(BaseDataset):
    def __init__(self, data_dir):
        transcription_dir = Path(data_dir) / "transcriptions"

        data = []
        for path in sorted(transcription_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() != ".txt":
                continue

            data.append(
                {
                    "name": path.stem,
                    "text": path.read_text(encoding="utf-8-sig").strip(),
                }
            )
        super().__init__(data, text_only=True)
