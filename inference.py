import warnings
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate, to_absolute_path
from torch.utils.data import DataLoader

from src.datasets import MelDirDataset
from src.datasets.audio_custom_dir_dataset import AudioCustomDirDataset
from src.datasets.collate import collate_fn
from src.trainer import Inferencer
from src.transforms.spectrogram import MelSpectrogram, MelSpectrogramConfig
from src.utils.init_utils import set_random_seed

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(config):
    """
    Main script for inference. Instantiates the model, metrics, and
    dataloaders. Runs Inferencer to calculate metrics and (or)
    save predictions.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.inferencer.seed)

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    # setup data_loader instances
    # batch_transforms should be put on device
    if config.inferencer.audio_dir is not None:
        mel_config = MelSpectrogramConfig()
        dataset = AudioCustomDirDataset(
            audio_dir=to_absolute_path(config.inferencer.audio_dir),
            target_sr=mel_config.sr,
            instance_transforms={"get_spectrogram": MelSpectrogram(mel_config)},
        )
        dataloader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)
    else:
        dataset = MelDirDataset(to_absolute_path(config.inferencer.mel_dir))
        dataloader = DataLoader(dataset, batch_size=1)

    dataloaders = {"inference": dataloader}
    batch_transforms = {}

    # build model architecture, then print to console
    model = instantiate(config.model.generator).to(device)
    print(model)

    # get metrics
    metrics = {"inference": []}
    for metric_config in config.metrics.get("inference", []):
        metrics["inference"].append(instantiate(metric_config))

    # save_path for model predictions
    save_path = Path(to_absolute_path(config.inferencer.output_dir))
    save_path.mkdir(exist_ok=True, parents=True)

    config.inferencer.from_pretrained = to_absolute_path(
        config.inferencer.from_pretrained
    )
    config.inferencer.output_mel_dir = to_absolute_path(
        config.inferencer.output_mel_dir
    )
    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        batch_transforms=batch_transforms,
        save_path=save_path,
        metrics=metrics,
        skip_model_load=False,
    )

    logs = inferencer.run_inference()

    for part in logs.keys():
        for key, value in logs[part].items():
            full_key = part + "_" + key
            print(f"    {full_key:15s}: {value}")


if __name__ == "__main__":
    main()
