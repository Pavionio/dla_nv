from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate, to_absolute_path
from speechbrain.inference.TTS import Tacotron2
from torch.utils.data import DataLoader

from src.datasets.custom_dir_dataset import CustomDirDataset
from src.trainer.synthesizer import Synthesizer
from src.utils.init_utils import set_random_seed


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    set_random_seed(config.inferencer.seed)

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    if config.synthesizer.text is not None:
        dataset = [{"name": "text", "text": config.synthesizer.text}]
    else:
        dataset = CustomDirDataset(
            data_dir=to_absolute_path(config.synthesizer.text_dir)
        )
    dataloaders = {"inference": DataLoader(dataset, batch_size=1)}

    model = instantiate(config.model.generator).to(device)
    acoustic_model = Tacotron2.from_hparams(
        source=config.synthesizer.acoustic_model,
        savedir=to_absolute_path(config.synthesizer.model_dir),
        run_opts={"device": device},
    )
    acoustic_model.mods.model.decoder.max_decoder_steps = (
        config.synthesizer.max_decoder_steps
    )

    metrics = {"inference": []}
    for metric_config in config.metrics.get("inference", []):
        metrics["inference"].append(instantiate(metric_config))

    config.inferencer.from_pretrained = to_absolute_path(
        config.inferencer.from_pretrained
    )
    config.inferencer.output_mel_dir = to_absolute_path(
        config.inferencer.output_mel_dir
    )
    synthesizer = Synthesizer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        save_path=Path(to_absolute_path(config.inferencer.output_dir)),
        metrics=metrics,
        batch_transforms={},
        acoustic_model=acoustic_model,
    )
    synthesizer.run_inference()


if __name__ == "__main__":
    main()
