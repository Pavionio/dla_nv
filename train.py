import warnings

import hydra
import torch
from dotenv import load_dotenv
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.data_utils import get_dataloaders
from src.trainer import Trainer
from src.utils.init_utils import set_random_seed, setup_saving_and_logging
from src.utils.io_utils import ROOT_PATH

load_dotenv(ROOT_PATH / ".env")
warnings.filterwarnings("ignore", category=UserWarning)


class TrainingPair:
    def __init__(self, generator, discriminator):
        self.generator = generator
        self.discriminator = discriminator

    def state_dict(self):
        return {
            "generator": self.generator.state_dict(),
            "discriminator": self.discriminator.state_dict(),
        }

    def load_state_dict(self, state):
        self.generator.load_state_dict(state["generator"])
        self.discriminator.load_state_dict(state["discriminator"])

    def step(self):
        self.generator.step()
        self.discriminator.step()

    def get_last_lr(self):
        return self.generator.get_last_lr()


@hydra.main(version_base=None, config_path="src/configs", config_name="baseline")
def main(config):
    """
    Main script for training. Instantiates the model, optimizer, scheduler,
    metrics, logger, writer, and dataloaders. Runs Trainer to train and
    evaluate the model.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.trainer.seed)

    project_config = OmegaConf.to_container(config)
    logger = setup_saving_and_logging(config)
    writer = instantiate(config.writer, logger, project_config)

    if config.trainer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.trainer.device

    # setup data_loader instances
    # batch_transforms should be put on device
    dataloaders, batch_transforms = get_dataloaders(config, device)

    # build model architecture, then print to console
    model = torch.nn.ModuleDict(
        {name: instantiate(model_config) for name, model_config in config.model.items()}
    ).to(device)
    logger.info(model)

    # get function handles of loss and metrics
    loss_function = instantiate(config.loss_function).to(device)

    metrics = {"train": [], "inference": []}
    for metric_type in ["train", "inference"]:
        for metric_config in config.metrics.get(metric_type, []):
            metrics[metric_type].append(instantiate(metric_config))

    # build optimizer, learning rate scheduler
    optimizer = TrainingPair(
        instantiate(config.optimizer, params=model["generator"].parameters()),
        instantiate(
            config.optimizer,
            params=list(model["mpd"].parameters()) + list(model["msd"].parameters()),
        ),
    )
    lr_scheduler = TrainingPair(
        instantiate(config.lr_scheduler, optimizer=optimizer.generator),
        instantiate(config.lr_scheduler, optimizer=optimizer.discriminator),
    )
    mel_transform = instantiate(
        config.transforms.instance_transforms.train.get_spectrogram
    ).to(device)

    # epoch_len = number of iterations for iteration-based training
    # epoch_len = None or len(dataloader) for epoch-based training
    epoch_len = config.trainer.get("epoch_len")

    trainer = Trainer(
        model=model,
        criterion=loss_function,
        metrics=metrics,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        mel_transform=mel_transform,
        config=config,
        device=device,
        dataloaders=dataloaders,
        epoch_len=epoch_len,
        logger=logger,
        writer=writer,
        batch_transforms=batch_transforms,
        skip_oom=config.trainer.get("skip_oom", True),
    )

    trainer.train()


if __name__ == "__main__":
    main()
