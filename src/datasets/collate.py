import torch


def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    audio_lengths = {item["audio"].shape[-1] for item in dataset_items}
    if len(audio_lengths) != 1:
        raise ValueError("Audio lengths in a batch must be equal")
    return {
        "audio": torch.stack([item["audio"] for item in dataset_items]),
        "spectrogram": torch.stack(
            [item["spectrogram"].squeeze(0) for item in dataset_items]
        ),
        "text": [item["text"] for item in dataset_items],
        "audio_path": [item["audio_path"] for item in dataset_items],
    }
