import argparse
import json
from pathlib import Path

import comet_ml
import numpy as np
import pandas as pd
import torch
import utmosv2
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from torchvision.transforms.functional import to_pil_image
from tqdm.auto import tqdm

from src.datasets import AudioCustomDirDataset, MelDirDataset
from src.logger.utils import plot_spectrogram
from src.transforms.spectrogram import MelSpectrogram, MelSpectrogramConfig
from src.utils.io_utils import write_json

ROOT_PATH = Path(__file__).resolve().parents[1]


def mel_l1(reference, generated):
    if reference.shape != generated.shape:
        return None
    return float(np.abs(reference - generated).mean())


def log_mel(experiment, name, mel):
    image = plot_spectrogram(mel, name=name)
    experiment.log_image(to_pil_image(image), name=name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-name", required=True)
    parser.add_argument("--fake-audio-dir", type=Path, required=True)
    parser.add_argument("--fake-mel-dir", type=Path)
    parser.add_argument("--input-mel-dir", type=Path)
    parser.add_argument("--original-audio-dir", type=Path)
    parser.add_argument("--original-mel-dir", type=Path)
    parser.add_argument("--text-dir", type=Path)
    parser.add_argument("--ids", nargs="*", default=[])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--utmos-checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-comet", action="store_true")
    args = parser.parse_args()

    transform = MelSpectrogram(MelSpectrogramConfig()).eval()
    generated_dataset = AudioCustomDirDataset(
        args.fake_audio_dir,
        target_sr=transform.config.sr,
        instance_transforms={"get_spectrogram": transform},
    )
    original_dataset = None
    if args.original_audio_dir is not None:
        original_dataset = AudioCustomDirDataset(
            args.original_audio_dir,
            target_sr=transform.config.sr,
            instance_transforms={"get_spectrogram": transform},
        )
    generated_mel_dataset = (
        MelDirDataset(args.fake_mel_dir) if args.fake_mel_dir else None
    )
    input_mel_dataset = (
        MelDirDataset(args.input_mel_dir) if args.input_mel_dir else None
    )
    original_mel_dataset = (
        MelDirDataset(args.original_mel_dir) if args.original_mel_dir else None
    )

    generated_audio = {
        Path(item["path"]).stem: i for i, item in enumerate(generated_dataset._index)
    }
    original_audio = (
        {Path(item["path"]).stem: i for i, item in enumerate(original_dataset._index)}
        if original_dataset is not None
        else {}
    )
    generated_mel = (
        {path.stem: i for i, path in enumerate(generated_mel_dataset.files)}
        if generated_mel_dataset is not None
        else {}
    )
    input_mel = (
        {path.stem: i for i, path in enumerate(input_mel_dataset.files)}
        if input_mel_dataset is not None
        else {}
    )
    original_mel = (
        {path.stem: i for i, path in enumerate(original_mel_dataset.files)}
        if original_mel_dataset is not None
        else {}
    )
    texts = (
        {path.stem: path for path in args.text_dir.glob("*.txt")}
        if args.text_dir
        else {}
    )
    selected_ids = list(
        dict.fromkeys(file_id for file_id in args.ids if file_id in generated_audio)
    )

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    utmos_checkpoint = args.utmos_checkpoint or hf_hub_download(
        repo_id="sarulab-speech/UTMOSv2", filename="fold0_s42_best_model.pth"
    )
    mos_model = utmosv2.create_model(
        pretrained=True, checkpoint_path=utmos_checkpoint, device=device
    )
    rows = []
    examples = {}
    for file_id, index in tqdm(generated_audio.items(), desc="metrics"):
        fake_item = generated_dataset[index]
        fake_audio = fake_item["audio"].squeeze(0)
        row = {
            "id": file_id,
            "utmos_generated": float(
                mos_model.predict(
                    data=fake_audio,
                    sr=transform.config.sr,
                    device=device,
                    verbose=False,
                )[0]
            ),
        }
        if file_id in original_audio:
            real_item = original_dataset[original_audio[file_id]]
            row["utmos_original"] = float(
                mos_model.predict(
                    data=real_item["audio"].squeeze(0),
                    sr=transform.config.sr,
                    device=device,
                    verbose=False,
                )[0]
            )
        if file_id in generated_mel:
            fake_mel = generated_mel_dataset[generated_mel[file_id]][
                "spectrogram"
            ].numpy()
        else:
            fake_mel = fake_item["spectrogram"].squeeze(0).numpy()
        conditioning_mel = (
            input_mel_dataset[input_mel[file_id]]["spectrogram"].numpy()
            if file_id in input_mel
            else None
        )
        real_mel = None
        if file_id in original_mel or file_id in original_audio:
            if file_id in original_mel:
                real_mel = original_mel_dataset[original_mel[file_id]][
                    "spectrogram"
                ].numpy()
            else:
                real_mel = real_item["spectrogram"].squeeze(0).numpy()
            row["mel_frames_original"] = real_mel.shape[1]
            row["mel_frames_generated"] = fake_mel.shape[1]
        if conditioning_mel is not None:
            generated_for_loss = fake_mel
            row["input_mel_frames"] = conditioning_mel.shape[1]
            row["mel_frames_generated"] = fake_mel.shape[1]
            if (
                len(fake_audio)
                == conditioning_mel.shape[1] * transform.config.hop_length
                and fake_mel.shape[1] == conditioning_mel.shape[1] + 1
            ):
                generated_for_loss = fake_mel[:, : conditioning_mel.shape[1]]
                row["mel_frames_trimmed"] = 1
            row["mel_l1_vocoder"] = mel_l1(conditioning_mel, generated_for_loss)
            row["mel_l1_status"] = (
                "ok" if row["mel_l1_vocoder"] is not None else "different_lengths"
            )
        elif args.input_mel_dir is None and real_mel is not None:
            row["mel_l1_reconstruction"] = mel_l1(real_mel, fake_mel)
            row["mel_l1_status"] = (
                "ok"
                if row["mel_l1_reconstruction"] is not None
                else "different_lengths"
            )
        else:
            row["mel_l1_status"] = "missing_reference"
        rows.append(row)
        if file_id in selected_ids:
            examples[file_id] = {
                "fake_mel": fake_mel,
                "real_mel": real_mel,
                "input_mel": conditioning_mel,
                "text": texts[file_id].read_text(encoding="utf-8-sig").strip()
                if file_id in texts
                else None,
                "metrics": row,
            }

    results = pd.DataFrame(rows)
    summary = {"num_examples": len(results)}
    summary["mel_l1_different_lengths"] = int(
        (results["mel_l1_status"] == "different_lengths").sum()
    )
    summary["mel_l1_missing_reference"] = int(
        (results["mel_l1_status"] == "missing_reference").sum()
    )
    for name in (
        "utmos_generated",
        "utmos_original",
        "mel_l1_vocoder",
        "mel_l1_reconstruction",
    ):
        if name in results:
            values = results[name].dropna()
            summary[f"{name}_count"] = len(values)
            if len(values):
                summary[f"{name}_mean"] = float(values.mean())
                summary[f"{name}_median"] = float(values.median())

    output_dir = (
        args.output_dir or ROOT_PATH / "saved" / "metrics" / args.experiment_name
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_dir / "metrics.csv", index=False)
    write_json(summary, output_dir / "summary.json")

    example_rows = []
    for file_id in selected_ids:
        metrics = examples[file_id]["metrics"]
        example_rows.append(
            {
                "id": file_id,
                "text": examples[file_id]["text"],
                "mel_l1": metrics.get(
                    "mel_l1_vocoder", metrics.get("mel_l1_reconstruction")
                ),
                "utmos_generated": metrics["utmos_generated"],
                "utmos_original": metrics.get("utmos_original"),
            }
        )
    examples_table = pd.DataFrame(
        example_rows,
        columns=[
            "id",
            "text",
            "mel_l1",
            "utmos_generated",
            "utmos_original",
        ],
    )
    if selected_ids:
        examples_table.to_csv(output_dir / "examples.csv", index=False)

    if args.no_comet:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return

    load_dotenv(ROOT_PATH / ".env")
    experiment = comet_ml.Experiment()
    experiment.set_name(args.experiment_name)
    experiment.log_metrics(summary)
    experiment.log_table(filename="metrics.csv", tabular_data=results, headers=True)
    if selected_ids:
        experiment.log_table(
            filename="examples.csv", tabular_data=examples_table, headers=True
        )
    for file_id in selected_ids:
        fake_path = Path(generated_dataset._index[generated_audio[file_id]]["path"])
        experiment.log_audio(
            audio_data=str(fake_path),
            file_name=f"{file_id}_generated{fake_path.suffix}",
        )
        if file_id in original_audio:
            real_path = Path(original_dataset._index[original_audio[file_id]]["path"])
            experiment.log_audio(
                audio_data=str(real_path),
                file_name=f"{file_id}_original{real_path.suffix}",
            )
        if examples[file_id]["text"] is not None:
            experiment.log_text(examples[file_id]["text"], metadata={"id": file_id})
        log_mel(experiment, f"{file_id}_generated_mel", examples[file_id]["fake_mel"])
        if examples[file_id]["input_mel"] is not None:
            log_mel(experiment, f"{file_id}_input_mel", examples[file_id]["input_mel"])
        if examples[file_id]["real_mel"] is not None:
            log_mel(
                experiment, f"{file_id}_original_mel", examples[file_id]["real_mel"]
            )
    experiment.end()
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
