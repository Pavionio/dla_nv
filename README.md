# Neural Vocoder with PyTorch

<p align="center">
  <a href="#about">About</a> •
  <a href="#installation">Installation</a> •
  <a href="#training">Training</a> •
  <a href="#inference">Inference</a> •
  <a href="#synthesis">Synthesis</a> •
  <a href="#evaluation">Evaluation</a> •
  <a href="#credits">Credits</a> •
  <a href="#license">License</a>
</p>

## About

This repository contains a PyTorch implementation of the [HiFi-GAN](https://arxiv.org/abs/2010.05646) neural vocoder. The generator reconstructs audio from mel spectrogram. The model is trained on [LJSpeech](https://keithito.com/LJ-Speech-Dataset/). For text-to-speech synthesis, the repository uses [SpeechBrain Tacotron 2](https://huggingface.co/speechbrain/tts-tacotron2-ljspeech) to generate mel spectrograms and HiFi-GAN to reconstruct audio.

See the [homework assignment](https://github.com/markovka17/dla/tree/2026/hw3_nv).


## Installation

Follow these steps to install the project:

0. (Optional) Create and activate new environment using [`conda`](https://conda.io/projects/conda/en/latest/user-guide/getting-started.html) or `venv` ([`+pyenv`](https://github.com/pyenv/pyenv)).

   a. `conda` version:

   ```bash
   # create env
   conda create -n dla_nv  python=3.12

   # activate env
   conda activate dla_nv
   ```

   b. `venv` (`+pyenv`) version:

   ```bash
   # create env
   ~/.pyenv/versions/3.12/bin/python3 -m venv dla_nv

   # alternatively, using default python version
   python3 -m venv dla_nv

   # activate env
   source dla_nv/bin/activate
   ```

1. Install all required packages

   ```bash
   pip install -r requirements.txt
   ```
   For GPU execution, install a CUDA-compatible PyTorch build.
2. Install `pre-commit`:
   ```bash
   pre-commit install
   ```
3. Download the trained generator weights from Google Drive (if needed):
   ```bash
   pip install gdown
   mkdir -p saved
   gdown --fuzzy 'https://drive.google.com/file/d/1hRm36az4iPAnFkIAI98s6cwIK3lMJVqj/view?usp=sharing' -O saved/generator_v1.pth
   ```


## Training

To configure Comet ML, copy `.env.example` to `.env` in the project root and
fill in your API key and experiment settings. `.env` is ignored by Git.
Environment variables already set in the shell take precedence over `.env`.
The API key is read from `COMET_API_KEY` and is not included in the Hydra config. To run without sending logs to Comet, use writer.mode=offline.

Download [LJSpeech](https://keithito.com/LJ-Speech-Dataset/) and unpack it so that it contains:

```text
LJSpeech-1.1/
├── metadata.csv
└── wavs/
    ├── LJ001-0001.wav
    └── ...
```

Training uses Hydra configs from src/configs.

To train a model, run the following command:

```bash
python train.py model=v1 writer.run_name=hifigan_v1 dataloader.batch_size=4 optimizer.lr=0.0002 '+optimizer.betas=[0.8,0.99]' +datasets.train.data_dir=/path/to/LJSpeech-1.1 +datasets.val.data_dir=/path/to/LJSpeech-1.1
```

Checkpoints are stored in saved/<run_name>/. To overwrite an existing experiment directory, add trainer.override=true. To resume from a checkpoint in that directory, use the same run name and add:

```bash
trainer.resume_from=model_best.pth
```

After training, extract the generator weights from a full checkpoint:

```bash
python -m scripts.convert_weights path/to/model_best.pth saved/generator_v1.pth
```
Use the generator-only file for inference and synthesis. To resume training, keep the full checkpoint.


## Inference

`inference.py` runs the generator on a directory of mel spectrograms or reconstructs audio from a directory of audio files. Use the same `model` configuration as the generator checkpoint.

### From mel spectrograms

Place NumPy `.npy` files in a directory. Each file should contain a mel spectrogram of shape `[80, frames]` using the project's mel preprocessing.

```bash
python inference.py model=v1 inferencer.from_pretrained=saved/generator_v1.pth inferencer.mel_dir=path/to/mels inferencer.output_dir=saved/inference
```

Generated audio files are saved in `saved/inference/inference/` with the same filenames as the input files.

### From audio

Place `.wav`, `.flac` or `.mp3` files in a directory and run:

```bash
python inference.py model=v1 inferencer.from_pretrained=saved/generator_v1.pth inferencer.audio_dir=path/to/audio inferencer.output_dir=saved/inference inferencer.output_mel_dir=saved/inference_mels
```

The script extracts mel spectrograms, saves them to `saved/inference_mels/` and reconstructs audio in `saved/inference/inference/`. If both audio_dir and mel_dir are set, the script uses audio_dir. Output files with matching names can be overwritten.

## Synthesis

`synthesize.py` uses SpeechBrain Tacotron 2 and the trained HiFi-GAN generator. For a dataset, place one text file per utterance in a `transcriptions` directory:

```text
custom_dataset/
└── transcriptions/
    ├── example1.txt
    └── example2.txt
```

Run synthesis:

```bash
python synthesize.py model=v1 inferencer.from_pretrained=saved/generator_v1.pth synthesizer.text_dir=path/to/custom_dataset inferencer.output_dir=saved/synthesis inferencer.output_mel_dir=saved/synthesis_mels
```

The generated audio files are written to `saved/synthesis/inference/`, and the Tacotron mel spectrograms are written to `saved/synthesis_mels/`. Their filenames match the transcription IDs. The input folder and output folders can be changed through the Hydra parameters.

To synthesize a typed prompt instead of a dataset:

```bash
python synthesize.py model=v1 inferencer.from_pretrained=saved/generator_v1.pth 'synthesizer.text="To synthesize a typed prompt instead of a dataset do this."' inferencer.output_dir=saved/prompt inferencer.output_mel_dir=saved/prompt_mels
```

The resulting audio is `saved/prompt/inference/text.wav`. `synthesizer.max_decoder_steps` controls the Tacotron decoding limit and defaults to 4000.

## Evaluation

Use `scripts.calc_metrics` to calculate metrics for all generated audio files in a directory. The script calculates UTMOS for generated audio and for matching original audio, if provided. It can also calculate mel L1 between matching spectrograms.

Files are matched by their filename.

### Audio reconstruction

After running inference from original audio, compare the reconstructed recordings with the originals:

```bash
python -m scripts.calc_metrics --experiment-name vocoder_eval --fake-audio-dir saved/inference/inference --original-audio-dir path/to/original_audio --original-mel-dir saved/inference_mels --ids example1 example2
```

`--original-mel-dir` is optional. If a matching mel file is not provided, the script extracts the mel spectrogram from the original audio.

### Full TTS

After running `synthesize.py`, compare the Tacotron mel spectrograms with the mel spectrograms extracted from the generated audio:

```bash
python -m scripts.calc_metrics --experiment-name tts_eval --fake-audio-dir saved/synthesis/inference --input-mel-dir saved/synthesis_mels --text-dir path/to/custom_dataset/transcriptions --ids example1 example2
```

`mel_l1_vocoder` compares the input mel spectrogram with the mel extracted from the generated audio. To evaluate and log original recordings add `--original-audio-dir path/to/original_audio`.

### Results and logging

- `metrics.csv` contains the metrics for each generated recording; `summary.json` contains counts, means and medians.
- `--ids` selects examples to log to Comet, including available audio, mel spectrograms, text and metrics. It does not limit the dataset used to calculate metrics. IDs that do not match generated audio are skipped.
- Mel L1 is calculated for spectrograms of the same shape. If their lengths differ, the metric is skipped and marked as `different_lengths`. In some cases, an extra frame in the generated mel is removed before comparison.
- Results are saved in `saved/metrics/<experiment-name>/` by default. Use `--output-dir` to change the destination, and `--no-comet` to run without sending results to Comet.

## Credits

This repository is based on a [PyTorch Project Template](https://github.com/Blinorot/pytorch_project_template).

## License

[![License](https://img.shields.io/badge/license-MIT-blue.svg)](/LICENSE)
