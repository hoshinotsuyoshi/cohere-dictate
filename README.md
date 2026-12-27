# cohere-dictate

Transcribe microphone recordings and audio files locally on an Apple Silicon Mac with Cohere Transcribe 2.0 Nano.

## Setup

You’ll need an Apple Silicon Mac running macOS 15 or later, the arm64 build of [uv](https://docs.astral.sh/uv/getting-started/installation/), and Git. If Git is missing, install Apple’s Command Line Tools with `xcode-select --install`.

Clone the repository, install Python 3.12 with uv, and sync the locked dependencies.

```sh
git clone https://github.com/hoshinotsuyoshi/cohere-dictate.git
cd cohere-dictate
uv python install 3.12
uv sync --locked
```

`uv sync --locked` uses Git to fetch the pinned version of `mlx-audio`. You’ll need an internet connection for the initial dependency sync and model download.

The [macOS package for sounddevice](https://python-sounddevice.readthedocs.io/en/latest/installation.html) bundles PortAudio for recording. Recording and transcribing WAV, MP3, and FLAC files work out of the box. M4A, AAC, OGG, AIFF, and similar formats require `ffmpeg` and `ffprobe`. With Homebrew, install both with `brew install ffmpeg`.

## Usage

```sh
# Record from the default microphone. Press Enter to stop.
uv run --locked cohere-dictate

# Transcribe an existing file in Japanese
uv run --locked cohere-dictate --audio sample.wav

# Transcribe in English
uv run --locked cohere-dictate --audio sample.wav --language en
```

On your first recording, grant your terminal app microphone access. The command writes the transcript to standard output and deletes the temporary WAV recording on exit.

### Running from any directory

If you use zsh, add this alias to `~/.zshrc`. Replace `/absolute/path/to/cohere-dictate` with the repository’s absolute path, then open a new terminal.

```sh
alias cohere-dictate='uv run --project "/absolute/path/to/cohere-dictate" --locked cohere-dictate'
```

`--project` points uv to the repository. Relative `--audio` paths are resolved from your current directory. Use the built-in macOS command `pbcopy` to copy the transcript to the clipboard.

```sh
cohere-dictate | pbcopy
cohere-dictate --audio sample.wav | pbcopy
```

### Streaming transcription

```sh
uv run --locked cohere-dictate --stream | pbcopy
```

`--stream` works with microphone input. The model loads at startup. Start speaking when you see “Recording. Press Enter to stop.”

The command splits audio after about 0.7 seconds of silence or when a chunk reaches about 15 seconds. It writes finalized text to standard error as you speak. Press Enter to process the remaining audio and write the full transcript to standard output. Add `--offline` to use a model you’ve already downloaded.

### Menu bar hotkey tool

Install the dependencies and run a transcription once to download the model. Then build the menu bar tool from the repository root with `swiftc`, which is included in Apple’s standalone Command Line Tools for Xcode.

```sh
mkdir -p build
swiftc -framework AppKit -framework Carbon swift/cohere-dictate-hotkey.swift -o build/cohere-dictate-hotkey
```

1. Run `./build/cohere-dictate-hotkey` from the repository root. A microphone icon appears in the menu bar. The tool uses `.venv/bin/cohere-dictate` by default. To launch from another directory, use absolute paths for both the tool and the `cohere-dictate` executable.
2. In the app where you want to paste the transcript, press `Ctrl+Option+Space`. On first use, choose “Allow” at the macOS microphone prompt. Start speaking when “Recording…” appears and the start sound plays.
3. Press `Ctrl+Option+Space` again to stop recording. The tool shows “Transcribing…”, then plays a completion sound and displays a short preview for a few seconds. Press `Command+V` in the target app to paste the full transcript.
4. To quit, click the menu bar microphone icon and choose “Quit”.

#### Hold Fn / 🌐 to record

1. Run `./build/cohere-dictate-hotkey --fn-hold` from the repository root. If prompted for Input Monitoring, allow your terminal app or `cohere-dictate-hotkey` in **System Settings → Privacy & Security → Input Monitoring**, then restart the tool.
2. In the target app, hold Fn / 🌐 by itself for about 0.25 seconds. Start speaking after the start sound. Pressing another key cancels the recording.
3. Release Fn / 🌐 to transcribe the recording and copy the transcript to the clipboard. After the completion sound, press `Command+V` to paste.

The menu bar tool runs `cohere-dictate --offline --stop-on-stdin`. The `--stop-on-stdin` option lets the command record with piped standard input and stop when it receives a newline. It writes the transcript to standard output and status messages and errors to standard error.

Run `./build/cohere-dictate-hotkey --stream` to see finalized text in a floating panel while you record. For Fn / 🌐 recording, use `--fn-hold --stream`. The tool copies the full transcript to the clipboard after recording stops.

## Model and offline use

The [mlx-community/cohere-transcribe-2.0-nano-8bit](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit/tree/a672c2ff33b580749bd81473b4526a1a0b021e9f) model is licensed under the Apache License 2.0 and pinned to commit `a672c2ff33b580749bd81473b4526a1a0b021e9f`. Before loading the model for each transcription, the command checks the SHA-256 hashes of cached or newly downloaded files. If a hash differs, it reports the file and both hashes, then exits.

| Model file | SHA-256 |
| --- | --- |
| [`config.json`](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit/blob/a672c2ff33b580749bd81473b4526a1a0b021e9f/config.json) | `1d19bb6e8606415cc7471971fc8dd9fb06793167c2205a926584f1e98a73bc59` |
| [`model.safetensors`](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit/blob/a672c2ff33b580749bd81473b4526a1a0b021e9f/model.safetensors) | `f2f6c7d47702ff49b4b17d94f1876d92e136d6abfd74cc2364ddf0769764790f` |
| [`processor_config.json`](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit/blob/a672c2ff33b580749bd81473b4526a1a0b021e9f/processor_config.json) | `c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773` |
| [`tokenizer.json`](https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit/blob/a672c2ff33b580749bd81473b4526a1a0b021e9f/tokenizer.json) | `e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5` |

To verify a hash yourself, download the file from the pinned revision and compare the SHA-256 output with the table. Replace `config.json` with the file you want to check.

```sh
(
  set -o pipefail
  curl -fsSL "https://huggingface.co/mlx-community/cohere-transcribe-2.0-nano-8bit/resolve/a672c2ff33b580749bd81473b4526a1a0b021e9f/config.json" |
    shasum -a 256
)
```

For an already downloaded file, run `shasum -a 256 /path/to/config.json`.

Both `pyproject.toml` and `uv.lock` pin [`mlx-audio`](https://github.com/Blaizzy/mlx-audio/tree/6e451db9e3816ab96111404d11585641b97b0f5d) to commit `6e451db9e3816ab96111404d11585641b97b0f5d`. `uv.lock` records the resolved Python packages, including indirect dependencies, and their distribution hashes. Both `uv sync --locked` and `uv run --locked` use this lock file.

The first transcription downloads the model from Hugging Face. The command then reuses the cached model and processes audio locally on your Mac. With `cohere-dictate --offline` or `HF_HUB_OFFLINE=1`, the command exits without downloading if the cache is incomplete. To run entirely offline after setup and the first transcription, also pass `--offline` to uv to keep dependency syncing offline.

```sh
uv run --offline --locked cohere-dictate --offline --audio sample.wav
```

## Tests

The tests use Python’s standard-library `unittest`. Run them from the repository root.

```sh
uv run --locked python -m unittest discover -s tests
```

## License

cohere-dictate is licensed under the [MIT License](LICENSE).
