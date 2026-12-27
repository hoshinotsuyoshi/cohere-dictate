"""Transcribe microphone recordings and audio files locally."""

import argparse
import hashlib
import sys
import tempfile
import wave
from array import array
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import SimpleQueue
from threading import Event

MODEL_ID = "mlx-community/cohere-transcribe-2.0-nano-8bit"
MODEL_REVISION = "a672c2ff33b580749bd81473b4526a1a0b021e9f"
MODEL_FILE_SHA256 = {
    "config.json": "1d19bb6e8606415cc7471971fc8dd9fb06793167c2205a926584f1e98a73bc59",
    "model.safetensors": "f2f6c7d47702ff49b4b17d94f1876d92e136d6abfd74cc2364ddf0769764790f",
    "processor_config.json": "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
    "tokenizer.json": "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
}
MODEL_FILES = tuple(MODEL_FILE_SHA256)
STREAM_PREFIX = "[cohere-dictate:chunk] "


def verify_model_files(directory: Path) -> None:
    for name, expected in MODEL_FILE_SHA256.items():
        path = directory / name
        with path.open("rb") as model_file:
            actual = hashlib.file_digest(model_file, "sha256").hexdigest()
        if actual != expected:
            raise RuntimeError(
                f"Model SHA-256 mismatch: {path} "
                f"(expected: {expected}, actual: {actual})"
            )


def model_path(*, offline: bool = False) -> Path:
    from huggingface_hub import constants, snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        cached = Path(
            snapshot_download(
                MODEL_ID,
                revision=MODEL_REVISION,
                allow_patterns=MODEL_FILES,
                local_files_only=True,
            )
        )
    except LocalEntryNotFoundError:
        cached = None
    # A snapshot directory can exist after an interrupted download.
    if cached is not None and all((cached / name).is_file() for name in MODEL_FILES):
        verify_model_files(cached)
        return cached

    if offline or constants.HF_HUB_OFFLINE:
        raise RuntimeError("The model cache is incomplete for the pinned revision. Run once with network access.")

    print("Downloading the pinned model…", file=sys.stderr, flush=True)
    downloaded = Path(
        snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=MODEL_FILES)
    )
    if not all((downloaded / name).is_file() for name in MODEL_FILES):
        raise RuntimeError("The model cache is incomplete. Try again with network access.")
    verify_model_files(downloaded)
    return downloaded


def input_sample_rate() -> int:
    import sounddevice as sd

    return int(sd.query_devices(kind="input")["default_samplerate"])


def capture_audio(sample_rate: int, on_audio: Callable[[bytes], None]) -> None:
    import sounddevice as sd

    stream_status = sd.CallbackFlags()
    received_audio = False

    def collect(indata, frames, time, status):
        nonlocal received_audio, stream_status
        stream_status |= status
        received_audio = True
        on_audio(bytes(indata))

    stream = sd.RawInputStream(
        samplerate=sample_rate, channels=1, dtype="int16", callback=collect
    )
    try:
        stream.start()
        print("Recording. Press Enter to stop.", file=sys.stderr, flush=True)
        input()
    except EOFError:
        raise RuntimeError("Standard input closed before recording could be stopped.") from None
    finally:
        # Closing an active stream discards pending buffers without a graceful stop.
        stream.close()

    print("Recording stopped. Transcribing…", file=sys.stderr, flush=True)
    if stream_status:
        print(f"Recording warning: {stream_status}", file=sys.stderr)
    if not received_audio:
        raise RuntimeError("No audio was recorded.")


def write_audio(path: Path, pcm: bytes, sample_rate: int) -> None:
    with wave.open(str(path), "wb") as recording:
        recording.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        recording.writeframes(pcm)


def record_audio(path: Path) -> None:
    chunks: list[bytes] = []
    sample_rate = input_sample_rate()
    capture_audio(sample_rate, chunks.append)
    write_audio(path, b"".join(chunks), sample_rate)


@contextmanager
def loaded_model(*, offline: bool):
    local_model = model_path(offline=offline)
    from mlx_audio.stt.utils import load

    # MLX Audio can load extra weight files from the directory it receives.
    with tempfile.TemporaryDirectory(prefix="cohere-dictate-model-") as directory:
        model_directory = Path(directory)
        for name in MODEL_FILES:
            (model_directory / name).symlink_to((local_model / name).resolve(strict=True))
        yield load(model_directory, strict=True)


def generate_text(model, audio_path: Path, language: str) -> str:
    return model.generate(audio_path, language=language, transcript_mode="verbatim").text.strip()


def transcribe(audio_path: Path, language: str, *, offline: bool = False) -> str:
    with loaded_model(offline=offline) as model:
        return generate_text(model, audio_path, language)


class SpeechChunks:
    """Split mono 16-bit PCM by voice energy, independently of callback sizes."""

    def __init__(self, sample_rate: int):
        self.frame_bytes = max(1, round(sample_rate * 0.02)) * 2
        self.silence_bytes = round(sample_rate * 0.7) * 2
        self.max_bytes = (sample_rate * 15 * 2 // self.frame_bytes) * self.frame_bytes
        self.pending = b""
        self.chunk = bytearray()
        self.last_voice_end = 0

    def feed(self, pcm: bytes) -> Iterator[bytes]:
        pcm = self.pending + pcm
        frame_end = len(pcm) // self.frame_bytes * self.frame_bytes
        self.pending = pcm[frame_end:]
        for offset in range(0, frame_end, self.frame_bytes):
            chunk = self._consume(pcm[offset : offset + self.frame_bytes])
            if chunk:
                yield chunk

    def finish(self) -> Iterator[bytes]:
        if self.pending:
            chunk = self._consume(self.pending)
            self.pending = b""
            if chunk:
                yield chunk
        if self.chunk:
            yield self._take_chunk()

    def _consume(self, frame: bytes) -> bytes | None:
        samples = array("h", frame)
        voiced = sum(sample * sample for sample in samples) >= 150**2 * len(samples)
        if not voiced and not self.chunk:
            return None
        self.chunk.extend(frame)
        if voiced:
            self.last_voice_end = len(self.chunk)
        if len(self.chunk) - self.last_voice_end >= self.silence_bytes or len(self.chunk) >= self.max_bytes:
            return self._take_chunk()
        return None

    def _take_chunk(self) -> bytes:
        chunk = bytes(self.chunk[: self.last_voice_end])
        self.chunk.clear()
        self.last_voice_end = 0
        return chunk


def recorded_chunks(
    audio: SimpleQueue[bytes | None], cancelled: Event, sample_rate: int
) -> Iterator[bytes]:
    segmenter = SpeechChunks(sample_rate)
    while not cancelled.is_set():
        pcm = audio.get()
        if pcm is None:
            if not cancelled.is_set():
                yield from segmenter.finish()
            return
        yield from segmenter.feed(pcm)


def transcribe_chunks(
    model, chunks: Iterator[bytes], audio_path: Path, sample_rate: int, language: str, cancelled: Event
) -> str:
    parts: list[str] = []
    for chunk in chunks:
        if cancelled.is_set():
            break
        write_audio(audio_path, chunk, sample_rate)
        text = generate_text(model, audio_path, language)
        if text and not cancelled.is_set():
            parts.append(text)
            print(STREAM_PREFIX + " ".join(text.splitlines()), file=sys.stderr, flush=True)
    separator = "" if language in ("ja", "zh") else " "
    return separator.join(parts)


def stream_transcribe(language: str, *, offline: bool = False) -> str:
    sample_rate = input_sample_rate()
    audio: SimpleQueue[bytes | None] = SimpleQueue()
    cancelled = Event()
    with ExitStack() as files, ThreadPoolExecutor(max_workers=1) as worker:
        directory = files.enter_context(tempfile.TemporaryDirectory(prefix="cohere-dictate-stream-"))
        # Keep model loading and all generation on the same worker thread.
        model = worker.submit(files.enter_context, loaded_model(offline=offline)).result()
        result = worker.submit(
            transcribe_chunks, model, recorded_chunks(audio, cancelled, sample_rate),
            Path(directory) / "chunk.wav", sample_rate, language, cancelled,
        )
        try:
            capture_audio(sample_rate, audio.put)
        except BaseException:
            cancelled.set()
            raise
        finally:
            audio.put(None)
        return result.result()


def main() -> int:
    parser = argparse.ArgumentParser(description="Transcribe audio locally on your Mac.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--audio", type=Path, help="Transcribe an existing audio file.")
    source.add_argument(
        "--stop-on-stdin", action="store_true", help="Record even when standard input is a pipe, and stop after reading one line."
    )
    parser.add_argument("--language", default="ja", help="Language code for the audio (default: ja).")
    parser.add_argument("--offline", action="store_true", help="Use the cached model without downloading it.")
    parser.add_argument("--stream", action="store_true", help="Show the transcript while recording.")
    args = parser.parse_args()

    if args.audio is not None and not args.audio.is_file():
        parser.error(f"Audio file not found: {args.audio}")
    if args.stream and args.audio is not None:
        parser.error("--stream is only available for microphone recording.")
    if args.audio is None and not args.stop_on_stdin and not sys.stdin.isatty():
        parser.error("Record from a terminal or use --stop-on-stdin. Use --audio to transcribe a file.")

    try:
        if args.stream:
            transcript = stream_transcribe(args.language, offline=args.offline)
        elif args.audio is None:
            with tempfile.TemporaryDirectory(prefix="cohere-dictate-") as directory:
                audio_path = Path(directory) / "recording.wav"
                record_audio(audio_path)
                transcript = transcribe(audio_path, args.language, offline=args.offline)
        else:
            transcript = transcribe(args.audio, args.language, offline=args.offline)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"cohere-dictate: {error}", file=sys.stderr)
        return 1

    print(transcript)
    return 0
