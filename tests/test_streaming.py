import io
import unittest
import wave
from array import array
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from threading import Event, get_ident
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cohere_dictate


SAMPLE_RATE = 1000


def pcm(milliseconds: int, amplitude: int = 0) -> bytes:
    return (array("h", [amplitude]) * milliseconds).tobytes()


class SpeechChunkTests(unittest.TestCase):
    def test_silence_boundary_is_independent_of_callback_sizes(self):
        chunks = cohere_dictate.SpeechChunks(SAMPLE_RATE)
        speech = pcm(200, 1000) + pcm(200) + pcm(200, -1000)
        audio = pcm(100) + speech + pcm(700)
        result = []
        for offset in range(0, len(audio), 74):
            result.extend(chunks.feed(audio[offset : offset + 74]))
        self.assertEqual(result, [speech])
        self.assertEqual(list(chunks.finish()), [])

    def test_maximum_length_splits_continuous_speech_and_preserves_tail(self):
        chunks = cohere_dictate.SpeechChunks(SAMPLE_RATE)
        first = pcm(15000, 1000)
        tail = pcm(137, -1000)
        self.assertEqual(list(chunks.feed(first + tail)), [first])
        self.assertEqual(list(chunks.finish()), [tail])

    def test_silence_never_emits_a_chunk(self):
        chunks = cohere_dictate.SpeechChunks(SAMPLE_RATE)
        self.assertEqual(list(chunks.feed(pcm(20003))), [])
        self.assertEqual(list(chunks.finish()), [])


class StreamTranscriptionTests(unittest.TestCase):
    def test_emits_chunks_during_capture_and_prints_final_text_on_stdout(self):
        progress = Event()
        seen_audio = []
        worker_threads = []
        stdout = io.StringIO()

        class StreamLog(io.StringIO):
            def flush(self):
                if self.getvalue().endswith("[cohere-dictate:chunk] first\n"):
                    progress.set()

        stderr = StreamLog()
        model = MagicMock()
        first = pcm(200, 1000)
        tail = pcm(107, -1000)

        @contextmanager
        def load_model(*, offline):
            worker_threads.append(get_ident())
            yield model

        def generate(path, *, language, transcript_mode):
            self.assertEqual((language, transcript_mode), ("en", "verbatim"))
            worker_threads.append(get_ident())
            with wave.open(str(path), "rb") as recording:
                self.assertEqual(recording.getframerate(), SAMPLE_RATE)
                seen_audio.append(recording.readframes(recording.getnframes()))
            return SimpleNamespace(text=" first " if len(seen_audio) == 1 else "second\nline")

        def capture(sample_rate, consume):
            self.assertEqual(sample_rate, SAMPLE_RATE)
            consume(first + pcm(700))
            self.assertTrue(progress.wait(timeout=5))
            self.assertEqual(stdout.getvalue(), "")
            consume(tail)

        loader = MagicMock(side_effect=load_model)
        model.generate.side_effect = generate
        with (
            patch.object(cohere_dictate, "input_sample_rate", return_value=SAMPLE_RATE),
            patch.object(cohere_dictate, "loaded_model", loader),
            patch.object(cohere_dictate, "capture_audio", side_effect=capture),
            patch("sys.argv", [
                "cohere-dictate", "--stream", "--offline", "--stop-on-stdin", "--language", "en",
            ]),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            self.assertEqual(cohere_dictate.main(), 0, stderr.getvalue())
        loader.assert_called_once_with(offline=True)
        self.assertEqual(seen_audio, [first, tail])
        self.assertEqual(len(set(worker_threads)), 1)
        self.assertNotEqual(worker_threads[0], get_ident())
        self.assertEqual(stdout.getvalue(), "first second\nline\n")
        self.assertEqual(
            stderr.getvalue(),
            "[cohere-dictate:chunk] first\n[cohere-dictate:chunk] second line\n",
        )

    def test_cancelling_discards_pending_speech(self):
        model = MagicMock()
        def capture(sample_rate, consume):
            consume(pcm(200, 1000))
            raise RuntimeError("stdin closed")

        with (
            patch.object(cohere_dictate, "input_sample_rate", return_value=SAMPLE_RATE),
            patch.object(cohere_dictate, "loaded_model", return_value=nullcontext(model)),
            patch.object(cohere_dictate, "capture_audio", side_effect=capture),
        ):
            with self.assertRaisesRegex(RuntimeError, "stdin closed"):
                cohere_dictate.stream_transcribe("ja")
        model.generate.assert_not_called()
