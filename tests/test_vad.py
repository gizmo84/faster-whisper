from faster_whisper import decode_audio
from faster_whisper.vad import get_speech_timestamps


def test_speech_timestamps(jfk_path):
    audio = decode_audio(jfk_path)

    # Reference sample offsets from the original Silero v6 ONNX model.
    assert get_speech_timestamps(
        audio, min_silence_duration_ms=500, speech_pad_ms=200
    ) == [
        {"start": 2432, "end": 39040},
        {"start": 49536, "end": 73856},
        {"start": 83328, "end": 125568},
        {"start": 127872, "end": 176000},
    ]
