"""Распознавание речи моделью GigaAM. Веса при первом запуске скачиваются в ~/.cache/gigaam."""

import tempfile
from pathlib import Path

import gigaam


class GigaAMRecognizer:
    def __init__(self, model_name: str) -> None:
        self.model = gigaam.load_model(model_name)

    def transcribe(self, wav: bytes) -> str:
        # Модель принимает путь. Каталог вместо NamedTemporaryFile: в Windows
        # открытый временный файл нельзя прочитать из ffmpeg.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "audio.wav"
            path.write_bytes(wav)
            result = self.model.transcribe(str(path))
        return result["e2e"].text
