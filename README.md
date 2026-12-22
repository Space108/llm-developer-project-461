# Голосовой ассистент стоматологии

[![hexlet-check](https://github.com/Space108/llm-developer-project-461/actions/workflows/hexlet-check.yml/badge.svg)](https://github.com/Space108/llm-developer-project-461/actions)

Соберите голосового ассистента стоматологической клиники на локальных моделях. Он распознаёт речь пациента, отвечает на типовые вопросы готовыми заготовками, остальное отдаёт малой LLM и озвучивает ответ. Запись к врачу, перенос и отмену ассистент выполняет в фоне и подтверждает голосом, прежде чем менять расписание.

Учебный проект Хекслета: https://ru.hexlet.io/programs/llm-developer
Как это должно работать: https://files.hexlet.app/a/vy1cwb

## Стек

- Python 3.14, `uv`, FastAPI: ассистент на `:8000`, мок клиники на `:8100`, демо-страница на `:8300`
- Распознавание: GigaAM (`v4_rnnt`) локально; в автопроверке - провайдер `fixture` с готовыми расшифровками
- LLM и эмбеддинги: Ollama, модели `qwen3:1.7b` и `qwen3-embedding:0.6b`
- Синтез речи: Piper локально, опционально онлайн-голос Edge TTS (см. раздел ниже)

## Установка

Нужен `ffmpeg` в PATH. Дальше:

```bash
git clone https://github.com/Space108/llm-developer-project-461.git
cd llm-developer-project-461
make setup       # зависимости в .venv на Python 3.14
make install-asr # GigaAM и torch, нужны для живого распознавания
make models      # голос Piper в models/ и модели Ollama
cp .env.example .env
```

Дату `CLINIC_TODAY=2026-12-01` в `.env` не меняйте: на неё рассчитаны smoke-проверки и сценарии. Настоящий `.env` и скачанные модели в репозиторий не попадают, они в gitignore.

## Использование

Поднимите три процесса (каждый в своём терминале):

```bash
make stand  # мок клиники: http://127.0.0.1:8100
make api    # голосовой ассистент: http://127.0.0.1:8000
make demo   # страница с микрофоном: http://127.0.0.1:8300
```

Откройте `http://127.0.0.1:8300`, нажмите микрофон и скажите, например: «Запишите меня к доктору Смирновой на 5 декабря в 14:30». Ассистент сразу ответит «Сейчас проверю расписание.», а предложение запишется фоновым сообщением. Скажите «Да, записывайте» - запись появится в моке клиники.

## Проверки

```bash
make lint
make test
make wer        # качество распознавания на своих записях (нужен живой GigaAM)
make threshold  # подбор порога близости заготовок
```

Smoke-прогон требует поднятые мок и ассистента с провайдером `fixture`:

```bash
ASR_PROVIDER=fixture ASR_FIXTURES=tests/fixtures/transcripts.json TTS_PROVIDER=piper make api
make smoke
```

Сценарии приёмки гоняются на живом распознавании:

```bash
make api        # без ASR_PROVIDER=fixture, живой GigaAM из .env
make scenarios
```

Цифры приёмки на своём железе (доля заготовок, задержки по этапам, токены LLM и полный вывод `make scenarios`) лежат в [docs/acceptance.md](docs/acceptance.md).

---

<details>
<summary>Автоматические тесты Хекслета</summary>

Тесты запускаются на каждый коммит. За запуск отвечает файл `.github/workflows/hexlet-check.yml` — не удаляйте и не переименовывайте ни его, ни репозиторий.

</details>

## Голос ассистента: Piper или Edge TTS

По умолчанию (`TTS_PROVIDER=piper`) синтез речи локальный, голос Piper из `models/`.
Так работает автопроверка Хекслета: офлайн, без внешних сервисов, ответ всегда WAV.

Живой человек при проверке может включить бесплатный онлайн-голос Microsoft Edge TTS
(женский `ru-RU-SvetlanaNeural`, звучит заметно естественнее Piper). Для этого нужны
интернет и `ffmpeg` в PATH, а потом в `.env`:

```bash
TTS_PROVIDER=edge
EDGE_VOICE=ru-RU-SvetlanaNeural
make api
```

Аудио Edge приходит в MP3, ассистент сам конвертирует его в WAV через `ffmpeg`.
Если `TTS_PROVIDER` не задан или равен `piper`, поведение не меняется.

## О Хекслете

[Хекслет](https://ru.hexlet.io/) — школа программирования: авторские программы обучения с практикой, поддержкой наставников и реальными проектами, которые остаются в резюме. Этот репозиторий — один из таких проектов.
