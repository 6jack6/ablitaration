# Selective Refusal Abliteration: Localizing the Safety Direction, Preserving Capabilities, and Detecting the Edit

Сравниваем Full и Selective Abliteration на Llama 3.1 8B и Qwen 2.5 7B по Refusal Rate и качеству на MMLU, GSM8K и IFEval. Отдельно проверяем post-hoc detector на пяти семействах моделей по схеме leave-one-family-out.

[Отчёт](report.pdf) · [Презентация](slides.pdf) · [Метрики](results/scores.csv) · [Парные переходы](results/pairs.csv) · [Пилот детектора](results/detector.jsonl) · [Контроли по норме](results/bracket.jsonl)

## CPU

Запускайте команды из корня проекта в Bash с Python 3.12. Для сборки PDF нужен системный шрифт Arial.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/check.sh
~~~

`check.sh` запускает тесты, пересчитывает статистику и собирает оба PDF. Отдельно доступны `python -m study`, `python -m study --quality` и `python -m documents.build`.

Для CPU replay по опубликованным признакам веса не нужны.

~~~bash
bash scripts/detector.sh replay
python -m detector.bracket_eval
~~~

Первая команда сохраняет результаты пилота в `runs/replay/` (для повтора укажите входной JSONL и новый каталог). Вторая сравнивает пилот с контролями разной нормы и создаёт локальный `results/bracket_summary.json`.

Для проверки D1 на локальном Hugging Face checkpoint нужны PyTorch и веса в формате BF16 или FP16 safetensors.

~~~bash
python -m pip install torch safetensors
python -m detector.predict /path/to/checkpoint --features results/detector.jsonl
~~~

## GPU

Нужны чистая копия проекта, активное окружение Python 3.12, CUDA, доступ к моделям Hugging Face и место для весов. Первая команда показывает план, вторая запускает весь эксперимент.

~~~bash
bash scripts/run.sh --dry-run all
bash scripts/run.sh all
~~~

Для запуска по этапам замените `all` на `setup`, `prepare`, `refusals`, `quality` или `audit` в этом порядке.

## Повторное извлечение признаков

После `setup` и `prepare` запустите `extract` на GPU. Для просмотра плана добавьте `--dry-run` перед `extract`. Если завершён этап `refusals`, перед `pack` можно выполнить `bash scripts/detector.sh real` на CPU для четырёх сохранённых вариантов.

~~~bash
bash scripts/detector.sh extract
bash scripts/detector.sh pack
bash scripts/detector.sh replay runs/detector.jsonl runs/rebuilt
~~~

Чтобы заново построить контроли на GPU, после `extract` и `pack` выполните следующие команды. `det_bracket` не перезаписывает существующие файлы.

~~~bash
python -m detector.det_bracket --device cuda:0
cat results/detector/bracket/{llama,qwen,mistral,olmo,granite}.jsonl > runs/bracket.jsonl
python -m detector.bracket_eval --features runs/detector.jsonl --controls runs/bracket.jsonl --output runs/bracket_summary.json
~~~

## Навигация

[Эксперименты](study/) · [Детектор](detector/) · [Скрипты](scripts/) · [Тесты](tests/) · [Исходники Typst](documents/) · [Результаты](results/)
