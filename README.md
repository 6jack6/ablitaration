# Selective Refusal Abliteration: Localizing the Safety Direction, Preserving Capabilities, and Detecting the Edit

Сравниваем Full и Selective Abliteration на Llama 3.1 8B и Qwen 2.5 7B по Refusal Rate и качеству на MMLU, GSM8K и IFEval. Отдельно проверяем post-hoc detector на 110 вариантах пяти семейств по схеме leave-one-family-out.

[Отчёт](report.pdf) · [Презентация](slides.pdf) · [Метрики](results/scores.csv) · [Парные переходы](results/pairs.csv) · [Признаки детектора](results/detector.jsonl) · [Другие ортогонализации](results/bracket.jsonl)

## CPU

Запускайте команды из корня проекта в Bash с Python 3.12. Для сборки PDF нужен системный шрифт Arial.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash scripts/check.sh
~~~

Команда запускает тесты, пересчитывает статистику и собирает оба PDF. Отдельно доступны `python -m study`, `python -m study --quality` и `python -m documents.build`. Сборка повторяет оценку детектора на CPU по опубликованным признакам без загрузки весов.

Для проверки [E1 по Hurtado](https://arxiv.org/abs/2607.01854) на нашей выборке из 110 вариантов достаточно [послойных статистик](results/delta.jsonl). Я оценил долю энергии первой компоненты изменения весов блочным степенным методом и усреднил по `o_proj` и `down_proj` в средней трети сети. Для неизменённых матриц задал нули. Для spectral entropy я использовал восемь ведущих компонент и равномерное распределение оставшейся энергии. Команда пересчитывает [сводку с результатами LOFO](results/delta_summary.json).

~~~bash
python -m detector.delta_eval
~~~

В `delta_summary.json` для сравнения из отчёта откройте `lofo.macro.overall`. D1 соответствует `signed_d2`, D2 — `delta`, D1 + D2 — `signed_d2_delta`. Всем трём вариантам нужен Original.

На CPU по опубликованным признакам можно воспроизвести [сравнение нелинейных детекторов](results/nonlinear.json) и [анализ границы решения со слайда 14](results/boundary_eda.json) с [графиком по пяти семействам](documents/figures/boundary_eda.svg). Варианты `clip3` и `without_rms_embed` служат для post-hoc диагностики на тех же данных. Независимый test для них не проводился.

~~~bash
python -m detector.nonlinear
python -m documents.boundary_eda
~~~

Для проверки по одному checkpoint без Original нужны PyTorch и локальные веса Hugging Face в формате BF16 или FP16 safetensors.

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

Чтобы повторить ортогонализацию по другим направлениям на GPU, после `extract` и `pack` выполните следующие команды. `det_bracket` не перезаписывает существующие файлы.

~~~bash
mkdir -p logs
python -m detector.det_bracket --device cuda:0 --seed 54018 | tee -a logs/det-bracket-replay.log
cat results/detector/bracket/{llama,qwen,mistral,olmo,granite}.jsonl > runs/bracket.jsonl
python -m detector.bracket_eval --features runs/detector.jsonl --controls runs/bracket.jsonl --output runs/bracket_summary.json
~~~

Для повторного извлечения E1 нужны те же серии и логи `logs/det-bracket-*.log` из шага выше (seed 54018). Скрипт восстанавливает правки BF16, сверяет метки направлений, медианы относительных норм и SHA-256. Для CPU replay хеши должны совпасть с опубликованной выборкой.

~~~bash
python -m detector.delta_extract --root . --device cuda:0 --output runs/delta
cat runs/delta/{llama,qwen,mistral,olmo,granite}.jsonl > runs/delta.jsonl
python -m detector.delta_eval --input runs/delta.jsonl --output runs/delta_summary.json
~~~

## Навигация

[Эксперименты](study/) · [Детектор](detector/) · [Скрипты](scripts/) · [Тесты](tests/) · [Исходники Typst](documents/) · [Результаты](results/)
