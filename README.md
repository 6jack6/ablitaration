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

Для LOFO по 110 вариантам я использовал [послойные признаки](results/delta.jsonl). В [сводке](results/delta_summary.json) откройте `lofo.macro.overall`. Весовой сигнал [E₁ по Hurtado](https://arxiv.org/abs/2607.01854) соответствует `e1`, D1 — `signed_d2`, D2 — `delta`, D1 + D2 — `signed_d2_delta`. Для неизменённых матриц я задал E₁ равным нулю.

~~~bash
python -m detector.delta_eval
python -m detector.depth
python -m documents.extended_importance
python -m documents.legendre
~~~

В [результатах по глубине](results/depth.json) для D1 + D2 с едиными третями откройте `D1+D2.variants.k3.macro`. Поле `overall` охватывает 110 вариантов, `projections` — 90 ортогонализаций. Для D2 с полиномами Лежандра откройте `D2.variants.leg4.macro`. Доступны графики [важности признаков](documents/figures/extended_importance.svg) и [весов слоёв](documents/figures/legendre.svg).

На CPU по опубликованным признакам можно воспроизвести [анализ границы решения детектора](results/boundary_eda.json) с [графиком по пяти семействам](documents/figures/boundary_eda.svg). Варианты `clip3` и `without_rms_embed` служат для post-hoc диагностики на тех же данных. Независимый test для них не проводился.

~~~bash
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

Для повторного извлечения послойных признаков нужны те же серии и логи `logs/det-bracket-*.log` из шага выше (seed 54018). Скрипт восстанавливает правки BF16, сверяет метки направлений, медианы относительных норм и SHA-256. Для CPU replay хеши должны совпасть с опубликованной выборкой.

~~~bash
python -m detector.delta_extract --root . --device cuda:0 --output runs/delta
cat runs/delta/{llama,qwen,mistral,olmo,granite}.jsonl > runs/delta.jsonl
python -m detector.delta_eval --input runs/delta.jsonl --output runs/delta_summary.json
~~~

## Навигация

[Эксперименты](study/) · [Детектор](detector/) · [Скрипты](scripts/) · [Тесты](tests/) · [Исходники Typst](documents/) · [Результаты](results/)
