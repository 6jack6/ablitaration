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

`check.sh` запускает тесты, пересчитывает статистику и собирает оба PDF. Отдельно доступны `python -m study`, `python -m study --quality` и `python -m documents.build`.

Для CPU replay по опубликованным признакам веса не нужны.

~~~bash
python -m detector.bracket_eval
python -m detector.normalization
python -m detector.feature_ablation
~~~

В локальном `results/bracket_summary.json` используйте разделы `bracket.lofo` и `bracket.strict` для 110 вариантов. Вторая команда выводит сравнение нормализаций и метрики D3 (D1 + D2) в `lofo.macro.d3_standard` и `strict.macro.d3_standard`. Третья команда сравнивает Logistic Regression при исключении отдельных признаков и добавлении производных. Для исходной серии доступен `bash scripts/detector.sh replay` с выводом в `runs/replay/`.

Сборка PDF читает готовые [метрики градиентного бустинга](results/boosting.json), [сравнение с Original](results/paired_features.json) и [сравнение числа деревьев](results/tree_counts.json). Для пересчёта на CPU выполните команды в том же окружении.

~~~bash
python -m detector.boosting
python -m detector.paired_features
python -m detector.tree_counts
~~~

Экспериментальный CPU replay дополняет отчёт [признаками тех же 110 вариантов](results/fast_features.jsonl). [Расчёт признаков](detector/fast_stats.py) использует [срез embedding по первым 8192 token IDs](detector/fast_extract.py). У Full и Selective одной серии внутри семейства этот срез одинаков. SHA-256 взят из исходных записей для сопоставления вариантов.

В [`nested_pick`](detector/fast_eval.py) алгоритм выбирает группу признаков по ROC-AUC и порог Logistic Regression по balanced accuracy на внутренних разбиениях train по семействам. В [сводке LOFO и strict](results/fast_summary.json) отдельно приведены [четыре historical-примера](results/fast_real.jsonl) — две зависимые пары только положительного класса.

~~~bash
python -m detector.fast_eval --extra results/fast_features.jsonl --real results/fast_real.jsonl --output /tmp/fast_eval.json
~~~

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

Чтобы повторить ортогонализацию по другим направлениям на GPU, после `extract` и `pack` выполните следующие команды. `det_bracket` не перезаписывает существующие файлы.

~~~bash
python -m detector.det_bracket --device cuda:0
cat results/detector/bracket/{llama,qwen,mistral,olmo,granite}.jsonl > runs/bracket.jsonl
python -m detector.bracket_eval --features runs/detector.jsonl --controls runs/bracket.jsonl --output runs/bracket_summary.json
~~~

## Навигация

[Эксперименты](study/) · [Детектор](detector/) · [Скрипты](scripts/) · [Тесты](tests/) · [Исходники Typst](documents/) · [Результаты](results/)
