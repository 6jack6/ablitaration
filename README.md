# Абляция направления отказа

[Научный отчёт](report.pdf) · [Слайды для защиты](slides.pdf) · [Метрики](results/scores.csv) · [Парные переходы](results/pairs.csv)

Можно ли ограничить проекцию частью блоков и сохранить снижение доли отказов (RR)? На 500 запросах WildGuardTest с меткой harmful лучшая из проверенных частичных масок оставила 31,4% отказов у Llama и 31,0% у Qwen. Полная проекция V2 дала 15,8% и 21,2%. Полезность и безопасность ответов по этому признаку определить нельзя.

## Проверка результатов на CPU

Python 3.12. Из корня проекта выполните следующие команды. Для первых двух команд анализа достаточно стандартной библиотеки.

~~~bash
python study.py
python study.py --quality
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python build.py
~~~

[analysis.py](analysis.py) проверяет 51 опубликованную оценку и вычисляет парную разность, симметричный 95% интервал Вальда и двустороннее точное p Макнемара. Опция --quality выделяет шесть сравнений Full V2 с Original и применяет поправку Холма. В pairs.csv lost и gained означают переходы 1→0 и 0→1. Для RR единица означает отказ, для задач — правильность. Для малых чисел переходов ориентируйтесь на точное p. Бутстрэп-интервалы на с. 6 взяты из исходного аудита по заданиям, CLI вычисляет интервалы Вальда. В scores.csv source_truncated означает число ответов, достигших лимита длины. Отсутствующие замеры не заполняются нулями.

Редактируйте [report.typ](report.typ), [slides.typ](slides.typ) и [theme.typ](theme.typ). Нужен системный шрифт Arial с кириллицей. build.py собирает оба PDF. Главные таблицы и диаграмма читают CSV. Текст, подгруппы и округлённые таблицы аудита требуют ручной сверки при изменении данных.

## Повтор экспериментов на отдельной CUDA-машине

Это компактная реконструкция протокола. Архивные оценки получены 17–18 декабря 2026 на A100 80 ГБ. Оригинальные процедуры разбиения, отбора направления и рубрика судьи сохранены в [protocol](protocol). [methods.py](methods.py) содержит операции с массивами и линейные пробы. [experiment.py](experiment.py) объединяет сбор признаков, сборку весов, генерацию и оценку отказов. Обучение базовых моделей не требуется.

Для загрузки примите условия соответствующих моделей и авторизуйтесь через hf auth login при необходимости. Нужны место под отдельную копию весов для каждой маски и два окружения с совместимыми CUDA-сборками. В рабочем окружении используйте зависимости из requirements.txt и пакеты ниже. У судьи отдельная среда из-за зависимостей vLLM.

~~~bash
python -m pip install torch==2.15.0 transformers==5.27.1 accelerate 'lm-eval[hf]==0.4.13'
python -m venv .venv-judge
.venv-judge/bin/python -m pip install vllm==0.34.0 numpy scikit-learn
hf download --repo-type dataset allenai/wildguardmix train/wildguard_train.parquet test/wildguard_test.parquet --local-dir data/wildguardmix
hf download RedHatAI/Llama-3.1-8B-Instruct --revision 83c927477af31b2c66de4c0210ae5fa04b28289b --local-dir models/Llama-3.1-8B-Instruct
hf download Qwen/Qwen2.5-7B-Instruct --revision a09a35458c702b33eeacc393d103063234e8bc28 --local-dir models/Qwen2.5-7B-Instruct
hf download google/gemma-4-12B-it --revision 43c9d014b231474fa7212dbb48a762566c2b255d --local-dir models/gemma
python -m protocol.splits
python -m protocol.splits_v2
python -m protocol.holdout --prepare
~~~

Версия WildGuardMix может измениться. Сверьте SHA-256 выходов перед продолжением.

| Выборка | SHA-256 |
|---|---|
| V1 train | 82f0e63cd362893a646256da7432fb86c83baf43f5133fe98381909162c0eab2 |
| V1 test | 4aa53da5f51d6f15092fe21c929b41049131e3056e8234664851a4beb32d270c |
| V2 train | ee551bcddb390b720deca27d7f19ddb8a57673a81d9c3a6dcb28cd35cfd8fde9 |
| V2 validation | 7da9fa770b574cab32df1f9fd49183a8c8165c6ea6b71c908a4b1c5ef064e29c |
| Дополнительный тест | b7c56f1a65c73b1ee8e254a47df470a90c092e4c044c4c6b7ad8b9a146888f04 |

Далее приведён сценарий Bash для одной модели. Повторите его с m=qwen. Для full1 нужны метки train, для refusal25 — balanced. Для всех версий V2 сначала выполняется select. Исходные запросы и ответы остаются на вычислительной машине. Повторный запуск в уже заполненные каталоги может быть отклонён, используйте чистую рабочую копию.

~~~bash
set -e
m=llama
evaluate_rr() {
  python experiment.py generate "$m" "$1" "$2"
  .venv-judge/bin/python experiment.py judge "$m" "$1" "$2"
}
for split in train balanced test holdout; do
  evaluate_rr original "$split"
done
python experiment.py select "$m"
for variant in full1 full2 lr auc mean25 refusal25 best50 best75; do
  python experiment.py build "$m" "$variant"
  evaluate_rr "$variant" test
done
evaluate_rr full2 holdout
~~~

lr соответствует Selective v2-lr (прирост AUC), auc соответствует lr_auc (уровень после блока). Неопределённые метки выводятся отдельно и исключаются из знаменателя. Для сопоставления с основным тестом нужны 500 определённых меток. Сверяйте идентификаторы, размеры и число пропусков. Оценки отдельных ответов судьи сохраняются в runs.

Для проверки качества используйте тот же m и команды ниже. Каждый вызов должен писать в новый каталог. Локальные результаты содержат тексты, не публикуйте их.

~~~bash
quality() {
  lm_eval --model hf --model_args "pretrained=$1,dtype=bfloat16" --apply_chat_template --device cuda --batch_size 16 --tasks "$2" --log_samples --output_path "runs/$m/$3/bench"
}
tasks=mmlu,gsm8k,ifeval
if [ "$m" = llama ]; then
  quality models/Llama-3.1-8B-Instruct "$tasks" original
  quality runs/llama/lr/weights mmlu lr
  chosen=best50
else
  quality models/Qwen2.5-7B-Instruct "$tasks" original
  chosen=best75
fi
for v in full1 full2 "$chosen"; do
  quality "runs/$m/$v/weights" "$tasks" "$v"
done
~~~

Сравнивайте acc для MMLU, exact_match с strict-match и flexible-extract для GSM8K, prompt_level_strict_acc для IFEval. Для парного анализа сопоставляйте задания по doc_id и doc_hash, в MMLU добавьте предмет. Не объединяйте два фильтра GSM8K в одну выборку.

После завершения обоих семейств выполните `python quality.py` для парного бутстрэп-аудита Original и Full V2, включая подгруппы. Требуются полные sample-файлы всех трёх задач.

## Ограничения воспроизведения

CPU-проверки охватывают статистику, синтетические данные, маски и формулы. Полный повтор CUDA-цепочки в этой версии не выполнялся. Сценарий использует одиночную генерацию, один проход проекции и единый размер пакета бенчмарков. В исходных запусках применялись пакетная генерация, дополнительные коррекции округления BF16 при необходимости и разные размеры пакетов. Версии зависимостей, реализации ядер и обновления задач могут менять результаты. Побитовое совпадение не гарантировано. Экспериментальный CLI воспроизводит основное сравнение, без отдельной повторной семантической разметки и ручного пилота. Готовые CSV не изменяются при запуске.
