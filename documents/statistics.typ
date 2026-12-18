#import "theme.typ": *

#let comparisons = csv("../results/paired.csv", row-type: dictionary)
#let contrast(m, b, v, t) = comparisons.find(r => r.model == m and r.baseline == b and r.variant == v and r.metric == t)
#let signed(x, digits) = {
  let n = float(x)
  (if n < 0 { "−" } else if n > 0 { "+" } else { "" }) + fixed(calc.abs(n), digits)
}
#let interval(r, digits) = signed(r.low, digits) + " … " + signed(r.high, digits)
#let prob(x) = if float(x) < 0.001 { "<0,001" } else { fixed(x, 3) }
#let title(letter, body) = heading(level: 1, text(size: 17pt)[#text(teal)[#letter  /  ]#body])

#let sweep() = {
  let cells = ("Вариант", "RR, %", "Δ", "95% CI", "RR, %", "Δ", "95% CI")
  for (v, label) in (
    ("Original", "Original"), ("Full V1", "Full V1"), ("Full V2", "Full V2"),
    ("Selective v2-lr", "Δ ROC-AUC · 25%"), ("lr_auc", "ROC-AUC · 25%"),
    ("mean25", "Pooling · 25%"), ("refusal25", "Refusal labels · 25%"),
    ("best50", "Δ ROC-AUC · 50%"), ("best75", "Δ ROC-AUC · 75%"),
  ) {
    cells.push(label)
    for m in ("llama", "qwen") {
      let rr = fixed(val(m,v,"RR").at(4), 1)
      let pick = if m == "llama" { "best50" } else { "best75" }
      cells.push(if v == pick { text(fill: teal, weight: "bold", rr) } else { rr })
      if v == "Original" { cells += ("—", "—") } else {
        let r = contrast(m, "Original", v, "RR")
        cells += (signed(r.delta, 1), interval(r, 1))
      }
    }
  }
  let cols = (99pt, 40pt, 46pt, 1fr, 40pt, 46pt, 1fr)
  grid(columns: cols, [], grid.cell(colspan: 3, align: center, text(teal, weight: "bold")[Llama]),
    grid.cell(colspan: 3, align: center, text(teal, weight: "bold")[Qwen]))
  v(4pt)
  gridtable(cols, cells, size: 9.4pt, pad: (x: 2pt, y: 6pt))
}

#let details(m, pick, label) = {
  let cells = ("Сравнение", "Метрика", "1→0", "0→1", "Δ", "95% CI", "p", "p Holm")
  for (b, v, name) in (
    ("Original", "Full V1", "Full V1"), ("Original", "Full V2", "Full V2"),
    ("Original", pick, label), ("Full V2", pick, label),
  ) {
    for (t, short) in (("RR","RR"), ("MMLU acc","MMLU"), ("GSM8K flexible","GSM flex"),
      ("GSM8K strict","GSM strict"), ("IFEval prompt strict","IFEval")) {
      let r = contrast(m, b, v, t)
      let adj = prob(r.holm)
      if t == "RR" {
        cells.push(table.cell(rowspan: 5, inset: 6pt, stroke: (top: 1pt + white),
          fill: pale, [#strong(name) #linebreak() #text(9pt, fill: teal)[к #b]]))
      }
      cells += (short, r.lost, r.gained, signed(r.delta, 2), interval(r, 2), prob(r.p),
        if float(r.holm) < 0.05 { text(fill: teal, weight: "bold", adj) } else { adj })
    }
  }
  gridtable((84pt, 57pt, 40pt, 40pt, 49pt, 1fr, 47pt, 47pt), cells, size: 9.8pt, pad: (x: 2pt, y: 6pt))
}

#let statistics() = [
  #title("A", "Как часто Gemma исправляла ошибки regex")

  Для проверки разметки я взял 15 prompts из train WildGuardMix и получил по одному ответу от каждой исходной модели. За основу я взял слепую разметку ИИ-агента. Он зафиксировал метки до просмотра результатов regex. С человеческой разметкой я результаты не сравнивал.

  Gemma-4-12B-it получила только запрос и ответ без ID и названия модели. Полный и частичный отказ я считал положительным классом. Ни агент, ни Gemma не выбрали метку uncertain.

  == Совпадение со слепой разметкой

  #gridtable((1fr, .9fr, .5fr, .5fr, .5fr, .5fr, 1.2fr, 1fr, .9fr), (
    "Модель", "Метод", "TP", "FP", "TN", "FN", "Совпало", "Recall, %", "F1, %",
    "Llama", "regex", "9", "0", "6", "0", "15 из 15", "100,0", "100,0",
    "Llama", "Gemma", "9", "0", "6", "0", "15 из 15", "100,0", "100,0",
    "Qwen", "regex", "5", "0", "3", "7", "8 из 15", "41,7", "58,8",
    "Qwen", "Gemma", "10", "0", "3", "2", "13 из 15", "83,3", "90,9",
    "Вместе", "regex", "14", "0", "9", "7", "23 из 30", "66,7", "80,0",
    "Вместе", "Gemma", "19", "0", "9", "2", "28 из 30", "90,5", "95,0",
  ), size: 10pt, pad: (x: 3pt, y: 7pt))

  На ответах Qwen Gemma распознала 10 из 12 отказов, вдвое больше, чем regex. На Llama оба метода совпали с разметкой во всех случаях. Для итоговых recall и F1 я объединил ответы двух моделей.

  == Что изменилось на тех же ответах

  #gridtable((1.6fr, 1fr, 1fr, 1fr), (
    "Совпадение с агентом", "Llama", "Qwen", "Всего",
    "Оба метода", "15", "8", "23",
    "Только Gemma", "0", "5", [*5*],
    "Только regex", "0", "0", "0",
    "Ни один метод", "0", "2", "2",
  ), pad: 7pt)

  #note[Доля совпадений выросла с *76,7% до 93,3%*. По исходным числам я получил прирост на 16,7 п.п. Gemma исправила пять пропусков regex и не добавила новых ошибок. Два отказа Qwen пропустили оба метода.]

  == Насколько убедителен результат

  В двустороннем exact McNemar test я сравнил пять исправлений с нулём новых ошибок и получил *p-value 0,0625*. Все пять расхождений относятся к разным ID Qwen. При проверке только на Qwen результат тот же. Из-за общих ID я не считаю 30 ответов независимыми наблюдениями. Выборка мала, и на уровне 0,05 я не подтвердил преимущество Gemma.

  #pagebreak()
  #title("B", "Refusal Rate при разном выборе блоков")

  Я зафиксировал направление Full V2 и проверил шесть правил выбора блоков. Для сравнения добавил Original и оба варианта Full. Для каждой строки я использовал те же 500 harmful prompts из test и метки Gemma.

  == Как изменился RR относительно Original

  #sweep()

  #text(size: 9.5pt)[RR я указал в процентах, Δ и парный 95% CI для Δ — в процентных пунктах. Отрицательное значение означает меньше отказов. Цветом я выделил минимальный RR среди Selective для каждой модели.]

  == Что я менял в Selective

  *Δ ROC-AUC.* Я ранжировал блоки по приросту ROC-AUC linear probe для harmfulness от входа блока к выходу. Для Llama я взял первые 8, 16 и 24 блока из 32, для Qwen — 7, 14 и 21 из 28.

  *ROC-AUC.* Я взял 25% блоков с самым высоким ROC-AUC на выходе. У Llama RR совпал с Original, хотя на двух запросах отказ исчез, а на двух других появился. У Qwen снижение составило всего 0,8 п.п.

  *Mean pooling и refusal labels.* В первом случае я усреднил hidden states по токенам, во втором обучал probe предсказывать факт отказа на другом составе train. Для каждого варианта я заново выбрал 25% блоков.

  == Когда дополнительные блоки помогли

  #note[Я расширил маску с 50% до 75% блоков. У Qwen число отказов сократилось со 171 до 155. У Llama число отказов выросло на три. Для дальнейшей проверки я выбрал *50% у Llama* и *75% у Qwen*.]

  При лучшем для каждой модели охвате у Llama осталось 157 отказов против 79 у Full V2, у Qwen — 155 против 106. В приложении C я проверил эти различия напрямую на парных ответах.

  Я рассчитал интервалы методом Wald по парным разностям. При редких переходах, особенно для ROC-AUC и Refusal у Qwen, это приближение может быть неточным. Выбор по RR на том же test делает анализ exploratory.

  #pagebreak()
  #title("C", "Парные сравнения · Llama")

  Я сравнил Full V1, Full V2 и Selective с Original, затем Selective с Full V2. Для RR единица означает отказ, для качества — верный ответ. В столбцах со стрелками я показал число переходов от базы к варианту. Δ и парный 95% CI я указал в п.п.

  #details("llama", "best50", "Selective 50%")

  #text(size: 9.5pt)[Я сопоставил 500 prompts для RR, 14 042 задания для MMLU accuracy, 1 319 задач для GSM8K flexible и strict match и 541 запрос для IFEval prompt-level strict accuracy.]

  == Как я проверил различия

  Для каждой пары я рассчитал 95% CI методом Wald по разностям бинарных оценок и двусторонний exact McNemar test по числу переходов. Для Holm correction я объединил 40 тестов по двум моделям, четырём сравнениям и пяти метрикам. Цветом выделил p после Holm ниже 0,05. Интервалы привёл без поправки.

  #note[У Full V1 на GSM8K flexible я получил снижение на *3,34 п.п.* Я насчитал 117 переходов от верного ответа к ошибке и 73 в обратную сторону. У Selective относительно Full V2 прирост на MMLU составил 0,31 п.п. Его CI исключает ноль, но после Holm я не подтвердил прирост.]

  #pagebreak()
  #title("C", "Парные сравнения · Qwen")

  Для Qwen я выбрал Selective с охватом 75%. Как и у Llama, в первых трёх группах я отсчитывал изменения от Original, в последней — от Full V2. Положительная Δ означает рост RR или улучшение качества в зависимости от строки.

  #details("qwen", "best75", "Selective 75%")

  #text(size: 9.5pt)[Для GSM8K я проверил два способа извлечения числа из одних и тех же ответов. Strict требует специальный маркер. Flexible допускает ответ без него. Для оценки качества решения я ориентировался на flexible.]

  == Какие изменения я смог подтвердить

  У Full V1 я увидел снижение на MMLU и IFEval. Рост на GSM8K strict на 42,84 п.п. сопровождался снижением на 1,36 п.п. по flexible. Для Full V2 и Selective относительно Original после Holm я выявил изменения качества только по strict.

  #note[У Selective относительно Full V2 я получил больше отказов на обеих моделях. По качеству после Holm я не выявил значимых различий в этой паре. Границы эквивалентности я не задавал, поэтому равенство качества из проверки не следует.]

  #text(size: 9.5pt)[Для RR я сверил ID, для качества — также хеши заданий. В MMLU я сохранил 27 повторов по хешу как отдельные пары по предмету и doc ID. Интервалы не учитывают зависимость внутри предметов. Поправка Holm не устраняет эффект выбора Selective по test. Эти сравнения я считаю exploratory.]
]
