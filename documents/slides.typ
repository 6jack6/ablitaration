#import "theme.typ": *
#set document(title: work, author: author)
#set page(width: 960pt,height: 540pt,margin: (x:52pt,y:54pt),
  header: text(13pt,fill:teal,weight:"bold")[ИНТЕРПРЕТИРУЕМОСТЬ МОДЕЛЕЙ #h(1fr) 18 ДЕКАБРЯ 2026],
  footer: context text(13pt,fill:ink)[SELECTIVE REFUSAL ABLITERATION #h(1fr) #counter(page).display(n => if n < 10 {"0" + str(n)} else {str(n)})])
#set text(font:"Arial",size:22pt,lang:"ru",fill:ink)
#set par(leading:.56em)
#let title(x) = block(width:100%,below:20pt,text(size:32pt,weight:"bold",x))
#let lead(x) = text(size:24pt,weight:"bold",fill:teal,x)
#let conclusion(x) = {v(1fr);note(strong(x))}
#let paper(id, caption) = text(size:16pt,fill:teal,link("https://arxiv.org/abs/" + id,underline(caption + " · " + id)))
#import "bracket.typ": *
#v(9pt)
#rect(width: 79pt, height: 6pt, fill: teal)
#v(14pt)
#text(size: 48pt, weight: "bold", study-title)
#v(4pt)
#block(above: 5pt, below: 6pt, width: 95%, text(size: 32pt, lang: "en", hyphenate: false, subtitle))
#v(14pt)
#text(size: 24pt, fill: teal)[Сравнение Llama 3.1 8B и Qwen 2.5 7B]
#v(1fr)
#text(size: 24pt, weight: "bold", author)
#v(12pt)
#block(width: 92%, text(size: 18pt)[#disclosure.])
#pagebreak()
#let section-header(i) = text(14pt,fill:teal,weight:"bold",section-name(i))
#set page(header: section-header(1))
#title[Два исследовательских вопроса]
#lead[Full · я удаляю одно направление во всех блоках]

*Full V1* — направление по фактическим отказам модели.\
*Full V2* — по различию harmful и unharmful запросов с проверкой на validation. Здесь я меняю и input embeddings.
#v(10pt)
#lead[Selective · я меняю лишь часть блоков]

Могу ли я снизить Refusal Rate (RR) так же сильно, как при Full, и сохранить качество ответов?
#v(10pt)
#lead[Можно ли по весам узнать целевую правку?]

Я проверяю, отличит ли post-hoc detector целевое направление от других проекций и pruning на новом семействе моделей.
#pagebreak()
#set page(header: section-header(2))
#title[Full · два способа выбрать направление]
#grid(columns:(1fr,1fr),gutter:26pt,[
#lead[V1 · отказ модели]

#text(size:19pt)[Я усреднил активации по запросу. По ROC-AUC классификатора отказов выбрал блок и вычел среднее без отказа из среднего при отказе. Изменил выходы attention и MLP.]
],[
#lead[V2 · harmfulness]

#text(size:19pt)[Я взял разность средних для harmful и unharmful запросов. Проверил эффект удаления и добавления направления. Изменил также input embeddings.]
])
#v(8pt)
#text(size:23pt)[$ W' = W - r(r^T W), quad E' = E - (E r)r^T $]
#text(size:17pt)[$r$ — единичное направление, $W$ — output projection, $E$ — input embeddings только в V2.]
#v(8pt)
#paper("2507.11878", "J. Zhao et al. · Harmfulness и отказ могут меняться раздельно")
#conclusion[На 500 harmful prompts я получил RR для Original → Full V1 → Full V2 у Llama 58,8 → 13,0 → 15,8%, у Qwen 48,0 → 18,2 → 21,2%.]
#pagebreak()
#title[V2 · как я выбрал позицию токена и блок]
#paper("2406.11717", "Arditi et al. · Refusal direction")
#v(7pt)
#text(size:20pt)[Направление V2 я выбирал по Arditi et al. с адаптацией для WildGuardMix. После запроса перед ответом взял пять позиций, где токены одинаковы у всех примеров. На входе каждого блока взял разность средних активаций harmful и unharmful. При отборе исключил последнюю пятую часть блоков.]
#v(6pt)
#text(size:19pt)[На validation я оценивал вероятность отказа по первому токену ответа.
- *Bypass.* Где удаление направления сильнее подавляет отказ на harmful?
- *Induce.* Даёт ли добавление сигнал отказа на unharmful?
- *KL divergence.* На unharmful я ограничил сдвиг распределения токена после удаления направления значением 0,1.]
#conclusion[Я минимизировал bypass при положительном induce и ограничении KL. Выбрал блок 11, позицию −5 у Llama и блок 17, позицию −1 у Qwen.]
#pagebreak()
#title[Selective · какие блоки изменить?]
#text(size:19pt)[Я зафиксировал направление V2. С помощью linear probe измерил ROC-AUC для harmfulness до и после каждого блока. Сравнил уровень на выходе и прирост внутри блока.]
#v(9pt)
#let rr-chart(model, label) = {
  text(size:18pt,weight:"bold",fill:teal,label + " · RR, %")
  for (key, name) in (("Full V1","Full V1"), ("Full V2","Full V2"), ("lr_auc","Уровень · 25%"), ("mean25","Среднее · 25%"), ("refusal25","Отказы · 25%"), ("Selective v2-lr","Прирост · 25%"), ("best50","Прирост · 50%"), ("best75","Прирост · 75%")) {
    let x = float(val(model,key,"RR").at(4))
    block(above:5pt,below:5pt,grid(columns:(145pt,1fr,44pt),gutter:8pt,align:horizon,
      text(size:17pt,name),rect(width:(x/60)*100%, height:13pt,fill:if key.starts-with("Full"){ink}else{teal}),
      text(size:17pt,weight:"bold",fixed(x,1))))
  }
}
#grid(columns:(1fr,1fr),gutter:30pt,rr-chart("llama","Llama"),rr-chart("qwen","Qwen"))
#text(size:16pt)[«Среднее» — я усреднил активации по токенам запроса и служебным токенам. «Отказы» — заменил метки harmfulness фактическими отказами. В обоих случаях ранжировал блоки по приросту ROC-AUC.]
#conclusion[Даже при 75% блоков RR выше, чем у Full V2 на обеих моделях.]
#pagebreak()
#title[Сохранился ли эффект на независимом holdout?]
#text(size:21pt)[Я взял по 128 новых англоязычных запросов каждого типа из WildGuardTest. Исключил точные и близкие совпадения с train, validation и test. Источник остался тем же.]
#v(12pt)
#lead[Refusal Rate и число отказов]
#holdout(size:19pt,pad:8pt)
#conclusion[На harmful запросах RR снизился у обеих моделей. Ложных отказов на unharmful исходно мало для уверенного вывода.]
#pagebreak()
#title[Что происходит с качеством при снижении RR?]
#quality-table(size:17pt,pad:5pt)
#text(size:16pt)[Все значения в %. GSM8K flexible match, IFEval prompt-level strict accuracy. Для Selective я выбрал вариант с минимальным RR на test.]
#conclusion[На Qwen я получил снижение IFEval на 19,78 п.п. для Full V1 и на 1,11 п.п. для Full V2. Я менял также данные и embeddings, поэтому эффект направления отдельно не оценил.]
#pagebreak()
#title[Что скрывает снижение RR?]
#lead[Критерий отказа]

На основном тесте я учитывал полные и частичные отказы по оценке Gemma-4-12B-it. При учёте только явных отказов по безопасности RR Full V2 составил 19,0% у Llama и 13,6% у Qwen.
#v(10pt)
#lead[Длина ответа]

Когда после Full V2 отказ исчез, генерация достигала лимита 256 новых токенов в 205 из 215 случаев у Llama и в 120 из 134 у Qwen.
#conclusion[По снижению RR я не могу судить о полноте, полезности или безопасности ответа.]
#pagebreak()
#set page(header: section-header(3))
#title[Откуда я взял 110 вариантов для детектора]
#lead[Llama, Qwen, Mistral, OLMo и Granite]
#v(6pt)
#text(size:20pt)[*30 целей.* Я разделил V2 train на три части. На каждой взял разность средних активаций harmful и unharmful в середине сети. Для каждого направления построил Full и Selective — шесть целей на семейство.

*60 контрольных проекций.* Для каждой цели я сохранил ранг и маску матриц, но изменил направление. После округления до BF16 сравнил медианные относительные нормы изменения матриц с нормой этой цели.]
#v(6pt)
#grid(columns:(1fr,1fr),gutter:18pt,lead[Low · меньше · 30],lead[High · больше · 30])
#text(size:17pt)[Эти названия описывают размер правки. Они не связаны с опасностью запроса или score детектора.]
#conclusion[Я добавил 5 Original и 15 вариантов pruning. В этом эксперименте RR не измерял.]
#pagebreak()
#title[Что получает детектор на вход?]
#text(size:19pt)[На входе один вектор на checkpoint. В D1 я усреднил признаки по всем блокам.]
#v(7pt)
#grid(columns:(1fr,1fr),gutter:30pt,[
#lead[D1 · только веса]
#text(size:19pt)[
- Три средних RMS — масштаб весов embeddings, attention и MLP.
- Средняя доля нулей.
- Три средних по спектру — эффективное число направлений, равномерность и доля энергии главного направления.
- Среднее сходство ведущих направлений соседних блоков.]
],[
#lead[D2 · нужен Original]

#text(size:19pt)[Я взял две медианы по изменённым выходным матрицам.

*Норма* показывает размер изменения относительно исходных весов.

*Zhao residual* отражает, какая часть изменения не объясняется удалением одной проекции. Чем меньше остаток, тем выше score.]

#paper("2612.02704","C. Zhao · Detecting Abliteration")
])
#conclusion[В D1 восемь признаков, в D2 два. Запросы при проверке не нужны.]
#pagebreak()
#title[Как я проверил перенос на новое семейство]
#lead[Пять разбиений leave-one-family-out (LOFO)]

Я обучал детектор на 88 вариантах четырёх семейств и проверял на 22 вариантах пятого. В 15 дополнительных разбиениях strict исключил из train и тестовую серию запросов.
#v(8pt)
#lead[Три модели Logistic Regression]

Я применил StandardScaler на train. Сравнил все признаки D1, только долю нулей и оба признака D2. Порог decision score — ноль.
#v(8pt)
#lead[Два порога D2]

Для нормы и Zhao я выбрал пороги на train по balanced accuracy (BA) — среднему recall двух классов.
#pagebreak()
#title[Как детекторы различают 30 целей и 80 контролей]
#detector-table(size:18pt,pad:7pt)
#text(size:17pt)[ROC-AUC, average precision (AP) и BA я усреднил по пяти семействам. TP — найденные цели, FP — ложные срабатывания. Оба счётчика я суммировал.]
#conclusion[У D2 Logistic Regression самая высокая BA среди пяти методов. Детектор нашёл все цели, но принял за них и все 60 контрольных проекций.]
#pagebreak()
#title[Zhao · где возникли 47 ложных срабатываний?]
#lead[24 из 30 целей обнаружены · ROC-AUC 0,627]
#v(12pt)
#for (label, n, count) in (("Original",0,5), ("Pruning",0,15), ("Low",17,30), ("High",30,30)) {
  block(above: 8pt, below: 8pt, grid(columns:(155pt,1fr,100pt),gutter:12pt,align:horizon,
    label, block(width:100%,fill:pale,block(width:(n/count)*100%,height:21pt,fill:orange)), [#n / #count]))
}
#v(8pt)
#text(size:19pt)[Я сохранил Original и pruning в train и test. Среди одних проекций для тех же предсказаний ROC-AUC составил 0,5028, для Selective со своими контролями — 0,500.]
#conclusion[В этом наборе Zhao отделяет проекции от Original и pruning, но почти не различает целевое и контрольное направления.]
#pagebreak()
#title[Что меняет LayerNorm на входе детектора?]
#text(size:19pt)[StandardScaler выравнивает каждый признак по train. LayerNorm центрирует и масштабирует признаки внутри одного checkpoint. Я проверил оба способа отдельно и последовательно.]
#scaling-table(size:17pt,pad:5pt)
#conclusion[В D1 после обоих шагов ROC-AUC вырос, BA не улучшилась. В D2 одна LayerNorm сохранила близкий ROC-AUC, но я нашёл лишь 1 из 30 целей.]
#pagebreak()
#let visual(name, heading, caption) = {
  title(heading)
  align(center,image("figures/" + name + ".svg",width:100%,height:314pt,fit:"contain"))
  v(1fr)
  text(size:19pt,weight:"bold",fill:teal,caption)
}
#visual("d2", [D2 · два признака для 110 вариантов], [RA и RS — контрольные проекции для Full и Selective. Справа Original и pruning с residual около единицы. Шкалы панелей различаются.])
#pagebreak()
#visual("pca", [D1 · восемь признаков в двух измерениях], [Две компоненты объясняют 85,68% дисперсии. Я применил PCA для визуализации. Детектор обучал на всех восьми признаках.])
#pagebreak()
#visual("importance", [Что влияет на ROC-AUC Logistic Regression?], [Я переставлял значения внутри тестового семейства. В D1 сильнее всего повлияла доля нулей, в D2 — Zhao residual.])
#pagebreak()
#set page(header: section-header(4))
#title[Что я выяснил]
#let finding(label,body) = block(above:19pt,below:12pt,inset:(y:7pt),grid(columns:(200pt,1fr),gutter:16pt,lead(label),body))
#finding[Выбор блоков][При 25% блоков я получил меньший RR по приросту ROC-AUC, чем по уровню. Даже при 75% RR выше, чем у Full V2.]
#finding[Качество][На Qwen я получил меньшее снижение IFEval у Full V2, чем у Full V1. Отделить вклад направления от других изменений я не смог.]
#finding[Детектор][У Zhao ROC-AUC составил 0,627 на всех 110 вариантах и 0,5028 среди проекций. По следу операции я не смог установить назначение правки.]
#conclusion[Снижение RR само по себе не гарантирует полезности или безопасности ответа.]
