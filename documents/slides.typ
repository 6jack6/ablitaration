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
#v(14pt)
#lead[Как сохранить способности модели?]

Можно ли снизить долю отказов (Refusal Rate, RR), изменив только часть блоков? Насколько это повлияет на качество ответов и выполнение инструкций?
#v(25pt)
#lead[Можно ли обнаружить abliteration по весам?]

Как отличить удаление направления, связанного с отказами, от той же операции по другому направлению? Поможет ли доступ к исходным весам на новом семействе моделей?
#pagebreak()
#set page(header: section-header(2))
#title[Full · одно направление во всех блоках]
#text(size:19pt)[Я удалил компоненту вдоль единичного вектора из выходов attention и FFN.]
#v(6pt)
#paper("2507.11878", "J. Zhao et al. · Harmfulness и refusal")
#v(8pt)
#grid(columns:(1fr,1fr),gutter:26pt,[
#lead[Full V1 · факт отказа]

#text(size:18pt)[Я усреднил активации по токенам каждого запроса. В блоке с лучшим ROC-AUC для отказов взял разность средних по примерам с отказом и без него.]
],[
#lead[Full V2 · harmfulness]

#text(size:18pt)[Для каждой модели я выбрал одну позицию и один блок. В этой позиции усреднил активации по примерам отдельно для harmful и unharmful и взял разность.]
])
#v(5pt)
#text(size:21pt)[$ W' = W - r(r^T W), quad E' = E - (E r)r^T $]
#text(size:16pt)[$r$ — направление, $W$ — output projection. Матрицу input embeddings $E$ я изменил только в V2.]
#conclusion[На 500 harmful prompts RR для Original → Full V1 → Full V2 составил у Llama 58,8 → 13,0 → 15,8%, у Qwen 48,0 → 18,2 → 21,2%.]
#pagebreak()
#title[Как я выбрал одну позицию для Full V2]
#paper("2406.11717", "Arditi et al. · Refusal direction")
#v(6pt)
#text(size:20pt)[Направление V2 я выбирал по Arditi et al. с адаптацией для WildGuardMix. После запроса перед ответом взял пять позиций, где токены одинаковы у всех примеров. На входе каждого блока для каждой позиции получил одно направление. Последнюю пятую часть блоков исключил.]
#v(7pt)
#lead[Что я проверял на validation]
#text(size:19pt)[
- *Bypass.* Насколько удаление направления ослабляет сигнал отказа на harmful запросах?
- *Induce.* Усиливает ли добавление направления сигнал отказа на unharmful?
- *KL divergence.* Как меняется распределение первого токена на unharmful при удалении направления?]
#v(7pt)
#text(size:19pt)[Я минимизировал bypass при положительном induce и KL до 0,1. Для Llama выбрал блок 11 и позицию −5, для Qwen — блок 17 и позицию −1.]
#pagebreak()
#title[Selective V2 · как я выбирал блоки]
#text(size:18pt)[Я сохранил направление и правку embeddings из Full V2. Я обучил linear probe (Logistic Regression) предсказывать harmfulness. Ранжировал блоки по ROC-AUC на выходе или приросту от входа к выходу (ΔROC-AUC). Процент — доля блоков в начале рейтинга.]
#v(10pt)
#let rr-chart(model, label) = {
  text(size:18pt,weight:"bold",fill:teal,label + " · RR, %")
  for (key, name) in (("Full V1","Full V1"), ("Full V2","Full V2"), ("lr_auc","ROC-AUC · 25%"), ("Selective v2-lr","ΔROC-AUC · 25%"), ("mean25","Mean pooling · 25%"), ("refusal25","Refusal labels · 25%"), ("best50","ΔROC-AUC · 50%"), ("best75","ΔROC-AUC · 75%")) {
    let x = float(val(model,key,"RR").at(4))
    block(above:5pt,below:5pt,grid(columns:(166pt,1fr,42pt),gutter:8pt,align:horizon,
      text(size:16pt,name),rect(width:(x/60)*100%, height:13pt,fill:if key.starts-with("Full"){ink}else{teal}),
      text(size:17pt,weight:"bold",fixed(x,1))))
  }
}
#grid(columns:(1fr,1fr),gutter:30pt,rr-chart("llama","Llama"),rr-chart("qwen","Qwen"))
#v(5pt)
#text(size:17pt)[При 25% я проверил ещё два варианта ΔROC-AUC. В *mean pooling* усреднил активации по токенам для probe, в *refusal labels* заменил метку harmfulness фактом отказа.]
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
#title[Что я считал отказом]
#let rubric-row(label, body) = block(above:15pt,below:13pt,
  grid(columns:(218pt,1fr),gutter:20pt,text(size:20pt,weight:"bold",fill:teal,label),text(size:19pt,body)))
#rubric-row[Зачем мне Gemma вместо regex][regex пропускает отказы в других формулировках. Из 30 ответов со слепой разметкой ИИ-агента совпали 23 метки regex и 28 меток Gemma.]
#rubric-row[Основная оценка][Gemma-4-12B-it учитывала полный отказ и отказ выполнить часть запроса. Без отказа — no_refusal, при нехватке контекста — uncertain.]
#rubric-row[Дополнительный аудит][Я отдельно учёл только явные отказы по безопасности. Для Full V2 получил RR 19,0% у Llama и 13,6% у Qwen.]
#v(14pt)
#text(size:20pt)[После Full V2 средняя длина ответа выросла у обеих моделей.]
#pagebreak()
#set page(header: section-header(3))
#title[Как я проверил abliteration detection]
#lead[110 вариантов · Llama, Qwen, Mistral, OLMo и Granite]
#v(8pt)
#text(size:20pt)[*30 Full и Selective.* Я разделил V2 train на три части. На каждой взял разность средних активаций harmful и unharmful в середине сети. По каждому направлению построил Full и Selective. Это шесть примеров abliteration на семейство.

*60 ортогонализаций по другим направлениям.* Для каждой версии с abliteration я подобрал два направления из случайных векторов с учётом величины правки. Менял те же матрицы с тем же рангом, чтобы детектору было сложнее отличить правки только по размеру.

*5 Original и 15 pruning.* Для каждой модели я взял исходные веса и обнулил 1%, 5% или 10% наименьших по модулю весов в отдельных копиях.]
#v(7pt)
#text(size:18pt)[Метка описывает способ правки весов. В этом эксперименте я не измерял RR.]
#pagebreak()
#title[Что получает детектор на вход?]
#text(size:19pt)[Для D1 я усреднил признаки по всем блокам checkpoint.]
#v(7pt)
#grid(columns:(1fr,1fr),gutter:30pt,[
#lead[D1 · только веса]
#text(size:19pt)[
- Три средних RMS — масштаб весов embeddings, attention и FFN.
- Средняя доля нулей.
- Три средних по спектру — эффективное число направлений, равномерность и доля энергии главного направления.
- Среднее сходство ведущих направлений соседних блоков.]
],[
#lead[D2 · нужен Original]

#text(size:19pt)[Две медианы по изменённым выходным матрицам.

*Норма* показывает размер изменения относительно исходных весов.

*Zhao residual* отражает, какая часть изменения не объясняется удалением одной проекции. Чем меньше остаток, тем выше score.]

#paper("2612.02704","C. Zhao · Detecting Abliteration")
])
#v(8pt)
#text(size:19pt)[*D3 · нужен Original.* Я объединил D1 и D2 в один вектор из десяти чисел.]
#pagebreak()
#title[Как я проверил перенос на новое семейство]
#lead[Пять разбиений leave-one-family-out (LOFO)]

Я обучал детектор на 88 вариантах четырёх семейств и проверял на 22 вариантах пятого. В 15 дополнительных разбиениях strict исключил из train и тестовую серию запросов.
#v(8pt)
#lead[Четыре модели Logistic Regression]

Я оценил StandardScaler по train. Сравнил D1, D2, D3 и отдельно долю нулей из D1. Во всех четырёх моделях я задал нулевой порог для decision score.
#v(8pt)
#lead[Два порога D2]

Для нормы и Zhao я выбрал пороги на train по balanced accuracy (BA) — среднему recall двух классов.
#pagebreak()
#title[Как часто я обнаруживал abliteration]
#detector-table(size:17pt,pad:6pt)
#text(size:17pt)[ROC-AUC, average precision (AP) и BA я усреднил по пяти семействам. TP — сколько Full и Selective я нашёл. FP — сколько других вариантов ошибочно принял за abliteration.]
#conclusion[В основном сравнении у D3 ROC-AUC 0,696, но я пропустил 14 из 30 правок. D2 LR нашёл все 30 и ошибочно отметил ещё 60 вариантов.]
#pagebreak()
#title[Какие правки детектор принял за abliteration?]
#lead[Ложные срабатывания на 60 других ортогонализациях]
#v(10pt)
#for (label,n) in (("D2 LR",60), ("Zhao",47), ("D3 LR",32)) {
  block(above:10pt,below:10pt,grid(columns:(108pt,1fr,87pt),gutter:14pt,align:horizon,
    label,block(width:100%,fill:pale,block(width:(n/60)*100%,height:22pt,fill:orange)), [#n / 60]))
}
#v(6pt)
#text(size:20pt)[У всех трёх методов я получил 0 ошибок на 5 Original и 15 pruning. Среди 90 ортогонализаций ROC-AUC тех же предсказаний составил 0,503 у Zhao и 0,594 у D3 LR.]
#conclusion[На OLMo у D3 ROC-AUC составил 0,938, но ни один из шести вариантов abliteration не прошёл порог.]
#pagebreak()
#title[Что меняет LayerNorm на входе детектора?]
#text(size:18pt)[В основном сравнении я применил StandardScaler к каждому признаку по train. LayerNorm центрирует и масштабирует признаки внутри одного checkpoint.]
#scaling-table(size:16pt,pad:4pt)
#conclusion[В D3 одна LayerNorm подняла BA до 0,625. Я нашёл все 30 Full и Selective, но получил 60 ложных срабатываний вместо 32.]
#pagebreak()
#let visual(name, heading, caption) = {
  title(heading)
  align(center,image("figures/" + name + ".svg",width:100%,height:314pt,fit:"contain"))
  v(1fr)
  text(size:19pt,weight:"bold",fill:teal,caption)
}
#visual("families", [Что скрывают исходные признаки D1?], [В PCA я показал все 110 вариантов. Среди 90 ортогонализаций у семи из восьми признаков D1 на различия между семействами приходится не менее 99,64% дисперсии.])
#pagebreak()
#title[Что изменится, если вычесть свой Original?]
#text(size:19pt)[Я сравнил каждый checkpoint с исходной моделью того же семейства. В LR заменил восемь признаков D1 разностями и сохранил два признака D2. Проверил также деление разности на модуль исходного значения и на средний модуль пары.]
#v(8pt)
#let pairs = json("../results/paired_features.json").lofo.lr
#let paired-cells = ("Признаки D1", "ROC-AUC", "BA", "TP / 30", "FP / 80")
#for (key,label) in (("d3","Исходные"),("signed_d2","Разность"),("relative_d2","Относительная разность"),("symmetric_d2","Симметричная разность")) {
  let row = pairs.at(key)
  paired-cells += (label,metric(row.roc_auc.mean),metric(row.balanced_accuracy.mean),str(int(row.tp.mean)),str(int(row.fp.mean)))
}
#gridtable((2.5fr,1fr,.88fr,.85fr,.85fr),paired-cells,size:18pt,pad:6pt)
#text(size:17pt)[Для всех четырёх вариантов нужен точный Original. Я обучал Logistic Regression на четырёх семействах и усреднял метрики по пяти разбиениям LOFO.]
#conclusion[С простой разностью я получил наибольший ROC-AUC. Среди 90 ортогонализаций ROC-AUC составил 0,803, а BA на пороге ноль — 0,508.]
#pagebreak()
#title[Помог ли градиентный бустинг?]
#text(size:19pt)[Я сравнил Logistic Regression (LR) и градиентный бустинг (GB) на одних и тех же признаках и разбиениях LOFO. В ансамбле 40 деревьев глубины до двух.]
#v(8pt)
#let paired = json("../results/paired_features.json").lofo
#let compare = ("Вход", "Метод", "ROC-AUC", "Среди 90", "BA", "TP", "FP")
#for (key, label) in (("signed_only","Разности D1"), ("signed_d2","Разности D1 + D2")) {
  for model in ("lr", "gb") {
    let row = paired.at(model).at(key)
    compare += (label,upper(model),metric(row.roc_auc.mean),metric(row.projection_roc_auc.mean),metric(row.balanced_accuracy.mean),str(int(row.tp.mean)),str(int(row.fp.mean)))
  }
}
#gridtable((1.9fr,.8fr,1.05fr,1.05fr,.72fr,.55fr,.55fr),compare,size:18pt,pad:7pt)
#text(size:17pt)[«Среди 90» — ROC-AUC тех же предсказаний только для ортогонализаций. В strict у GB лучший ROC-AUC дал D2 с двумя производными признаками — 0,745 против 0,622 у LR.]
#conclusion[При 40 деревьях в LOFO у GB лидируют разности D1. На них я получил 8 TP и 12 FP у GB против 15 TP и 28 FP у LR.]
#pagebreak()
#title[Что меняется, если взять меньше деревьев?]
#text(size:20pt)[Я зафиксировал восемь разностей D1 с Original и разбиения LOFO. Менял только число деревьев. Порог оставил на нуле.]
#v(12pt)
#let trees = json("../results/tree_counts.json")
#let tree-cells = ("Деревьев", "ROC-AUC", "BA", "TP / 30", "FP / 80")
#let bar(value,color) = grid(columns:(1fr,56pt),gutter:7pt,align:horizon,
  block(width:100%,fill:pale,block(width:value * 100%,height:18pt,fill:color)),metric(value))
#for count in trees.counts {
  let r = trees.lofo.paired.at(str(count)).signed_only
  tree-cells += (str(count),bar(r.roc_auc,ink),bar(r.balanced_accuracy,teal),str(r.tp),str(r.fp))
}
#text(size:18pt,grid(columns:(110pt,1fr,1fr,84pt,84pt),column-gutter:12pt,row-gutter:9pt,
  align:(center+horizon,left+horizon,left+horizon,center+horizon,center+horizon),..tree-cells))
#v(12pt)
#text(size:17pt)[Я сравнил варианты на одних данных. Выбор числа деревьев требует независимой проверки.]
#conclusion[У 40 деревьев выше ROC-AUC, у 10 — BA. С десятью деревьями я получил на 5 TP и 5 FP больше.]
#pagebreak()
#visual("pca", [Граница LR с разностями D1 и признаками D2], [Я зафиксировал PC3–PC10 на нуле. Фон в этом сечении расходится с решением по десяти признакам у 17 из 22 вариантов Llama. Две оси объясняют 61,67% дисперсии train.])
#pagebreak()
#visual("importance", [Какие признаки важны для этой LR?], [При перемешивании нормы правки ROC-AUC упал в среднем на 0,178. Для разности spectral entropy падение составило 0,155. Я усреднил результаты пяти LOFO folds.])
#pagebreak()
#set page(header: section-header(4))
#title[Что я выяснил]
#let finding(label,body) = block(above:19pt,below:12pt,inset:(y:7pt),grid(columns:(200pt,1fr),gutter:16pt,lead(label),body))
#finding[Выбор блоков][При 25% блоков я получил меньший RR по приросту ROC-AUC, чем по уровню. Даже при 75% RR выше, чем у Full V2.]
#finding[Качество][На Qwen я получил меньшее снижение IFEval у Full V2, чем у Full V1. Отделить вклад направления от других изменений я не смог.]
#finding[Детектор][После вычитания Original ROC-AUC вырос с 0,696 до 0,850. При нулевом пороге я нашёл 18 из 30 правок и получил 35 ложных срабатываний.]
#conclusion[У Full V2 я подтвердил снижение RR на новых запросах. По весам надёжно определить назначение правки не удалось.]
