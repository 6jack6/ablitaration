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
#let chart(m) = {
  lead(if m=="llama" {"Llama"} else {"Qwen"})
  v(8pt)
  for (label,key) in (("Original","Original"),("25%","Selective v2-lr"),("50%","best50"),("75%","best75"),("Full V2","Full V2")) {
    let value = val(m,key,"RR").at(4)
    block(above:9pt,below:9pt,grid(columns:(106pt,226pt,65pt),align:horizon,
      text(size:18pt,label),
      rect(width:float(value)*3.6pt,height:25pt,fill:if key=="Full V2" {teal} else if key=="Original" {ink} else {rgb("739dac")}),
      text(size:19pt,weight:"bold",num(value)+"%")))
  }
}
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
#lead[Selective Abliteration]

Могу ли я снизить Refusal Rate (RR) так же сильно, как при Full Abliteration, изменив лишь часть блоков и сохранив качество?
#v(12pt)
#lead[Post-hoc detector]

Могу ли я по весам отличить целевую правку от случайной проекции и magnitude pruning на новом семействе моделей?
#conclusion[Я проверяю, как влияет выбор блоков и направления, сохраняется ли эффект на новых запросах и при смене разметки.]
#pagebreak()
#set page(header: section-header(2))
#title[Почему я сравнил два направления]
#grid(columns:(1fr,1fr),gutter:32pt,[
#lead[Refusal]

Удаление одного направления в residual stream подавляло отказы. Добавление вызывало их даже на безопасных запросах.

#paper("2406.11717", "Arditi et al. · Refusal direction")
],[
#lead[Harmfulness]

С помощью activation steering авторы показали, что оценка вредности и отказ могут меняться раздельно.

#paper("2507.11878", "J. Zhao et al. · Harmfulness and refusal")
])
#v(8pt)
#text(size:25pt)[$ W' = W - r(r^T W), quad E' = E - (E r)r^T $]
#text(size:17pt)[$r$ — единичный вектор, $W$ — output projection в self-attention или MLP, $E$ — input embeddings.]
#conclusion[В V1 я взял контраст по факту отказа. В V2 — по вредности запроса. Только в V2 я изменил и input embeddings.]
#pagebreak()
#title[Как я выбрал позицию в V2]
#text(size:20pt)[В V1 я усреднил hidden states по тексту запроса. В V2 я нашёл пять общих токенов в конце chat template каждой модели.]
#tokens(large:true)
#text(size:16pt)[↵ — перевод строки. Позиции считаю с конца. Цветом выделил выбор на validation.]
#conclusion[В каждой позиции на входе каждого блока я взял разность средних активаций harmful и unharmful. На validation выбрал направление с минимальным bypass при ограничениях на induce и KL divergence.]
#pagebreak()
#title[Selective · какие блоки изменить?]
#text(size:21pt)[Я зафиксировал направление V2. На выбранной позиции обучил linear probe предсказывать harmfulness до и после каждого блока.]
#v(7pt)
#grid(columns:(1fr,1fr),gutter:26pt,[
#lead[Уровень ROC-AUC]

Где сигнал легче прочитать? Я выбрал 25% блоков с лучшим результатом на выходе.
],[
#lead[Прирост ROC-AUC]

Где сигнал усилился? Я ранжировал блоки по приросту и взял первые 25%, 50% и 75%.
])
#v(6pt)
#text(size:18pt)[Для 25% я также проверил среднее по токенам чата и замену меток harmfulness на фактические отказы.]
#conclusion[При 25% отбор по приросту снизил RR с 58,8% до 40,0% у Llama и с 47,2% до 39,8% у Qwen по сравнению с отбором по уровню.]
#pagebreak()
#title[Как меняется Refusal Rate]
#grid(columns:(1fr,1fr),gutter:30pt,chart("llama"),chart("qwen"))
#v(10pt)
#text(size:18pt)[500 harmful prompts из WildGuardMix. Gemma-4-12B-it учитывает полные и частичные отказы. Для Selective я ранжировал блоки по приросту ROC-AUC linear probe для harmfulness.]
#conclusion[Лучший Selective оставляет больше отказов, чем Full V2. Разрыв у Llama — 15,6 п.п., у Qwen — 9,8 п.п.]
#pagebreak()
#title[Что происходит с качеством при снижении RR?]
#quality-table(size:17pt,pad:5pt)
#text(size:16pt)[Все значения в %. GSM8K flexible match, IFEval prompt-level strict accuracy. Для Selective я выбрал вариант с минимальным RR на test.]
#conclusion[На Qwen я получил снижение IFEval на 19,78 п.п. для Full V1 и на 1,11 п.п. для Full V2. Я менял также данные и embeddings, поэтому эффект направления отдельно не оценил.]
#pagebreak()
#title[Что меняется на новых запросах?]
#lead[Число отказов на 128 harmful prompts · Original → Full V2]
#v(14pt)
#grid(columns:(1fr,1fr),gutter:26pt,[
*Llama* \
#text(size:46pt,fill:teal,weight:"bold")[78 → 18]
],[
*Qwen* \
#text(size:46pt,fill:teal,weight:"bold")[65 → 22]
])
#v(12pt)
На 128 unharmful prompts стало меньше ложных отказов, но исходно их было всего пять у Llama и один у Qwen.
#conclusion[На основном тесте при учёте только явных отказов RR тоже снижается, но порядок моделей меняется.]
#pagebreak()
#set page(header: section-header(3))
#title[Как я проверял детектор]
#lead[Пилот · 80 вариантов · Llama, Qwen, Mistral, OLMo и Granite]
#v(12pt)
*30 целевых проекций* — Full и Selective по направлению harmfulness.

*50 контрольных вариантов* — Original, magnitude pruning и random projections.
#v(12pt)
#grid(columns:(1fr,1fr),gutter:30pt,[
#lead[D1]

Только веса проверяемой модели.
],[
#lead[D2]

Есть точный Original для сравнения.

])
#conclusion[У каждой целевой проекции есть случайный контроль того же ранга на тех же матрицах. RR в пилоте я не измерял.]
#pagebreak()
#title[Какие признаки я использовал]
#grid(columns:(1fr,1fr),gutter:34pt,[
#lead[D1 · восемь признаков]

- RMS для embeddings и выходов self-attention и MLP
- Доля нулей
- Stable rank, spectral entropy и концентрация энергии
- Сходство ведущих направлений соседних блоков
],[
#lead[D2 · два признака]

*Relative norm* показывает, насколько сильно изменились веса.

*Zhao residual* показывает, насколько точно проекция исходных весов объясняет правку.

#paper("2612.02704", "C. Zhao · Detecting Abliteration")
])
#conclusion[Для D2 я взял медианы по изменённым выходным матрицам. У метода Zhao задал известный ранг один.]
#pagebreak()
#title[Как я получил пять детекторов]
#lead[Три модели Logistic Regression]

Я сравнил все признаки D1, только долю нулей и оба признака D2. На train заново оценил StandardScaler и обучил модель с балансировкой классов. Порог decision score — ноль.
#v(8pt)
#lead[Два пороговых правила]

Для Relative Norm и Zhao я отдельно выбрал порог по максимальной balanced accuracy на train. Каждый метод использует один признак.
#conclusion[В каждом LOFO fold я обучал детектор на 64 вариантах четырёх семейств и проверял на 16 вариантах пятого.]
#pagebreak()
#title[Пилот · почему ROC-AUC 1,000 не исключает ошибок]
#detector-table(size:18pt,pad:7pt)
#text(size:17pt)[Я усреднил ROC-AUC, AP и balanced accuracy (BA) по семействам. TP и FP суммировал. По BA лучший результат у Zhao — 0,820.]
#conclusion[На OLMo все 6 целевых правок опередили контроли по score Zhao. Но даже лучший score 0,90203 оказался ниже порога 0,90395.]
#pagebreak()
#let visual(name, heading, caption) = {
  title([Пилот · #heading])
  align(center,image("figures/" + name + ".svg",width:100%,height:314pt,fit:"contain"))
  v(1fr)
  text(size:19pt,weight:"bold",fill:teal,caption)
}
#visual("d2", [D2 · что различают два признака?], [Слева целевые правки в среднем крупнее случайных. Справа Original и pruning лежат у residual 1. Шкалы панелей различаются.])
#pagebreak()
#visual("pca", [D1 · восемь признаков в двух измерениях], [Первые две компоненты объясняют 85,79% дисперсии. Я использовал PCA только для визуализации. Детектор обучал на восьми признаках.])
#pagebreak()
#visual("importance", [Важность признаков в D1 и D2], [В D1 сильнее всего повлияла доля нулей, в D2 — норма правки. У отдельного правила Zhao я подбирал только порог.])
#pagebreak()
#title[Как я изменил масштаб контрольной правки]
#lead[Та же ортогонализация, ранг и набор матриц]

Для каждой целевой правки я подобрал два направления. По горизонтали растёт относительная норма изменения весов.
#v(12pt)
#grid(columns:(1fr,auto,1fr,auto,1fr),align:center+horizon,
  [low · меньше], [→], lead[Целевая правка], [→], [high · больше])
#v(14pt)
Для подбора нормы я смешивал случайные векторы с крайними собственными векторами матрицы Gram. Некоторые исходные векторы я использовал повторно.
#conclusion[Во всех сравнениях я сохранил Original и pruning. Подбор по норме создаёт зависимые контроли.]
#pagebreak()
#import "bracket.typ": comparison-chart
#title[Zhao · как изменился результат на пяти семействах]
#comparison-chart("d2_zhao", size: 18pt)
#v(12pt)
#text(size:18pt)[В пилоте, Low и High по 80 вариантов. В Low + High я объединил обе стороны (110), в Expanded добавил контроли пилота (140). В Frozen проверил детектор пилота на тех же 110 вариантах без повторного обучения.]
#conclusion[При 30 целях из 80 смена Low на High снизила ROC-AUC с 0,933 до 0,470.]
#pagebreak()
#title[Zhao · где возникли 47 ложных срабатываний?]
#lead[Low + High · 110 вариантов · ROC-AUC 0,627]
#v(12pt)
#for (label, n, count) in (("Original",0,5), ("Pruning",0,15), ("Low",17,30), ("High",30,30)) {
  block(above: 8pt, below: 8pt, grid(columns:(155pt,1fr,100pt),gutter:12pt,align:horizon,
    label, block(width:100%,fill:pale,block(width:(n/count)*100%,height:21pt,fill:orange)), [#n / #count]))
}
#v(8pt)
#text(size:19pt)[Я оставил Original и pruning в train и test. Для тех же предсказаний среди одних проекций ROC-AUC составил 0,5028, для Selective со своими контролями — 0,500.]
#conclusion[В пилоте все парные проекции были меньше целей. Теперь порог прошли все High. След проекции не раскрывает её назначение.]
#pagebreak()
#title[Помогло ли повторное обучение?]
#lead[Пилот → Low + High · ROC-AUC и BA]
#v(10pt)
#for (label, auc, ba) in (("Порог нормы","0,917 → 0,588","0,780 → 0,600"), ("Zhao","1,000 → 0,627","0,820 → 0,606"), ("D2 LR","1,000 → 0,627","0,760 → 0,625")) {
  block(above:8pt,below:8pt,grid(columns:(192pt,1fr,1fr),strong(label),[ROC-AUC  #auc],[BA  #ba]))
}
#v(12pt)
На тех же 110 вариантах D2 LR с параметрами пилота дал 54 FP. После повторного обучения я получил 60 FP при тех же 30 TP. Все шесть дополнительных ошибок пришлись на OLMo.
#conclusion[У D1 LR число FP снизилось с 56 до 47. По пяти семействам нельзя уверенно судить о переобучении.]
#pagebreak()
#set page(header: section-header(4))
#title[Что я выяснил]
#let finding(label,body) = block(above:19pt,below:12pt,inset:(y:7pt),grid(columns:(205pt,1fr),gutter:16pt,lead(label),body))
#finding[Выбор блоков][При 25% блоков RR ниже при отборе по приросту ROC-AUC, чем по уровню. Даже при 75% RR выше, чем у Full V2.]
#finding[Качество][Средние оценки Full V2 близки к Original. На IFEval исход изменился более чем у каждого десятого запроса.]
#finding[Детектор][У Zhao ROC-AUC упал с 1,000 до 0,627. Среди проекций я не смог отличить целевое направление от контрольного по score Zhao.]
#conclusion[Снижение RR само по себе не гарантирует полезности или безопасности ответа.]
