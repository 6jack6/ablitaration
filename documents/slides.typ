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
#let visual(name, heading, caption) = {
  title(heading)
  align(center,image("figures/" + name + ".svg",width:100%,height:314pt,fit:"contain"))
  v(1fr)
  text(size:19pt,weight:"bold",fill:teal,caption)
}
#visual("families", [Почему я сравниваю модель со своим Original?], [Восемь характеристик весов группируют модели по семействам. Среди 90 ортогонализаций у семи характеристик на различия между семействами приходится не менее 99,64% дисперсии.])
#pagebreak()
#title[D1 · что изменилось относительно Original?]
#lead[Восемь разностей]
#v(4pt)
#text(size:20pt)[Я вычел из характеристик checkpoint значения его Original и сохранил знак разности. Взял RMS для embeddings, attention и FFN, долю нулей, stable rank, spectral entropy, долю энергии первой компоненты и сходство ведущих направлений соседних блоков.]
#v(12pt)
#lead[Две медианы по изменённым выходным матрицам]
#v(4pt)
#text(size:20pt)[*Относительная норма* показывает размер правки.

*Projection residual* показывает, какую часть изменения не объясняет одна проекция исходных весов. В адаптации метода C. Zhao я задал ранг один.]
#block(above:8pt,paper("2612.02704","C. Zhao · Detecting Abliteration"))
#v(1fr)
#text(size:19pt)[Эти десять чисел я использовал как baseline для Logistic Regression (LR).]
#pagebreak()
#title[D2 · семь признаков изменения весов]
#text(size:19pt)[Gabriel Hurtado сочетает E1 и изменение активаций. Я взял только E1 и добавил шесть признаков. У меня 60 других ортогонализаций того же ранга входят в отрицательный класс.]
#block(above:8pt,paper("2607.01854","G. Hurtado · Has This Checkpoint Been Abliterated?"))
#v(12pt)
#let feature-row(n,body) = block(inset:(y:5pt),above:2pt,below:2pt,grid(columns:(52pt,1fr),gutter:6pt,lead[#n ×],text(size:19pt,body)))
#feature-row[1][*E1.* Доля энергии первой компоненты изменения весов. Я усреднил её по `o_proj` и `down_proj` в средней трети сети. Неизменённым матрицам задал нули.]
#feature-row[1][*Spectral entropy.* Насколько равномерно энергия распределена по компонентам.]
#feature-row[2][*Сходство направлений* внутри блока и между соседними блоками.]
#feature-row[3][*Доли изменения* в первой, средней и последней третях сети.]
#conclusion[У Full медиана E1 составила 0,992, у парных ортогонализаций по другим направлениям — 0,993. По одному E1 трудно понять назначение правки.]
#pagebreak()
#title[Ранжирование и решение при пороге 0]
#text(size:18pt)[В leave-one-family-out (LOFO) я обучал LR на четырёх семействах и проверял на пятом. В strict исключил из train ещё и тестовую серию. ROC-AUC и balanced accuracy (BA) усреднил по 5 и 15 разбиениям соответственно.]
#v(7pt)
#detector-table(size:18pt,pad:6pt)
#v(7pt)
#text(size:18pt)[В LOFO с D2 я нашёл 26 из 30 правок при 24 ложных срабатываниях. Объединив все 17 признаков, я нашёл 17 из 30 правок при 16 ложных срабатываниях.]
#v(5pt)
#text(size:16pt)[В прежнем сравнении Gradient Boosting и MLP не превзошли LR по ROC-AUC.]
#conclusion[На Mistral с D1 + D2 я получил ROC-AUC 0,958, но нашёл только одну из шести правок. На OLMo при ROC-AUC 0,906 пропустил все шесть.]
#pagebreak()
#visual("pca", [D1 + D2 · сечение границы решения LR], [На 88 вариантах без Llama я построил PCA и обучил LR. Первые две оси объясняют 61,42% дисперсии. При нулевых PC3–PC17 фон расходится с решением по 17 признакам у 12 из 22 точек Llama.])
#pagebreak()
#visual("importance", [D1 + D2 · что влияет на ранжирование?], [При перемешивании доли средней трети ROC-AUC упал в среднем на 0,170, при перемешивании E1 — на 0,028. Три доли связаны общей суммой, их вклады зависимы.])
#pagebreak()
#set page(header: section-header(4))
#title[Что я выяснил]
#let finding(label,body) = block(above:19pt,below:12pt,inset:(y:7pt),grid(columns:(200pt,1fr),gutter:16pt,lead(label),body))
#finding[Selective][В этих экспериментах я не вижу практического смысла в проверенных вариантах Selective. Даже минимальный RR выше, чем у Full V2, на 15,6 п.п. у Llama и 9,8 п.п. у Qwen. Выигрыша в качестве я не увидел.]
#finding[Full V2][Относительно Original я получил небольшие изменения основных метрик качества. На Full V1 этот вывод я не распространяю.]
#finding[Детектор][В LOFO я получил лучший ROC-AUC у D1 + D2 (0,860), а при пороге 0 лучшую BA у D2 (0,783). На новом семействе даже высокий ROC-AUC не гарантирует, что этот порог сработает.]
