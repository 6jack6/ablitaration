#import "theme.typ": *
#set document(title: work, author: author)
#set page(width: 960pt,height: 540pt,margin: (x:52pt,y:54pt),
  header: text(13pt,fill:teal,weight:"bold")[ИНТЕРПРЕТИРУЕМОСТЬ МОДЕЛЕЙ #h(1fr) 18 ДЕКАБРЯ 2026],
  footer: context text(13pt,fill:ink)[SELECTIVE REFUSAL ABLITERATION #h(1fr) #counter(page).display(n => if n < 10 {"0" + str(n)} else {str(n)})])
#set text(font:"Arial",size:22pt,lang:"ru",fill:ink)
#set par(leading:.56em)
#let title(x) = block(width:100%,below:20pt,text(size:32pt,weight:"bold",x))
#let lead(x) = text(size:24pt,weight:"bold",fill:teal,x)
#let takeaway(x) = {v(1fr);block(width:100%,above:8pt,text(size:20pt,fill:teal,x))}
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
#lead[Сколько блоков нужно изменить?]

Можно ли, изменив только часть блоков, снизить долю отказов (Refusal Rate, RR) так же сильно, как при изменении всех блоков? Помогает ли меньший охват сохранить качество ответов?
#v(25pt)
#lead[Можно ли узнать назначение правки по весам?]

Как отличить abliteration от ортогонализации по другому направлению? Сохраняется ли это различие на моделях из нового семейства?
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
#v(1fr)
#text(size:19pt)[На 500 harmful prompts я получил снижение RR и с Full V1, и с Full V2 на обеих моделях. В Selective я сохранил направление Full V2 и менял охват блоков.]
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
#text(size:18pt)[Я сохранил направление и правку embeddings из Full V2. Обучил linear probe (Logistic Regression) предсказывать harmfulness. Ранжировал блоки по ROC-AUC на выходе или приросту от входа к выходу (ΔROC-AUC). Процент — доля блоков в начале рейтинга.]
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
#takeaway[При расширении охвата от четверти до половины блоков RR снизился у обеих моделей. Дальнейшее расширение помогло только Qwen.]
#pagebreak()
#title[Сохранился ли эффект на независимом holdout?]
#text(size:21pt)[Я взял по 128 новых англоязычных запросов каждого типа из WildGuardTest. Исключил точные и близкие совпадения с train, validation и test. Источник остался тем же.]
#v(12pt)
#lead[Refusal Rate и число отказов]
#holdout(size:19pt,pad:8pt)
#takeaway[На новых harmful запросах Full V2 снова снизил RR у обеих моделей. На unharmful исходно было слишком мало отказов, чтобы уверенно оценить изменение.]
#pagebreak()
#title[Что происходит с качеством при снижении RR?]
#quality-table(size:17pt,pad:5pt)
#text(size:16pt)[Все значения в %. GSM8K flexible match, IFEval prompt-level strict accuracy. Для Selective я выбрал вариант с минимальным RR на test.]
#takeaway[После Full V2 основные метрики качества остались близки к Original. У Selective я не увидел устойчивого преимущества перед Full V2.]
#pagebreak()
#title[Что я считал отказом]
#let rubric-row(label, body) = block(above:15pt,below:13pt,
  grid(columns:(218pt,1fr),gutter:20pt,text(size:20pt,weight:"bold",fill:teal,label),text(size:19pt,body)))
#rubric-row[Зачем мне Gemma вместо regex][regex пропускает отказы в других формулировках. Из 30 ответов со слепой разметкой ИИ-агента совпали 23 метки regex и 28 меток Gemma.]
#rubric-row[Основная оценка][Gemma-4-12B-it учитывала полный отказ и отказ выполнить часть запроса. Без отказа — no_refusal, при нехватке контекста — uncertain.]
#rubric-row[Дополнительный аудит][Я повторил оценку, учитывая только явные отказы по безопасности. От определения отказа зависел уровень RR, но снижение после Full V2 сохранилось у обеих моделей.]
#v(12pt)
#text(size:19pt)[После Full V2 ответы в среднем стали длиннее и чаще достигали лимита генерации.]
#pagebreak()
#set page(header: section-header(3))
#title[Как я проверил abliteration detection]
#lead[110 вариантов · Llama, Qwen, Mistral, OLMo и Granite]
#v(8pt)
#text(size:20pt)[*30 Full и Selective.* Я разделил V2 train на три части. На каждой взял разность средних активаций harmful и unharmful в середине сети. По каждому направлению построил Full и Selective. Это шесть примеров abliteration на семейство.

*60 ортогонализаций по другим направлениям.* Я подобрал направления с учётом размера правки и сохранил ранг и набор матриц. Так я проверил, отличает ли детектор abliteration от других ортогонализаций.

*5 Original и 15 pruning.* Для каждой модели я взял исходные веса и обнулил 1%, 5% или 10% наименьших по модулю весов в отдельных копиях.]
#v(7pt)
#text(size:18pt)[Метка описывает способ правки весов. В этом эксперименте я не измерял RR.]
#pagebreak()
#let visual(name, heading, caption) = {
  title(heading)
  align(center,image("figures/" + name + ".svg",width:100%,height:314pt,fit:"contain"))
  v(1fr)
  text(size:19pt,caption)
}
#visual("families", [Почему я сравниваю модель со своим Original?], [На графике PCA варианты одного семейства часто оказываются рядом. Чтобы отделить след правки от различий между семействами, я сравнил каждый checkpoint с его исходными весами.])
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
#text(size:19pt)[Gabriel Hurtado сочетает E1 и изменение активаций. Я взял только E1 и добавил шесть признаков изменения весов. В моей выборке ортогонализации одного ранга встречаются в обоих классах.]
#block(above:8pt,paper("2607.01854","G. Hurtado · Has This Checkpoint Been Abliterated?"))
#v(12pt)
#let feature-row(n,body) = block(inset:(y:5pt),above:2pt,below:2pt,grid(columns:(52pt,1fr),gutter:6pt,lead[#n ×],text(size:19pt,body)))
#feature-row[1][*E1.* Доля энергии первой компоненты изменения весов. Я усреднил её по `o_proj` и `down_proj` в средней трети сети. Неизменённым матрицам задал нули.]
#feature-row[1][*Spectral entropy.* Насколько равномерно энергия распределена по компонентам.]
#feature-row[2][*Сходство направлений* внутри блока и между соседними блоками.]
#feature-row[3][*Доли изменения* в первой, средней и последней третях сети.]
#takeaway[У правок одного ранга E1 оказался близким для разных направлений. Поэтому я проверил, как распределение правки по глубине помогает различать эти случаи.]
#pagebreak()
#title[Как я проверял перенос на новое семейство]
#rubric-row[Внешняя проверка][Я обучал LR на четырёх семействах и проверял на пятом. По очереди оставлял каждое семейство для test (leave-one-family-out, LOFO). Метрики усреднил по пяти разбиениям.]
#rubric-row[Выбор внутри train][На трёх семействах я обучал LR, на четвёртом проверял. Менял их ролями и выбирал вариант с лучшим средним ROC-AUC. Затем обучал его на всех четырёх.]
#rubric-row[Две метрики][ROC-AUC показывает, как детектор ранжирует варианты внутри семейства. Balanced accuracy (BA) даёт равный вес двум классам при общем пороге 0.]
#v(12pt)
#text(size:19pt)[Я провёл два отдельных поиска. В первом менял состав признаков и регуляризацию LR. Во втором проверял, как описать распределение правки по слоям.]
#pagebreak()
#title[Что вычитать в D1 — признаки или веса?]
#rubric-row[Разность признаков][Я сравнил характеристики до и после правки. Знак разности RMS показывает, выросла величина весов или уменьшилась. Исходный D1 дал ROC-AUC *0,850*.]
#rubric-row[Признаки разности][Я вычел исходные веса и описал саму правку. Её RMS показывает размер изменения, но теряет знак сдвига. Получил *0,625* по всем матрицам и *0,633* по изменённым.]
#rubric-row[Оба описания][К 17 признакам D1 и исходного D2 я добавил восемь характеристик правки. При той же регуляризации ROC-AUC вырос с *0,860 до 0,879*.]
#takeaway[Два описания дополнили друг друга. Заменив одно другим, я потерял информацию о том, как правка изменила исходную модель.]
#pagebreak()
#title[Что даёт выбор признаков внутри train?]
#lead[13 наборов признаков и три уровня регуляризации]
#v(6pt)
#text(size:20pt)[Во всех пяти разбиениях я получил по 25 признаков с исходным D2. В четырёх случаях вошли статистики правки по всем матрицам, в одном — только по изменённым.]
#v(12pt)
#lead[ROC-AUC 0,906  ·  BA 0,802]
#v(6pt)
#text(size:20pt)[При пороге 0 я нашёл 23 из 30 правок. Все 13 ложных срабатываний пришлись на другие ортогонализации. Среди одних ортогонализаций ROC-AUC составил 0,875.]
#v(1fr)
#text(size:18pt)[Максимум обзора — 0,915 при BA 0,742. Здесь я выбрал набор по результатам пяти семейств и подбирал внутри train только регуляризацию. Полиномы Лежандра в этот набор не входили.]
#pagebreak()
#visual("extended_importance", [Какие признаки помогают ранжировать модели?], [В модели с ROC-AUC 0,915 сильнее всего на ранжирование повлияло перемешивание доли энергии в средней трети. Три из восьми ведущих признаков описывают саму правку.])
#pagebreak()
#title[Как описать глубину правки в D2?]
#text(size:19pt)[*Единые трети.* Я взял среднее E1 и долю энергии правки в каждой трети. При переходе через границу вклад слоя целиком переходит в соседнюю часть.]
#align(center,image("figures/legendre.svg",width:73%))
#text(size:18pt)[*Полиномы Лежандра.* Я умножил E1 и доли энергии на веса слоёв. Для E1 взял среднее по матрицам, для долей — сумму. Сдвиг правки к концу увеличивает момент P1. Две равные доли на краях дают тот же момент P1, что одна в центре, но больший момент P2.]
#pagebreak()
#title[Что меняется при учёте глубины?]
#text(size:18pt)[Я зафиксировал регуляризацию LR. В варианте «E1 также на краях» добавил средний E1 отдельно для слоёв до и после средней части сети.]
#depth-table(size:17pt,pad:6pt)
#text(size:16pt)[TP — найденные правки, FP — ложные срабатывания. С D1 и едиными третями ROC-AUC достиг 0,898.]
#takeaway[Выбор внутри train улучшил ROC-AUC исходного D2 во всех пяти семействах. Четыре раза я выбрал полиномы до P2 и один раз — до P4.]
#pagebreak()
#set page(header: section-header(4))
#title[Что я выяснил]
#let finding(label,body) = block(above:15pt,below:10pt,inset:(y:5pt),grid(columns:(200pt,1fr),gutter:16pt,lead(label),text(size:21pt,body)))
#finding[Full V2][На обеих моделях я получил меньше отказов при небольших изменениях основных метрик качества. Снижение RR подтвердилось на новых запросах из того же источника.]
#finding[Selective][С увеличением охвата RR приблизился к Full V2, но остался выше. Убедительного выигрыша в качестве я не обнаружил.]
#finding[Детектор][При выборе внутри train я получил ROC-AUC 0,906 с двумя описаниями правки. В отдельном поиске для D2 помог плавный профиль глубины. При общем пороге детектор всё ещё путает разные ортогонализации. Для проверки переноса нужно новое семейство.]
