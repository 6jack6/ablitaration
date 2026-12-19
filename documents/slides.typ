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
#title[Что происходит с качеством при снижении RR?]
#quality-table(size:17pt,pad:5pt)
#text(size:16pt)[Все значения в %. GSM8K flexible match, IFEval prompt-level strict accuracy. Для Selective я выбрал вариант с минимальным RR на test.]
#takeaway[После Full V2 основные метрики качества остались близки к Original. У Selective я не увидел устойчивого преимущества перед Full V2.]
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
#text(size:19pt)[Эти десять признаков D1 я подал на вход Logistic Regression (LR).]
#pagebreak()
#title[Baseline по Hurtado · энергия одного направления]
#text(size:19pt)[Я воспроизвёл весовой сигнал Hurtado без измерения активаций. E₁ показывает, какая доля энергии правки приходится на первую сингулярную компоненту.]
#text(size:23pt)[$ Delta W = W' - W, quad E_1(Delta W) = frac(sigma_1^2, sum_i sigma_i^2) = frac(sigma_1^2, norm(Delta W)_F^2). $]
#text(size:18pt)[$sigma_i$ — сингулярные значения разности весов. При $sigma_1=3$ и $sigma_2=1$ я получил #box[*9/(9 + 1) = 0,9*]. Для ранга 1 доля равна 1. Неизменённым матрицам я задал 0.

*Оценка модели.* Я усреднил E₁ по `o_proj` и `down_proj` всех слоёв от $floor(0.33 L)$ до $floor(0.67 L)$ включительно. Слои считаю с нуля, $L$ — их число.

*Моя проверка.* На четырёх семействах train я максимизировал balanced accuracy (BA). Из равноценных порогов взял наибольший. На пятом отмечал модели со средним E₁ не ниже порога.]
#v(1fr)
#paper("2607.01854","G. Hurtado · Has This Checkpoint Been Abliterated?")
#pagebreak()
#title[Как я учёл распределение правки по слоям]
#text(size:18pt)[*Моё расширение D2.* К среднему E₁ я добавил spectral entropy, сходство направлений внутри слоя и между соседними слоями и три доли энергии правки по третям сети. Всего семь признаков.]
#grid(columns:(1fr, 317pt),gutter:16pt,
  align(horizon,image("figures/extended_importance.svg",width:100%)),
  text(size:18pt)[*Единые трети.* Для каждой трети я взял среднее E₁ и долю энергии по одним и тем же слоям.

  Получил 9 признаков D2 с тремя средними E₁ и добавил 10 из D1.

  #text(size:20pt,weight:"bold",fill:teal)[19 признаков · ROC-AUC 0,898]

  Все 10 ложных срабатываний пришлись на другие ортогонализации.])
#v(1fr)
#text(size:17pt)[Среди 90 ортогонализаций на тех же предсказаниях я получил ROC-AUC 0,867 и BA 0,733.]
#pagebreak()
#title[Полиномы Лежандра · где меняются веса?]
#text(size:18pt)[В D2 я взял по два признака для каждого полинома от P₀ до P₄. Вместе со spectral entropy и двумя мерами сходства направлений это 13 входов LR.]
#text(size:23pt)[$ a_k = frac(1,N) sum_i E_(1,i) P_k (x_i), quad b_k = sum_i q_i P_k (x_i). $]
#text(size:17pt)[$N$ — число матриц `o_proj` и `down_proj`. Позиции слоёв $x_i$ — центры равных интервалов от −1 до +1. Доля энергии $q_i$ — квадрат относительной нормы правки матрицы, делённый на сумму таких квадратов.]
#block(above:12pt,below:12pt,text(size:17pt,fill:teal)[$P_0$ даёт среднее E₁, $P_1$ — сдвиг к началу или концу, $P_2$ — контраст краёв и центра.])
#align(center,image("figures/legendre.svg",width:56%))
#pagebreak()
#title[Детектор · результаты на пяти семействах]
#import "bracket.typ": detector-table
#detector-table(size:20pt,pad:8pt)
#text(size:18pt)[В leave-one-family-out (LOFO) я обучал детектор на четырёх семействах и проверял на пятом. Я усреднил ROC-AUC и BA по семействам, а TP и FP суммировал. Порог для LR равен 0, для E₁ я определял его на train.]
#v(1fr)
#text(size:18pt)[Я также проверил восемь характеристик самой разности весов. Их добавление мало помогло.]
#pagebreak()
#set page(header: section-header(4))
#title[Что я выяснил]
#let finding(label,body) = block(above:15pt,below:10pt,inset:(y:5pt),grid(columns:(200pt,1fr),gutter:16pt,lead(label),text(size:21pt,body)))
#finding[Full V2][Обе модели реже отказывали, а результаты на основных бенчмарках мало отличались от Original.]
#finding[Selective][В проверенных вариантах Selective я не вижу практического смысла. Даже лучшие из них оставляли больше отказов, чем Full V2, а явного выигрыша в качестве я не увидел.]
#finding[Детектор][Когда доступна исходная модель, я могу выявлять abliteration лучше случайного угадывания. Особенно полезно учитывать, в каких слоях и насколько сильно изменились веса.

Сложнее всего отличить abliteration от ортогонализации по случайному направлению. При переходе к другому семейству моделей прежний порог подходит не всегда.]
