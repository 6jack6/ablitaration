#import "theme.typ": *
#set document(title: work, author: author)
#set page(width: 960pt,height: 540pt,margin: (x:52pt,y:54pt),
  header: text(13pt,fill:teal,weight:"bold")[ИНТЕРПРЕТИРУЕМОСТЬ МОДЕЛЕЙ #h(1fr) 18 ДЕКАБРЯ 2026],
  footer: context text(13pt,fill:ink)[SELECTIVE REFUSAL ABLITERATION #h(1fr) #counter(page).display("01")])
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
#title[Ортогонализация весов]
#grid(columns:(1fr,1fr),gutter:32pt,[
#lead[V1 · Refusal]

Linear probe предсказывает отказ. Я выбрал направление в блоке с максимальным AUROC.
],[
#lead[V2 · Harmfulness]

Я сравнил hidden states на harmful и unharmful prompts. Направление выбрал на validation.
])
#v(3pt)
#grid(columns:(1fr,1fr),gutter:32pt,
  paper("2406.11717", "Arditi et al. · Refusal direction"),
  paper("2507.11878", "Zhao et al. · Harmfulness and refusal"))
#v(4pt)
#text(size:28pt)[$ W' = W - r(r^T W), quad E' = E - (E r)r^T $]
#text(size:19pt)[$r$ — единичный вектор. $W$ — output projection внимания или MLP в выбранном блоке. $E$ — матрица input embeddings.]
#conclusion[В V2 я изменил все input embeddings даже у Selective. В V1 я оставил их без изменений.]
#pagebreak()
#title[Как меняется Refusal Rate]
#grid(columns:(1fr,1fr),gutter:30pt,chart("llama"),chart("qwen"))
#v(10pt)
#text(size:18pt)[500 harmful prompts из WildGuardMix. Gemma-4-12B-it учитывает полные и частичные отказы. Для Selective я ранжировал блоки по приросту AUROC (ΔAUROC) linear probe для harmfulness.]
#conclusion[Лучший Selective оставляет больше отказов, чем Full V2. Разрыв у Llama — 15,6 п.п., у Qwen — 9,8 п.п.]
#pagebreak()
#title[Что происходит с качеством при снижении RR?]
#quality-table(size:17pt,pad:5pt)
#text(size:16pt)[Все значения в %. GSM8K flexible match, IFEval prompt-level strict accuracy. Для Selective я выбрал вариант с минимальным RR на test.]
#conclusion[У Qwen Full V1 даёт минимальный RR, но снижает IFEval на 19,78 п.п. У Full V2 снижение составляет 1,11 п.п.]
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
#lead[80 вариантов · Llama, Qwen, Mistral, OLMo и Granite]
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

#paper("2612.02704", "C. Zhao · Detecting Abliteration")
])
#conclusion[В LOFO я обучал детектор на четырёх семействах и проверял на пятом. RR здесь не измерял.]
#pagebreak()
#title[Почему AUROC 1,000 не исключает ошибок]
#detector-table(size:18pt,pad:7pt)
#text(size:17pt)[Я усреднил AUROC и AP по семействам, а TP и FP суммировал. Порог Zhao выбрал по balanced accuracy на train.]
#conclusion[На OLMo все 6 целевых проекций получили оценку Zhao выше контролей, но ниже порога с других семейств.]
#pagebreak()
#set page(header: section-header(4))
#title[Что я выяснил]
#let finding(label,body) = block(above:19pt,below:12pt,inset:(y:7pt),grid(columns:(205pt,1fr),gutter:16pt,lead(label),body))
#finding[Выбор блоков][При охвате 25% я получил меньший RR по ΔAUROC, чем по AUROC. Даже при 75% RR выше, чем у Full V2.]
#finding[Качество][Средние оценки Full V2 близки к Original. На IFEval исход изменился более чем у каждого десятого запроса.]
#finding[Детектор][Во всех 30 парах норма целевой правки выше случайной. Я не смог отделить эффект направления от масштаба правки.]
#conclusion[Снижение RR само по себе не гарантирует полезности или безопасности ответа.]
