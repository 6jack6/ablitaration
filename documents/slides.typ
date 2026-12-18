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
#title[Можно ли изменить только часть блоков?]
#lead[Selective и Full Abliteration]
#v(12pt)
Проверяем, помогает ли linear probe выбрать блоки, в которых вмешательство сильнее снижает Refusal Rate (RR).
#v(16pt)
#for (n,label,col) in ((8,"25%",orange),(16,"50%",orange),(24,"75%",orange),(32,"Full",teal)) {
  block(above:9pt,below:9pt,grid(columns:(100pt,1fr),align:horizon,label,stack(dir:ltr,spacing:4pt,..range(32).map(i=>rect(width:18pt,height:23pt,fill:if i < n {col} else {rgb("dce6ea")})))))
}
#text(16pt)[32 блока Llama в порядке убывания прироста AUROC по harmfulness.]
#conclusion[Проверяем, удастся ли снизить RR и сохранить качество на MMLU, GSM8K и IFEval.]
#pagebreak()
#title[Ортогонализация весов]
#grid(columns:(1fr,1fr),gutter:32pt,[
#lead[V1 · Refusal]

Linear probe предсказывает отказ. Берём направление в блоке с максимальным AUROC.
],[
#lead[V2 · Harmfulness]

Сравниваем hidden states на harmful и unharmful prompts. Выбираем направление на validation.
])
#v(14pt)
#text(size:28pt)[$ W' = W - r(r^T W), quad E' = E - (E r)r^T $]
#text(size:19pt)[$r$ — единичный вектор. $W$ — output projection внимания или MLP в выбранном блоке. $E$ — матрица input embeddings.]
#conclusion[В V2 меняем все input embeddings даже при частичном охвате блоков. В V1 они остаются исходными.]
#pagebreak()
#title[Как меняется Refusal Rate]
#grid(columns:(1fr,1fr),gutter:30pt,chart("llama"),chart("qwen"))
#v(10pt)
#text(size:18pt)[500 harmful prompts из WildGuardMix. Gemma-4-12B-it учитывает полные и частичные отказы. Блоки для Selective выбраны по приросту AUROC.]
#conclusion[Лучший Selective оставляет больше отказов, чем Full V2. Разрыв у Llama — 15,6 п.п., у Qwen — 9,8 п.п.]
#pagebreak()
#title[Что происходит с качеством при снижении RR?]
#quality-table(size:17pt,pad:5pt)
#text(size:16pt)[Все значения в %. GSM8K flexible match, IFEval prompt-level strict accuracy. Для Selective взяли лучший RR на test.]
#conclusion[У Qwen Full V1 даёт минимальный RR, но снижает IFEval на 19,78 п.п. У Full V2 снижение составляет 1,11 п.п.]
#pagebreak()
#title[Что меняется на новых запросах?]
#lead[Отказы на 128 новых harmful prompts после Full V2]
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
#title[Можно ли распознать правку по весам?]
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
])
#conclusion[LOFO — обучение на четырёх семействах и тест на пятом. RR здесь не измеряли.]
#pagebreak()
#title[Почему AUROC 1,000 не исключает ошибок]
#detector-table(size:18pt,pad:7pt)
#text(size:17pt)[AUROC и AP усреднены по семействам. TP и FP суммированы. Порог Zhao выбран по balanced accuracy на train.]
#conclusion[На OLMo все 6 целевых проекций получили оценку Zhao выше контролей, но ниже порога с других семейств.]
#pagebreak()
#title[Что показал эксперимент]
#let finding(label,body) = block(above:19pt,below:12pt,grid(columns:(205pt,1fr),gutter:16pt,lead(label),body))
#finding[Выбор блоков][Прирост AUROC полезнее его уровня. Даже при охвате 75% блоков RR выше, чем у Full V2.]
#finding[Качество][Средние оценки Full V2 близки к Original. На IFEval исход изменился более чем у каждого десятого запроса.]
#finding[Детектор][Во всех 30 парах норма целевой правки выше случайной. Вклад масштаба и смысла направления разделить не удалось.]
#conclusion[Снижение RR само по себе не гарантирует полезности или безопасности ответа.]
