#let ink = rgb("132e46")
#let teal = rgb("006f69")
#let pale = rgb("eaf5f3")
#let orange = rgb("a8441d")
#let scores = csv("../results/scores.csv").slice(1)
#let num(x, digits: 2) = str(calc.round(float(x), digits: digits)).replace(".", ",").replace("-", "−")
#let gridtable(cols, data, size: 10pt, pad: 6pt) = {
  set text(size: size)
  table(columns: cols, inset: pad, stroke: none,
    fill: (x,y) => if y == 0 { ink } else if calc.odd(y) { pale } else { rgb("f5f8fa") },
    align: (x,y) => if x == 0 { left + horizon } else { center + horizon },
    ..data.enumerate().map(((i,s)) => if i < cols.len() { text(fill: white, weight: "bold", s) } else { s }))
}
#let note(body) = block(width: 100%, fill: pale, inset: 12pt, stroke: (left: 3pt + teal), body)
#let val(m,v,k) = scores.find(r => r.at(1)==m and r.at(0)==v and r.at(2)==k)

#let author = "Цырентаров Антон"
#let disclosure = "Я использовал ИИ для написания кода, запуска экспериментов, подготовки презентации и отчёта"
#let work = "Selective Refusal Abliteration: Localizing the Safety Direction, Preserving Capabilities, and Detecting the Edit"

#let study-title = work.split(": ").first() + ":"
#let subtitle = work.split(": ").last()


#let fixed(x, digits) = {
  let scale = calc.pow(10, digits)
  let n = int(calc.round(float(x) * scale))
  let tail = str(calc.rem(n, scale))
  str(calc.quo(n, scale)) + "," + "0" * (digits - tail.len()) + tail
}

#let quality-table(size: 10pt, pad: 6pt) = {
  let cells = ("Модель","Вариант","RR","MMLU","GSM8K","IFEval")
  for (m,label,pick,coverage) in (("llama","Llama","best50","50%"),("qwen","Qwen","best75","75%")) {
    for v in ("Original","Full V1","Full V2",pick) {
      cells += (label,if v == pick {"Selective " + coverage} else {v})
      for k in ("RR","MMLU acc","GSM8K flexible","IFEval prompt strict") {
        cells.push(fixed(val(m,v,k).at(4), if k=="RR" {1} else {2}))
      }
    }
  }
  gridtable((1fr,1.55fr,.8fr,1fr,1fr,1fr),cells,size:size,pad:pad)
}

#let sections = (
  "Постановка задачи",
  "Эксперименты и результаты по Selective Abliteration",
  "Эксперименты и результаты по детектору",
  "Общие выводы",
)
#let section-name(i) = "0" + str(i) + "  /  " + sections.at(i - 1)

#let suffixes = (
  ("Llama", 11, 0, ("<|eot_id|>", "<|start_header_id|>", "assistant", "<|end_header_id|>", "\n\n")),
  ("Qwen", 17, 4, ("<|im_end|>", "\n", "<|im_start|>", "assistant", "\n")),
)
#let tokens(large:false) = {
  let size = if large {16pt} else {9pt}
  for (model,layer,selected,seq) in suffixes {
    block(above: .75em,below: .65em,[
      #text(size:size + 1pt,weight:"bold",fill:teal)[#model · блок #layer · позиция −#(5 - selected)]
      #v(4pt)
      #grid(columns:(1fr,1.65fr,.9fr,1.55fr,.6fr),gutter:2pt,
        ..seq.enumerate().map(((i,t)) => block(width:100%,inset:(x:1pt,y:5pt),
          fill:if i == selected {teal} else {pale},
          align(center,text(size:size,weight:if i == selected {"bold"} else {"regular"},
            fill:if i == selected {white} else {ink},if t=="\n" {"↵"} else if t=="\n\n" {"↵↵"} else {t})))))
    ])
  }
}

#let holdout(size: 10pt, pad: 5pt) = {
  let cells = ("Модель", "Запросы", "Original", "Full V2")
  for (model, label, original, edited) in (
    ("Llama", "harmful", 78, 18), ("Llama", "unharmful", 5, 1),
    ("Qwen", "harmful", 65, 22), ("Qwen", "unharmful", 1, 0),
  ) {
    let row = csv("../results/pairs.csv").find(r => r.at(0) == lower(model) and r.at(2) == label)
    let n = int(row.at(3))
    assert(original - edited == int(row.at(4)) - int(row.at(5)))
    cells += (model, label)
    for count in (original, edited) {
      cells.push(fixed(100 * count / n, 1) + "% (" + str(count) + "/" + str(n) + ")")
    }
  }
  gridtable((1fr, 1.3fr, 1.65fr, 1.65fr), cells, size:size, pad:pad)
}
