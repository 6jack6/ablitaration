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
#let metrics = ("MMLU acc","GSM8K strict","GSM8K flexible","IFEval prompt strict")
#let names = ("MMLU","GSM-S","GSM-F","IFEval")
#let val(m,v,k) = scores.find(r => r.at(1)==m and r.at(0)==v and r.at(2)==k)
#let short(x) = if x == "Selective v2-lr" { "ΔAUC 25%" } else if x == "lr_auc" { "AUC 25%" } else { x }

#let author = "Цырентаров Антон"
#let disclosure = "ИИ использовался для написания кода, запуска экспериментов, подготовки презентации и отчёта"
#let work = "Избирательная абляция направления отказа"
