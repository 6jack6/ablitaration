#import "theme.typ": ink, teal, pale, fixed, gridtable

// Remove floating-point noise at half-way values before formatting fold means.
#let metric(value) = fixed(calc.round(value, digits: 12), 3)
#let comparison = json(bytes(sys.inputs.at("bracket")))
#let modes = (
  ("old", "Пилот"), ("low", "Low"), ("high", "High"),
  ("bracket", "Low + High"), ("frozen", "Frozen"), ("expanded", "Expanded"),
)
#let methods = (
  ("d1_lr", "D1 LR"), ("d1_zero_frac_lr", "D1 Zero"),
  ("d2_lr", "D2 LR"), ("d2_zhao", "D2 Zhao"), ("d2_norm", "D2 Norm"),
)

// Each panel uses a common zero-to-one scale. The frozen and refit rows share a test set.
#let comparison-chart(method, size: 10pt) = {
  set text(size: size)
  let bar(value, color) = grid(
    columns: (1fr, 3em), gutter: .55em, align: horizon,
    block(width: 100%, fill: pale, block(width: value * 100%, height: .85em, fill: color)),
    text(weight: "bold", metric(value)),
  )
  let cells = ([*Режим*], [*ROC-AUC*], [*Balanced accuracy*])
  for (key, label) in modes {
    let row = comparison.at(key).lofo.macro.overall.at(method)
    cells += (label, bar(row.roc_auc, ink), bar(row.balanced_accuracy, teal))
  }
  grid(columns: (6.2em, 1fr, 1fr), column-gutter: 1em, row-gutter: .52em,
       align: horizon, ..cells)
}

#let summary-table(selected) = {
  let cells = ("Метод", "Режим", "ROC-AUC", "BA", "TP", "FP", "FP O", "FP P", "FP R")
  for (method, name) in methods {
    for (key, label) in modes.filter(pair => selected.contains(pair.first())) {
      let result = comparison.at(key).lofo
      let row = result.macro.overall.at(method)
      let errors = result.fp_by_variant.at(method)
      let o = errors.O.fp
      let p = errors.P.fp
      cells += (name, label, metric(row.roc_auc), metric(row.balanced_accuracy),
                str(row.tp), str(row.fp), str(o), str(p), str(row.fp - o - p))
    }
  }
  gridtable((1.4fr, 1.8fr, 1.5fr, 1fr, .7fr, .7fr, .9fr, .9fr, .9fr), cells, size: 9pt, pad: 4pt)
}

#let family-table(method) = {
  let cells = ("Семейство",)
  for (_, label) in modes { cells.push(label) }
  for (family, label) in (("llama","Llama"), ("qwen","Qwen"), ("mistral","Mistral"),
                          ("olmo","OLMo"), ("granite","Granite")) {
    cells.push(label)
    for (key, _) in modes {
      let fold = comparison.at(key).lofo.folds.find(f => f.family == family)
      let row = fold.groups.overall.at(method)
      cells.push(metric(row.roc_auc) + " / " + metric(row.balanced_accuracy))
    }
  }
  gridtable((1.1fr,) + (1fr,) * modes.len(), cells, size: 8.5pt, pad: 3.5pt)
}
