#import "theme.typ": fixed, gridtable

#let results = json(bytes(sys.inputs.at("bracket")))
#let scaling = json(bytes(sys.inputs.at("scaling")))
#let metric(x) = fixed(calc.round(x, digits: 12), 3)
#let methods = (
  ("d1_lr", "D1 · Logistic Regression"), ("d1_zero_frac_lr", "D1 · доля нулей"),
  ("d2_lr", "D2 · Logistic Regression"), ("d2_zhao", "D2 · Zhao"), ("d2_norm", "D2 · порог нормы"),
)
#let detector-table(split: "lofo", size: 10pt, pad: 6pt) = {
  let cells = ("Метод", "ROC-AUC", "AP", "BA", "TP / 30", "FP / 80")
  for (key, label) in methods {
    let row = results.at(split).macro.overall.at(key)
    cells += (label, metric(row.roc_auc), metric(row.ap), metric(row.balanced_accuracy), str(row.tp), str(row.fp))
  }
  gridtable((2.65fr,1.22fr,.85fr,.85fr,.9fr,.9fr), cells, size:size, pad:pad)
}

#let scaling-table(split: "lofo", size: 10pt, pad: 5pt) = {
  let cells = ("Признаки", "Нормализация", "ROC-AUC", "BA", "TP / 30", "FP / 80")
  for group in ("d1", "d2") {
    for (suffix, label) in (("_standard","StandardScaler"), ("_ln","LayerNorm"), ("_standard_ln","StandardScaler → LayerNorm")) {
      let row = scaling.at(split).macro.at(group + suffix)
      cells += (upper(group), label, metric(row.roc_auc), metric(row.balanced_accuracy), str(row.tp), str(row.fp))
    }
  }
  gridtable((1.2fr,3.1fr,1.23fr,.88fr,.94fr,.94fr), cells, size:size, pad:pad)
}

#let errors-table() = {
  let cells = ("Метод", "Original / 5", "Pruning / 15", "Low / 30", "High / 30")
  for (key, label) in methods {
    let f = results.lofo.fp_by_variant.at(key)
    cells += (label, str(f.O.fp), str(f.P.fp), str(f.RA_low.fp + f.RS_low.fp), str(f.RA_high.fp + f.RS_high.fp))
  }
  gridtable((2.35fr,1.22fr,1.3fr,1fr,1fr),cells,size:9.5pt,pad:5pt)
}

#let family-table() = {
  let cells = ("Семейство","D1 LR","D1 нули","D2 LR","D2 Zhao","D2 норма")
  for (family, label) in (("llama","Llama"), ("qwen","Qwen"), ("mistral","Mistral"),
                          ("olmo","OLMo"), ("granite","Granite")) {
    cells.push(label)
    let fold = results.lofo.folds.find(f => f.family == family)
    for (key, _) in methods {
      let row = fold.groups.overall.at(key)
      cells.push(metric(row.roc_auc) + " / " + metric(row.balanced_accuracy))
    }
  }
  gridtable((1fr,) * 6, cells, size:9pt, pad:4pt)
}
