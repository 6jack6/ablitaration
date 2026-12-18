#import "theme.typ": fixed, gridtable

#let detector-table(size: 10pt, pad: 6pt) = {
  let results = json(bytes(sys.inputs.at("detector")))
  let cells = ("Вход LR", "LOFO ROC-AUC", "LOFO BA", "Strict ROC-AUC", "Strict BA")
  let methods = (("signed_d2", "D1"), ("delta", "D2"), ("signed_d2_delta", "D1 + D2"))
  for (key, label) in methods {
    cells.push(label)
    for split in ("lofo", "strict") {
      let row = results.at(split).at(key)
      for metric in ("roc_auc", "balanced_accuracy") {
        let best = methods.all(m => row.at(metric) >= results.at(split).at(m.first()).at(metric))
        let value = fixed(row.at(metric), 3)
        cells.push(if best { strong(value) } else { value })
      }
    }
  }
  gridtable((1fr, 1.55fr, 1fr, 1.55fr, 1fr), cells, size:size, pad:pad)
}
