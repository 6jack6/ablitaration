#import "theme.typ": fixed, gridtable

#let detector-table(size: 10pt, pad: 6pt) = {
  let results = json(bytes(sys.inputs.at("detector")))
  let cells = ("Вход LR", "ROC-AUC", "BA", "Найдено из 30", "Ложные срабатывания из 80")
  for (key, label) in (("signed_d2", "D1"), ("delta", "D2"), ("signed_d2_delta", "D1 + D2")) {
    let row = results.at(key)
    cells += (label, fixed(row.roc_auc, 3), fixed(row.balanced_accuracy, 3), str(row.tp), str(row.fp))
  }
  gridtable((1fr, 1.1fr, .8fr, 1.4fr, 2.45fr), cells, size:size, pad:pad)
}
