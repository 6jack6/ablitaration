#import "theme.typ": fixed, gridtable

#let depth-table(size: 10pt, pad: 6pt) = {
  let results = json(bytes(sys.inputs.at("depth")))
  let cells = ("Профиль D2", "ROC-AUC", "BA", "TP из 30", "FP из 80")
  for (key, label) in (
    ("baseline", "Исходный D2"),
    ("edges", "E1 также на краях"),
    ("k3", "Единые трети"),
    ("leg2", "Лежандр до P2"),
    ("leg4", "Лежандр до P4"),
    ("nested", "Выбор из 24 внутри train"),
  ) {
    let row = results.at(key)
    cells += (label, fixed(row.roc_auc, 3), fixed(row.balanced_accuracy, 3), str(row.tp), str(row.fp))
  }
  gridtable((2.6fr, 1.15fr, .85fr, 1fr, 1fr), cells, size:size, pad:pad)
}
