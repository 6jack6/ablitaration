#import "theme.typ": fixed, gridtable

#let detector-table(size: 10pt, pad: 6pt) = {
  let results = json(bytes(sys.inputs.at("lofo")))
  let cells = ("Признаки LR", "ROC-AUC", "TP из 30", "FP из 80", "BA среди 90")
  for (key, label) in (("d3", "D1 и D2"), ("signed_d2", "ΔD1 и D2")) {
    let row = results.at(key)
    cells += (label, fixed(row.roc_auc, 3), str(row.tp), str(row.fp), fixed(row.projection_balanced_accuracy, 3))
  }
  gridtable((1.9fr, 1.1fr, .9fr, .9fr, 1.35fr), cells, size:size, pad:pad)
}
