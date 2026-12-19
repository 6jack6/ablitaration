#import "theme.typ": fixed, gridtable

#let depth-table() = {
  let results = json(bytes(sys.inputs.at("depth")))
  let pair(key) = {
    let row = results.at(key)
    fixed(row.roc_auc, 3) + " / " + fixed(row.balanced_accuracy, 3)
  }
  let cells = ("Профиль D2", "Оба профиля", "Только E₁", "Только энергия")
  cells += ("Исходный D2", pair("baseline"), "—", "—")
  cells += ("E₁ также на краях", "—", pair("edges"), "—")
  for (key, label) in (
    ("k1", "Вся сеть"),
    ("k2", "2 части"),
    ("k3", "Единые трети"),
    ("k4", "4 части"),
    ("k5", "5 частей"),
    ("k8", "8 частей"),
    ("leg2", "Лежандр до P2"),
    ("leg4", "Лежандр до P4"),
  ) {
    cells += (label, pair(key), pair(key + "_e1_only"), pair(key + "_energy_only"))
  }
  gridtable((1.34fr, 1fr, 1fr, 1.08fr), cells, size:9.5pt, pad:5pt)
}

#let detector-table(size:10pt, pad:6pt) = {
  let base = json("../results/delta_summary.json").lofo.macro.overall
  let depth = json("../results/depth.json")
  let cells = ("Детектор", "ROC-AUC", "BA", "TP из 30", "FP из 80")
  for (label, data, highlight) in (
    ("E₁ · по Hurtado", base.e1, ""),
    ("D1", base.signed_d2, ""),
    ("D2", base.delta, ""),
    ("D1 + D2", base.signed_d2_delta, ""),
    ("D1 + D2 · единые трети", depth.at("D1+D2").variants.k3.macro.overall, "roc_auc"),
    ("D2 · Лежандр P₀–P₄", depth.D2.variants.leg4.macro.overall, "balanced_accuracy"),
  ) {
    let metric(key) = {
      let value = fixed(data.at(key), 3)
      if key == highlight { text(weight:"bold", fill:rgb("006f69"), value) } else { value }
    }
    cells += (label, metric("roc_auc"), metric("balanced_accuracy"), str(data.tp), str(data.fp))
  }
  gridtable((2.7fr,1.1fr,.85fr,1fr,1fr), cells, size:size, pad:pad)
}
