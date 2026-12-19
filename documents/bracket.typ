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
