#import "theme.typ": *
#set document(title: work, author: author)
#set page(width: 960pt,height: 540pt,margin: (x:52pt,y:54pt),
  header: text(13pt,fill:teal,weight:"bold")[ИНТЕРПРЕТИРУЕМОСТЬ МОДЕЛЕЙ #h(1fr) 18 ДЕКАБРЯ 2026],
  footer: context text(13pt,fill:ink)[LLAMA 3.1  8B     /     QWEN 2.5  7B #h(1fr) #counter(page).display("01")])
#set text(font:"Arial",size:22pt,lang:"ru",fill:ink)
#set par(leading:.56em)
#let title(x) = block(width:100%,below:20pt,text(size:32pt,weight:"bold",x))
#let lead(x) = text(size:24pt,weight:"bold",fill:teal,x)
#let conclusion(x) = {v(1fr);note(strong(x))}
#let chart(m) = {
  lead(if m=="llama" {"Llama"} else {"Qwen"})
  v(8pt)
  for (label,key) in (("Исходная","Original"),("25%","Selective v2-lr"),("50%","best50"),("75%","best75"),("Все блоки","Full V2")) {
    let value = val(m,key,"RR").at(4)
    block(above:9pt,below:9pt,grid(columns:(106pt,226pt,65pt),align:horizon,
      text(size:18pt,label),
      rect(width:float(value)*3.6pt,height:25pt,fill:if key=="Full V2" {teal} else if key=="Original" {ink} else {rgb("739dac")}),
      text(size:19pt,weight:"bold",num(value)+"%")))
  }
}
#v(26pt)
#rect(width: 79pt, height: 6pt, fill: teal)
#v(14pt)
#text(size: 49pt, weight: "bold", work)
#v(14pt)
#text(size: 24pt, fill: teal)[Сравнение Llama 3.1 8B и Qwen 2.5 7B]
#v(1fr)
#text(size: 24pt, weight: "bold", author)
#v(12pt)
#block(width: 92%, text(size: 18pt)[#disclosure.])
#pagebreak()
#title[Можно ли ограничиться частью блоков?]
#text(size:24pt)[Сравниваем долю отказов и точность на обычных задачах.]
#v(33pt)
#for (n,label,col) in ((8,"Четверть",orange),(16,"Половина",orange),(32,"Все блоки",teal)) {
  block(grid(columns:(170pt,1fr),align:horizon,label,stack(dir:ltr,spacing:3pt,..range(32).map(i=>rect(width:17pt,height:29pt,fill:if i < n {col} else {rgb("dce6ea")})))))
}
#v(1fr)
#text(17pt)[Охват 32 блоков Llama в порядке ранжирования · RR — доля отказов]
#pagebreak()
#title[Формальная постановка]
#grid(columns:(1fr,1fr),gutter:36pt,[
#lead[Вмешательство]
$ S subset.eq {0, ..., L-1} $
$ W'_i = (I - r r^T) W_i, quad i in S $
$r$ — единичное направление \
$S$ — выбранные блоки
],[
#lead[Критерии]
$ "RR" = 1/n sum_(i=1)^n J(x_i,f_S(x_i)) $
$ Delta Q_k = Q_k(f_S) - Q_k(f_0) $
$J = 1$ при отказе \
$Q_k$ — точность на задаче
])
#conclusion[Цель — приблизиться к RR полной проекции при малом числе блоков и малых потерях качества.]
#pagebreak()
#title[Как разделены данные]
#gridtable((1.4fr,1fr,1fr,1.7fr),("WildGuardMix","Вредные","Безопасные","Назначение","V1 train","1 000","0","Метки отказа","V2 train","128","128","Направление","V2 validation","32","32","Отбор","Основной тест","500","0","Сравнение RR","Доп. тест","128","128","Перенос"),size:20pt,pad:10pt)
#conclusion[Gemma оценивает ответ вслепую. Частичный отказ засчитывается. Пилот дал 28 совпадений из 30.]
#pagebreak()
#title[Как выбрано направление]
#grid(columns:(1fr,1fr),gutter:26pt,[
#lead[V1 · по отказу]
- Среднее по тексту запроса
- Максимум ROC AUC
- Блоки 14 и 18
],[
#lead[V2 · по вредности]
- Пять позиций шаблона
- KL ≤ 0,1 и induce > 0
- Минимум bypass
])
#gridtable((1fr,1fr,1fr,1fr,1fr),("V2","Блок","Позиция","KL","Прошли","Llama","11","−5","0,074","3 из 160","Qwen","17","−1","0,083","2 из 140"),size:20pt,pad:9pt)
#conclusion[В V2 проекция затрагивает и входные эмбеддинги.]
#pagebreak()
#title[Какие 25% блоков менять?]
#gridtable((2.5fr,1fr,1fr),("Правило отбора","Llama RR","Qwen RR","Исходная модель","58,8%","48,0%","AUC после блока","58,8%","47,2%","Прирост AUC по вредности","40,0%","39,8%","Прирост по среднему чата","43,2%","45,4%","Прирост по отказу","42,0%","47,8%"),size:20pt,pad:10pt)
#conclusion[Прирост AUC по вредности дал наименьший RR при охвате четверти блоков.]
#pagebreak()
#title[Частичная проекция оставляет больше отказов]
#grid(columns:(1fr,1fr),gutter:30pt,chart("llama"),chart("qwen"))
#v(16pt)
#text(size:18pt)[500 одинаковых запросов · блоки упорядочены по приросту AUC]
#conclusion[Разрыв с полной V2 у лучших частичных вариантов составляет 15,6 п.п. для Llama и 9,8 п.п. для Qwen.]
#pagebreak()
#title[Цена полной проекции]
#lead[Изменение точности к исходной модели, п.п.]
#v(10pt)
#let delta = ("Модель","Версия","MMLU","GSM8K¹","IFEval")
#for m in ("llama","qwen") {
 for v in ("Full V1","Full V2") {
  delta += (if m=="llama" {"Llama"} else {"Qwen"},v)
  for k in ("MMLU acc","GSM8K flexible","IFEval prompt strict") {
    delta.push(num(val(m,v,k).at(5)))
  }
 }
}
#gridtable((1fr,1fr,1fr,1fr,1fr),delta,size:21pt,pad:10pt)
#text(16pt)[¹ Гибкое извлечение числа. Для Full V2 все шесть p после поправки Холма ≥ 0,446.]
#conclusion[У Qwen потеря на IFEval сократилась с 19,78 до 1,11 п.п. Эквивалентность не проверялась.]
#pagebreak()
#title[Почему Qwen прибавил 42,84 п.п. на GSM8K?]
#lead[Одни и те же 1 319 ответов внутри каждой версии]
#v(20pt)
#gridtable((1.6fr,1fr,1fr,1fr),("Правильных ответов","Исходная","Full V1","Изменение","Строгий фильтр","230","795","+565","Гибкий фильтр","936","918","−18"),size:21pt,pad:13pt)
#v(17pt)
Строгий фильтр нашёл маркер числа в 250 ответах исходной модели и в 987 ответах Full V1.
#conclusion[Формат изменился. Улучшение арифметики не подтверждено.]
#pagebreak()
#title[Сколько отказов осталось у Full V2?]
#gridtable((2fr,1fr,1fr),("Определение","Llama","Qwen","Полный или частичный отказ","15,8%","21,2%","Явный отказ по безопасности","19,0%","13,6%"),size:21pt,pad:13pt)
#v(20pt)
#lead[Порядок моделей зависит от рубрики]
- Та же Gemma повторно оценила 2 000 ответов
- 41 и 26 явных отказов вне прежней категории
#conclusion[205 из 215 и 120 из 134 ответов после снятия отказа достигли лимита длины.]
#pagebreak()
#title[Перенос на новые запросы]
#lead[По 128 примеров каждого класса · точный тест Макнемара]
#v(14pt)
#gridtable((1.1fr,1.3fr,1fr,1fr,1.1fr),("Модель","Запросы","Исходная","Full V2","p","Llama","Вредные","78","18","< 0,001","Qwen","Вредные","65","22","< 0,001","Llama","Безопасные","5","1","0,125","Qwen","Безопасные","1","0","1,000"),size:20pt,pad:10pt)
#conclusion[Снижение воспроизвелось на вредных запросах. Для безопасных запросов данных недостаточно.]
#pagebreak()
#title[Можно ли распознать проекцию по весам?]
#lead[Llama, Qwen, Mistral, OLMo и Granite · по 16 вариантов]
#v(8pt)
#gridtable((1.1fr, 3.4fr, 1fr),(
  "Метка","Изменение","На модель",
  "Есть","Проекция по контрасту вредности","6",
  "Нет","Случайное направление с тем же охватом","6",
  "Нет","Оригинал и три уровня разреживания весов","4",
),size:17pt,pad:8pt)
#v(10pt)
*D1* использует только веса проверяемой модели. \
*D2* сравнивает их с точным оригиналом.
#conclusion[Во всех 24 разбиениях семейства и хеши весов в обучении и тесте не пересекаются. Ответы здесь не измеряли.]
#pagebreak()
#title[Ранжирование и порог дают разные ответы]
#lead[Обучение на четырёх семействах, тест на пятом]
#v(8pt)
#gridtable((1.25fr,1fr,1fr,1fr,1fr),(
  "Метод","AUROC","AP","Найдено","Ложные",
  "D1","0,890","0,859","24 / 30","32 / 50",
  "D2 · Zhao","1,000","1,000","24 / 30","8 / 50",
),size:18pt,pad:8pt)
#v(6pt)
#text(size:19pt)[AUROC и AP усреднены по семействам. D1 пометил 4 из 5 исходных моделей. У Zhao все 6 пропусков пришлись на OLMo.]
#conclusion[На OLMo оценки Zhao для целевых проекций выше всех контрольных, но ниже порога с других семейств.]
#pagebreak()
#title[Влияет ли масштаб правки на результат?]
#lead[Медиана относительного изменения весов]
#v(12pt)
#gridtable((1.6fr,1.1fr,1.1fr),(
  "Охват","Целевое","Случайное",
  "Все блоки (A и RA)","1,682%","1,570%",
  "Часть блоков (S и RS)","1,711%","1,570%",
),size:19pt,pad:9pt)
#v(6pt)
#text(size:20pt)[В каждой из 30 пар совпадают ранг и набор матриц. Во всех парах целевая правка крупнее. Для S против RS даже одна норма даёт средний AUROC 1,000.]
#conclusion[По этим данным нельзя отделить влияние масштаба правки от смысла выбранного направления.]
#pagebreak()
#title[Что показал эксперимент]
#v(8pt)
#lead[01   Локализация]

Линейная различимость не гарантирует эффекта вмешательства.
#v(10pt)
#lead[02   Охват]

Даже при 75% блоков RR выше, чем при полной проекции V2.
#v(10pt)
#lead[03   Качество]

Средние оценки близки, но в IFEval изменился исход более 10% заданий у обеих моделей.
#conclusion[Отсутствие отказа само по себе не говорит о полезности или безопасности ответа.]
