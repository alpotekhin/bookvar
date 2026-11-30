---
title: Word2Vec, GloVe и распределительные представления
type: textbook-chapter
status: canonical
last_updated: 2026-11-30
source_language: mixed
reference_terms:
  - label: "Таблица embeddings и обучающий сигнал"
    label_en: "Embedding lookup and its training signal"
    anchor: emb-lookup
  - label: "Контекстное сходство и соседство"
    label_en: "Context similarity versus co-occurrence"
    anchor: emb-contexts
  - label: "Направленные пары и матрица соседств"
    label_en: "Directed pairs and co-occurrence counts"
    anchor: emb-counts
  - label: "PMI, PPMI и редкие пары"
    label_en: "PMI, PPMI and rare pairs"
    anchor: emb-pmi
  - label: "Усечённый SVD и ошибка восстановления"
    label_en: "Truncated SVD and reconstruction error"
    anchor: emb-svd
  - label: "Skip-gram, полный softmax и градиенты"
    label_en: "Skip-gram, full softmax and gradients"
    anchor: emb-skipgram
  - label: "CBOW, среднее и повторные ID"
    label_en: "CBOW, averaging and repeated IDs"
    anchor: emb-cbow
  - label: "Случайный радиус окна и вес расстояния"
    label_en: "Random context radius and distance weighting"
    anchor: emb-dynamic-window
  - label: "SGNS и бинарная цель"
    label_en: "SGNS and its binary objective"
    anchor: emb-sgns
  - label: "SGNS: обновление обеих таблиц"
    label_en: "SGNS update of both parameter tables"
    anchor: emb-sgns-step
  - label: "Шум в степени 3/4 и subsampling"
    label_en: "Three-quarter noise weights and subsampling"
    anchor: emb-noise
  - label: "Отбрасывание контекстных слов из шума"
    label_en: "Context-dependent rejection of noise words"
    anchor: emb-filtered-noise
  - label: "Оптимум SGNS и сдвинутая PMI"
    label_en: "SGNS optimum and shifted PMI"
    anchor: emb-sgns-pmi
  - label: "Hierarchical softmax и вероятности путей"
    label_en: "Hierarchical softmax and path probabilities"
    anchor: emb-hierarchical
  - label: "Бинарные метки, padding и усреднение"
    label_en: "Binary labels, padding and reduction"
    anchor: emb-batch-masks
  - label: "GloVe: отношения вероятностей и log-count"
    label_en: "GloVe probability ratios and log-counts"
    anchor: emb-glove-ratios
  - label: "GloVe: веса, смещения и градиенты"
    label_en: "GloVe weights, biases and gradients"
    anchor: emb-glove-loss
  - label: "Косинус, аналогии и неединственность геометрии"
    label_en: "Cosine, analogies and non-unique geometry"
    anchor: emb-geometry
  - label: "Intrinsic и extrinsic оценка embeddings"
    label_en: "Intrinsic and extrinsic embedding evaluation"
    anchor: emb-evaluation
  - label: "Многозначность статических embeddings"
    label_en: "Polysemy in static embeddings"
    anchor: emb-polysemy
  - label: "fastText, фрагменты и OOV"
    label_en: "fastText subwords and out-of-vocabulary words"
    anchor: emb-fasttext
  - label: "Контекстные состояния и слои BERT"
    label_en: "Contextual states and BERT layers"
    anchor: emb-contextual
  - label: "Weight tying и экономия параметров"
    label_en: "Weight tying and parameter counts"
    anchor: emb-tying
  - label: "Два пути градиента общей таблицы"
    label_en: "Two gradient paths through tied embeddings"
    anchor: emb-tying-gradient
  - label: "Почему поисковый embedding требует отдельного обучения"
    label_en: "Why retrieval embeddings need their own training"
    anchor: emb-retrieval
primary_sources:
  - https://github.com/d2l-ai/d2l-en/blob/23d7a5aecceee57d1292c56e90cce307f183bb0a/chapter_natural-language-processing-pretraining/word-embedding-dataset.md
  - https://arxiv.org/abs/1301.3781
  - https://arxiv.org/abs/1310.4546
  - https://aclanthology.org/D14-1162/
  - https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html
  - https://arxiv.org/abs/1607.04606
  - https://github.com/facebookresearch/fastText/blob/5b5943c118b0ec5fb9cd8d20587de2b2d3966dfe/src/fasttext.cc
  - https://github.com/openai/gpt-2/blob/e5c5054474f583d6d9499624649353995d63c70a/src/model.py
previous: "[[00 Учебник/03 Языковое моделирование/01a Исправление опечаток по контексту]]"
next: "[[02 Areas/ML & DL/00 Учебник/02 Представление текста и токенизация/02 BPE, WordPiece и Unigram]]"
---

# Word2Vec, GloVe и распределительные представления

В строках `кот спит` и `пёс спит` у `кот` и `пёс` общий
сосед. Сами эти слова рядом не стоят, но их окружения похожи.
Это можно измерить: записать в строку каждого слова счётчики
его соседей и сравнить строки. В Skip-gram, одном из вариантов Word2Vec,
оба слова учатся предсказывать общего соседа. GloVe сначала суммирует
наблюдения, а затем подбирает векторы по счётчикам.

Здесь контекстом будут слова в окне вокруг выбранной позиции.
Можно было бы считать контекстом весь документ или соседей
по синтаксическому дереву. Это изменило бы наблюдения ещё до обучения.

<a id="1-почему-номера-слов-недостаточно"></a>
<a id="emb-lookup"></a>

## ID слова и его вектор

Если словам `кот`, `пёс` и `трактор` присвоены номера 421, 918 и 107,
разности между этими числами ничего не говорят о сходстве слов.
У разных one-hot векторов скалярное произведение равно нулю,
а евклидово расстояние равно $\sqrt2$ независимо от того,
какие слова они обозначают.

Обучаемая таблица $E\in\mathbb R^{V\times d}$ хранит
по $d$ вещественных параметров для каждого из $V$ слов:

$$
v_w=E[\mathrm{id}(w)].
$$

Выбор строки и накопление градиентов разобраны в главе
[[02 Areas/ML & DL/00 Учебник/02 Представление текста и токенизация/01 Представление текста числами|о числовом представлении текста]].
Если строки инициализированы случайно, начальное сходство
векторов не связано с употреблением слов. Оно меняется,
когда строки получают градиенты от обучающих примеров.

В [[02 Areas/ML & DL/00 Учебник/03 Языковое моделирование/01 Вероятность текста и next-token prediction#nlm-head|нейронной языковой модели]]
строки обновлялись при предсказании следующего токена. Здесь пары
строятся в обе стороны: сосед может стоять слева от центрального слова.

<a id="emb-contexts"></a>
<a id="2-значение-видно-по-окружению"></a>

## Сходство окружений

Дистрибутивная гипотеза связывает сходство слов
со сходством контекстов их употребления.
Например, пропуск в `___ спит` допускает и `кот`, и `пёс`.
Если сходство повторяется во многих окружениях,
статистика корпуса позволяет сопоставить слова без ручной разметки
их значений. Такой способ рассуждения развёрнут в разделе
[Distributional Semantics курса Лены Войты](https://lena-voita.github.io/nlp_course/word_embeddings.html).

Совместная встречаемость и сходство окружений различаются.
`Кот` и `спит` образуют наблюдаемую пару, но выполняют разные роли.
`Кот` и `пёс` могут иметь похожие строки контекстов,
вообще не образуя пары друг с другом.
Антонимы тоже нередко допускают одинаковое окружение:
`вода очень холодная` и `вода очень горячая`.
Поэтому близость контекстов не равнозначна синонимии.

Радиус окна определяет, какие отношения попадут в данные.
При радиусе 1 слово взаимодействует только с ближайшими соседями;
при большем радиусе учитываются и более далёкие слова.
Если в счётчиках не различать стороны окна, сосед слева
и тот же сосед справа дадут одинаковый вклад. Увеличение
размерности векторов не вернёт утраченный порядок.

<a id="3-самый-прямой-способ--посчитать-соседей"></a>

## Матрица соседств

<a id="emb-counts"></a>

### От текста к матрице

Для матрицы возьмём четыре строки по два слова. Повтор
`кот спит` даст ячейку со счётчиком 2, а не только нули и единицы.

```text
кот спит
кот спит
пёс спит
пёс бежит
```

Установим радиус 1 и будем учитывать соседство в обоих направлениях.
Границы текстов не пересекаем, BOS/EOS не добавляем.
Первый текст даёт пары `(кот, спит)` и `(спит, кот)`;
его повтор даёт ещё по одному наблюдению этих же пар.

Строки матрицы $X$ соответствуют центральным словам,
столбцы — контекстным:

| Центр | кот | пёс | спит | бежит |
|---|---:|---:|---:|---:|
| кот | 0 | 0 | 2 | 0 |
| пёс | 0 | 0 | 1 | 1 |
| спит | 2 | 1 | 0 | 0 |
| бежит | 0 | 1 | 0 | 0 |

Всего $N=8$ направленных пар.
Суммы строк равны $(2,2,3,1)$; суммы столбцов здесь такие же.
Матрица симметрична из-за выбранного двустороннего окна,
а не из-за обязательного свойства любого определения контекста.

У `кот` строка $(0,0,2,0)$, у `пёс` — $(0,0,1,1)$.
Их косинусное сходство равно $2/(2\sqrt2)=1/\sqrt2$:
обе строки имеют ненулевую координату `спит`.
Строки `кот` и `спит` ортогональны,
хотя соответствующая ячейка совместного счётчика равна 2.
У первой пары слов общий сосед, у второй — соседство
друг с другом. Это разные свойства матрицы.

<details>
<summary>Как поправить счётчики на частоту и сократить число координат: PMI, PPMI и SVD</summary>

<a id="emb-pmi"></a>

### Поправка на частоту: PMI и PPMI

Сырой счётчик не показывает, насколько пара специфична.
Частое слово может встречаться рядом почти со всеми словами.
Сравним наблюдаемую долю пары с долей,
которую получили бы при независимом выборе её участников.

Обозначим $X_{w\cdot}=\sum_cX_{wc}$ и
$X_{\cdot c}=\sum_wX_{wc}$.
Тогда

$$
\begin{gathered}
p(w,c)=X_{wc}/N,\\
p(w)=X_{w\cdot}/N,\qquad p(c)=X_{\cdot c}/N,\\
\mathrm{PMI}(w,c)
=\log\frac{p(w,c)}{p(w)p(c)}
\\
=\log\frac{X_{wc}N}{X_{w\cdot}X_{\cdot c}}.
\end{gathered}
$$

Для `пёс — бежит` доля пары равна $1/8$,
а произведение маргинальных долей — $(2/8)(1/8)=1/32$.
Отношение равно 4, PMI равна $\log4\approx1{,}3863$.
Для `пёс — спит` отношение равно $4/3$,
PMI — $\log(4/3)\approx0{,}2877$.
При одинаковом счётчике 1 менее частый контекст `бежит`
создаёт более сильную ассоциацию.

Если пара встречается реже независимого ожидания, PMI отрицательна.
PPMI оставляет только положительную часть:

$$
\mathrm{PPMI}(w,c)=\max(0,\mathrm{PMI}(w,c)).
$$

При нулевом счётчике несглаженная PMI равна $-\infty$,
а PPMI принимают равной нулю.
Если вся строка или столбец пусты, условное сравнение не определено:
такие элементы нужно исключить или отдельно задать сглаживание.
У нас все четыре слова наблюдались, поэтому пустых маргинальных сумм нет.

PMI может сильно выделять случайные редкие пары.
Большое значение на одном наблюдении не доказывает устойчивой связи.
Выбор корпуса, минимальной частоты и сглаживания остаётся частью метода.

<a id="emb-svd"></a>

### Сжатие матрицы

При словаре из $100\,000$ слов полная матрица имеет $10^{10}$ ячеек.
В float32 это 40 GB без учёта служебных данных.
Нулевые ячейки можно хранить разреженно,
но вектор длиной во весь словарь всё ещё неудобен для последующей модели.

Усечённое сингулярное разложение заменяет матрицу $M$,
например PPMI, произведением меньших матриц:

$$
\begin{gathered}
M\approx Q_d\Sigma_dR_d^\top,\\
E=Q_d\Sigma_d^{1/2},\qquad
C=R_d\Sigma_d^{1/2},\\
M_{wc}\approx E[w]^\top C[c].
\end{gathered}
$$

$Q_d$ и $R_d$ содержат по $d$ столбцов сингулярных векторов,
$\Sigma_d$ — $d$ сохранённых сингулярных значений.
Здесь множитель $\Sigma_d^{1/2}$ распределён между двумя таблицами.
Можно выбрать и другое распределение масштаба;
при одинаковом произведении геометрия отдельных таблиц может измениться.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/reviewed-source-figures-2026-11-10/reduced-svd.svg|Полное, тонкое, компактное и усечённое SVD матрицы 4 на 3. В нижней строке остаётся один столбец U, одно сингулярное значение и одна строка V*]]

*Mercurysheet, по работе Cmglee,
[Reduced Singular Value Decompositions](https://commons.wikimedia.org/wiki/File:Reduced_Singular_Value_Decompositions.svg),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
Полный SVG без изменений. В третьей строке убрали нулевое
сингулярное значение: произведение по-прежнему восстанавливает
матрицу. В нижней строке оставили только одну из двух ненулевых
компонент. У $U$ остался один столбец, у $V^*$ — одна строка;
их произведение с оставшимся значением даёт приближение ранга 1.*

В обозначениях главы $U_d$ с рисунка соответствует $Q_d$,
а $V_d^*$ для вещественной матрицы — $R_d^\top$. В
[схеме Лены Войты](https://lena-voita.github.io/nlp_course/word_embeddings.html#pre_neural)
матрица слева — именно «слово × контекст». После усечения строка
левого множителя даёт координаты слова, а столбец правого —
координаты контекста. В формулах выше оба вектора дополнительно
масштабированы через $\Sigma_d^{1/2}$.

В нашем примере четыре сингулярных значения PPMI
примерно равны $1{,}440848$, $1{,}440848$, $0{,}943693$, $0{,}943693$.
При $d=2$ каждая строка сжимается с четырёх координат до двух.
Норма ошибки восстановления составляет примерно $1{,}334583$.
Сжатие потеряло часть исходных данных; эти числа не являются
оценкой качества представлений русского языка.

```python
import numpy as np

documents = ["кот спит", "кот спит", "пёс спит", "пёс бежит"]
words = ["кот", "пёс", "спит", "бежит"]
ids = {word: i for i, word in enumerate(words)}  # Локальные ID этого примера.
X = np.zeros((4, 4), dtype=np.float64)
pairs = []
for document in documents:
    tokens = [ids[word] for word in document.split()]
    for t, center in enumerate(tokens):
        for j in range(max(0, t-1), min(len(tokens), t+2)):
            if j != t:
                context = tokens[j]
                pairs.append((center, context))
                X[center, context] += 1

assert len(pairs) == 8 and X.sum() == 8
row, col = X.sum(1), X.sum(0)
observed = X > 0
ppmi = np.zeros_like(X)
ratio = X * X.sum() / (row[:, None] * col[None, :])
ppmi[observed] = np.maximum(0, np.log(ratio[observed]))
np.testing.assert_allclose(ppmi[1, 3], np.log(4))

Q, singular, Rt = np.linalg.svd(ppmi, full_matrices=False)
E = Q[:, :2] * np.sqrt(singular[:2])
C = Rt[:2].T * np.sqrt(singular[:2])
reconstruction = E @ C.T
assert E.shape == C.shape == (4, 2)
np.testing.assert_allclose(np.linalg.norm(ppmi - reconstruction),
                           np.sqrt(np.sum(singular[2:]**2)))
print("singular =", singular)
print("reconstruction error =", np.linalg.norm(ppmi - reconstruction))
```

Переход от счётчиков к SVD разобран в
[CS224N, notes 1, §3](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes01-wordvecs1.pdf).
Сжатие по SVD минимизирует квадратичную ошибку восстановления
при заданном ранге; это иной критерий, чем качество поиска или классификации.

</details>

<a id="4-word2vec-выучим-векторы-через-простую-задачу"></a>

## Skip-gram и CBOW

Добавим пятую строку: `кот спит бежит`. Возьмём из неё окно с центром
`спит`. При радиусе 1 в него входят `кот` слева и `бежит` справа.

| Метод | Обработка одного окна |
| --- | --- |
| Skip-gram | Две пары: `спит → кот` и `спит → бежит` |
| CBOW | Один пример: `кот, бежит → спит` |
| GloVe | Плюс 1 к ячейкам `спит → кот` и `спит → бежит` |

Дополнительное окно будем использовать для сравнения методов.
Саму матрицу $X$ пока оставим прежней: в ней только четыре строки корпуса.

<a id="emb-skipgram"></a>

### Skip-gram: один центр, несколько целей

По одному вектору `спит` Skip-gram вычисляет вероятности
обоих соседей. Пара `спит → кот` идёт влево по тексту и
поэтому не была бы примером предсказания следующего токена.
Стандартный Skip-gram не хранит в паре номер позиции или сторону окна.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/embedding-author-figures-2026-11-10/d2l-skip-gram.svg|Четыре стрелки от центра loves к контекстным словам the, man, his, son]]

*Zhang, Lipton, Li, Smola, [D2L, The Skip-Gram Model, рис. 15.1.1](https://en.d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html#the-skip-gram-model).
При радиусе 2 у центра `loves` четыре цели: `the`, `man`, `his`, `son`.
Каждая стрелка даёт отдельное слагаемое потерь.
Исходный SVG без изменений; [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

Пусть $v_w$ — входной вектор центрального слова,
$u_c$ — выходной вектор контекстного слова.
Это строки двух разных обучаемых таблиц $E,U\in\mathbb R^{V\times d}$.
Для пары $(w,c)$ оценка, вероятность и потеря имеют вид

$$
\begin{gathered}
s_{wc}=u_c^\top v_w,\\
p(c\mid w)=
\frac{\exp s_{wc}}{\sum_{a\in\mathcal V}\exp s_{wa}},\\
\ell(w,c)=-\log p(c\mid w).
\end{gathered}
$$

Две пары из окна `кот спит бежит` дают два слагаемых:
$-\log p(\text{кот}\mid\text{спит})$ и
$-\log p(\text{бежит}\mid\text{спит})$.
Обе вероятности берутся из одной строки распределения.
В вероятностной записи это соответствует условной независимости
соседей при заданном центре.

Для одной пары градиенты полного softmax имеют вид

$$
\begin{gathered}
\frac{\partial\ell}{\partial u_a}
=\bigl(p(a\mid w)-\mathbf1[a=c]\bigr)v_w,\\
\frac{\partial\ell}{\partial v_w}
=\sum_a p(a\mid w)u_a-u_c.
\end{gathered}
$$

Градиент по логитам здесь тот же, что при
[[00 Учебник/03 Языковое моделирование/01 Вероятность текста и next-token prediction#nlm-vocabulary-gradient|предсказании следующего токена]]:
из вероятности цели вычитаем единицу. Для `спит → кот` цель берём
из левой части окна, для `спит → бежит` — из правой. В обоих случаях
градиент по входу прибавится к строке центра `спит`.

Посчитаем обновление только для `спит → кот`. Пусть
$v_{\text{спит}}=(1,0)$, $u_{\text{кот}}=(0,1)$,
$u_{\text{спит}}=(0,-1)$, а выходные векторы `пёс` и `бежит` нулевые.
Все четыре логита равны нулю, поэтому $p(\text{кот}\mid\text{спит})=1/4$
и потеря равна $\log 4$.

| Выходное слово | Градиент по логиту | Градиент по вектору $u_a$ |
|---|---:|---|
| `кот` | $-3/4$ | $(-3/4,0)$ |
| `пёс`, `спит`, `бежит` | $1/4$ у каждого | $(1/4,0)$ у каждого |

Средний выходной вектор здесь равен нулю, поэтому градиент по входу
равен $-u_{\text{кот}}=(0,-1)$. При шаге SGD $0{,}1$ входной вектор
`спит` станет $(1;\,0{,}1)$, а выходной вектор `кот` — $(0{,}075;\,1)$.
У трёх остальных выходных векторов первая координата уменьшится
на $0{,}025$. Даже у `пёс`, которого в окне нет: он входит
в знаменатель softmax. Во входной таблице изменится только строка `спит`.

<a id="emb-cbow"></a>

### CBOW: окружение как вход

CBOW предсказывает `спит` по `кот` и `бежит`.
Векторы обоих соседей объединяются до выходной проекции;
потеря в этом окне одна. В варианте со средним:

$$
h=\frac1m\sum_{j=1}^m v_{c_j},
\qquad z_a=u_a^\top h.
$$

$m$ — фактическое число доступных соседей, а не всегда удвоенный радиус:
у границы текста соседей меньше.
Далее применяются softmax и cross-entropy по центру.

При $v_{\text{кот}}=(1,0)$ и $v_{\text{бежит}}=(0,2)$
получаем $h=(1/2,1)$.
Перестановка этих слов даёт тот же результат:
среднее не хранит порядок.
Сумма дала бы $(1,2)$ и другой масштаб логитов.
Поэтому сумму и среднее нельзя подменять друг другом
при неизменных весах выходного слоя.

Если градиент по $h$ равен $g$, каждый из $m$ входных векторов
получает $g/m$.
При повторе одного слова его строка получает сумму всех этих вкладов.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/embedding-author-figures-2026-11-10/d2l-cbow.svg|Четыре контекстных слова the, man, his, son сходятся к одной цели loves]]

*Zhang, Lipton, Li, Smola, [D2L, The Continuous Bag of Words Model, рис. 15.1.2](https://en.d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html#the-continuous-bag-of-words-cbow-model).
Предложение и окно те же, но теперь четыре соседних вектора образуют
один средний вектор $h$, и потерю считают по одной цели, `loves`.
Исходный SVG без изменений; [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

На [сравнительном рисунке Лены Войты](https://lena-voita.github.io/nlp_course/word_embeddings.html#w2v_skipgram_cbow)
у CBOW записана сумма, а не среднее. Направление предсказания то же;
масштаб перед softmax отличается в $m$ раз.

```python
import torch
import torch.nn.functional as F

E = torch.nn.Parameter(torch.tensor([[1., 0.], [0., 0.],
                                    [0., 0.], [0., 2.]], dtype=torch.float64))
U = torch.nn.Parameter(torch.tensor([[0., 0.], [1., 0.],
                                    [0., 1.], [-1., 0.]], dtype=torch.float64))
context = torch.tensor([0, 3])  # кот, бежит; локальный порядок из таблицы выше.
h = E[context].mean(0)
h.retain_grad()
logits = U @ h
loss = F.cross_entropy(logits[None, :], torch.tensor([2]))  # спит
loss.backward()
torch.testing.assert_close(h.detach(), torch.tensor([.5, 1.], dtype=E.dtype))
torch.testing.assert_close(E.grad[0], h.grad / 2)
torch.testing.assert_close(E.grad[3], h.grad / 2)
torch.testing.assert_close(E.grad[1:3], torch.zeros(2, 2, dtype=E.dtype))
torch.testing.assert_close(E[context.flip(0)].mean(0), h)
print("logits =", logits.detach(), "loss =", loss.detach())
```

Обе модели подробно выведены в
[D2L, Word Embedding](https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html).
Таблицы $E$ и $U$ не обязаны совпадать.
Какую таблицу сохранять для дальнейшей задачи, нужно указать:
обычно используют входные векторы, но можно исследовать и их комбинации.

<details>
<summary>Как случайный радиус меняет частоты пар</summary>

<a id="emb-dynamic-window"></a>

### Random context windows

The examples above use a fixed radius. In
[D2L, Extracting Center Words and Context Words](https://d2l.ai/chapter_natural-language-processing-pretraining/word-embedding-dataset.html#extracting-center-words-and-context-words),
each center draws an integer radius uniformly from 1 to `max_window_size`.
The original function below is unchanged; `import random` supplies the
module imported at the start of the source chapter.

```python
import random

def get_centers_and_contexts(corpus, max_window_size):
    """Return center words and context words in skip-gram."""
    centers, contexts = [], []
    for line in corpus:
        # To form a "center word--context word" pair, each sentence needs to
        # have at least 2 words
        if len(line) < 2:
            continue
        centers += line
        for i in range(len(line)):  # Context window centered at `i`
            window_size = random.randint(1, max_window_size)
            indices = list(range(max(0, i - window_size),
                                 min(len(line), i + 1 + window_size)))
            # Exclude the center word from the context words
            indices.remove(i)
            contexts.append([line[idx] for idx in indices])
    return centers, contexts

random.seed(7)
tiny_dataset = [list(range(7)), list(range(7, 10))]
centers, contexts = get_centers_and_contexts(tiny_dataset, 3)
assert len(centers) == len(contexts) == 10
assert all(center not in context for center, context in zip(centers, contexts))
assert all((neighbor < 7) == (center < 7)
           for center, context in zip(centers, contexts) for neighbor in context)
```

*Zhang, Lipton, Li, Smola, D2L,
[`get_centers_and_contexts`, revision 23d7a5a](https://github.com/d2l-ai/d2l-en/blob/23d7a5aecceee57d1292c56e90cce307f183bb0a/chapter_natural-language-processing-pretraining/word-embedding-dataset.md#extracting-center-words-and-context-words).
Original function body; the import and assertions are added here.
[CC BY-SA 4.0](/licenses/d2l-23d7a5a-CC-BY-SA-4.0.txt).*

For the center at position 3 in `[0,1,2,3,4,5,6]`, radius 1
selects `[2,4]`; radius 2 selects `[1,2,4,5]`; radius 3 selects
`[0,1,2,4,5,6]`. Every immediate neighbor is included. A neighbor
two positions away appears for two of the three radii; a neighbor
three positions away appears only for radius 3.
For a maximum radius $M$ and an existing neighbor at distance $r$,

$$
\begin{gathered}
P(\text{pair included})=P(R\ge r)=\frac{M-r+1}{M},\\
1\le r\le M.
\end{gathered}
$$

This probability decreases linearly with distance. It is neither the
fixed-window counter used in our first calculation nor GloVe’s $1/r$
contribution. At a sentence boundary there are fewer available neighbors,
but no synthetic neighbors are added to fill the window.

The function receives the corpus after subsampling. For example, removing
`the` from `[A,the,B]` makes `A` and `B` immediate neighbors in that input.
Their distance is measured in the retained sequence, not in the original
text. With repeated word IDs, exclusion removes the center position only:
another occurrence of the same ID can still be a context word.
The assertions use distinct IDs; they do not claim that equal IDs are
forbidden from forming a pair.

</details>

<a id="5-почему-нужна-выборка-отрицательных-примеров"></a>

## Skip-gram с отрицательной выборкой

<a id="emb-sgns"></a>
<a id="другая-функция-потерь"></a>

### Бинарная потеря SGNS

При полном softmax стоимость одной пары порядка $Vd$:
нужно вычислить оценки всего словаря и знаменатель.
Skip-gram with negative sampling, SGNS,
заменяет эту задачу различением наблюдаемых и шумовых пар.

Положительная пара берётся из текста.
Для неё выбирают $K$ контекстных слов $n_k$ из распределения $q$.
Оценка пары $s=u^\top v$ проходит через sigmoid,
а минимизируемая потеря равна

$$
\begin{aligned}
\ell_{\mathrm{SGNS}}
={}&-\log\sigma(u_c^\top v_w)\\
&-\sum_{k=1}^K\log\sigma(-u_{n_k}^\top v_w).
\end{aligned}
$$

Положительная пара получает бинарную метку 1,
шумовые — метку 0.
Для оценки $s$ производная бинарной потери равна $\sigma(s)-y$.
Метка указывает, взяли пару из текста или из генератора шума.
Сигмоиды вычисляются отдельно, поэтому их сумма по словарю
не обязана равняться единице. Эти оценки нельзя подставить
в формулу perplexity вместо $p(c\mid w)$.

Шумовой выбор может совпасть с наблюдаемым контекстом
или повторить другой шумовой выбор.
В записи с независимыми выборками из $q$ такие события допустимы:
метка означает источник конкретного примера,
а не утверждение, что два слова никогда не соседствуют.
Отбрасывание совпадений меняет распределение выборки;
его нельзя молча совмещать с выводом для независимого $q$.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/embedding-author-figures-2026-11-10/alammar-word2vec-lookup-embeddings.png|SGNS выбирает одну строку центра из входной таблицы и три строки из контекстной]]

*Jay Alammar, [The Illustrated Word2vec, Word2vec Training Process](https://jalammar.github.io/illustrated-word2vec/#word2vec-training-process).
Из входной таблицы берут `not`, из выходной — наблюдаемого соседа
`thou` и два шумовых слова, `aaron` и `taco`.
Для трёх пар считают три скалярных произведения с одним и тем же
вектором `not`. Остальные строки выходной таблицы в этом шаге не читают.
Оригинал без изменений; [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).*

При полном softmax для того же центра пришлось бы прочитать
всю выходную таблицу: даже слово, которое не попало в окно,
входит в знаменатель. Это различие отдельно показано
в [сравнении Лены Войты](https://lena-voita.github.io/nlp_course/word_embeddings.html#w2v_negative_sampling).

<a id="emb-sgns-step"></a>
<a id="один-шаг-обеих-таблиц"></a>

### Обновление векторов центра и соседей

Возьмём ту же пару `спит → кот` как положительную. Пусть из шума
выпало слово `пёс`: в этом окне его нет, хотя рядом со `спит`
оно встречается в других строках корпуса. Для расчёта возьмём
одномерные векторы: $v=1$ для `спит`, $u_+=0$ для `кот`,
$u_-=1$ для `пёс`. Оценки равны 0 и 1, потеря

$$
\ell=-\log\sigma(0)-\log\sigma(-1)
\approx2{,}006409.
$$

Для положительного выхода градиент равен $-0{,}5$,
для отрицательного — $\sigma(1)\approx0{,}731059$.
Градиент входного $v$ равен
$(-0{,}5)u_++\sigma(1)u_-\approx0{,}731059$.

Все градиенты вычисляются на прежних значениях.
После одного SGD-шага $0{,}1$ получаем
$v'\approx0{,}926894$, $u_+'=0{,}05$,
$u_-'\approx0{,}926894$.
Положительная оценка становится примерно $0{,}046345$,
отрицательная — $0{,}859133$;
потеря снижается примерно до $1{,}882515$.

```python
import torch
import torch.nn.functional as F

v = torch.nn.Parameter(torch.tensor([1.], dtype=torch.float64))
u = torch.nn.Parameter(torch.tensor([[0.], [1.], [2.]], dtype=torch.float64))
positive, negative = 0, torch.tensor([1])

def objective():
    pos = (u[positive] * v).sum()
    neg = (u[negative] * v).sum(-1)
    return -F.logsigmoid(pos) - F.logsigmoid(-neg).sum()

before = objective().detach()
objective().backward()
torch.testing.assert_close(v.grad, torch.sigmoid(torch.ones_like(v)))
torch.testing.assert_close(u.grad[2], torch.zeros(1, dtype=u.dtype))
optimizer = torch.optim.SGD([v, u], lr=.1)
optimizer.step()
after = objective().detach()
torch.testing.assert_close(after, torch.tensor(1.8825151930666, dtype=u.dtype))
assert after < before
print("before =", before, "after =", after)
```

Третья выходная строка не участвовала и не обновилась.
Если один отрицательный ID выбран несколько раз,
его градиенты складываются; это несколько членов суммы,
а не один член для множества уникальных ID.
Стоимость оценки и градиентов выбранных пар порядка $(K+1)d$.
Хранить две таблицы по $Vd$ параметров всё равно нужно.

<a id="emb-noise"></a>

### Распределение шума и частые слова

В [Mikolov et al., §2.2](https://arxiv.org/html/1310.4546v1#S2.SS2)
используется

$$
q(c)=\frac{f(c)^{3/4}}{\sum_a f(a)^{3/4}}.
$$

Степень меньше единицы делает распределение более равномерным,
чем исходные частоты, но не превращает его в равномерное.
В исходных четырёх строках частоты слов равны $(2,2,3,1)$.
Они совпали с суммами по строкам $X$, поскольку у каждого
вхождения ровно один сосед. В добавленном окне одно
вхождение `спит` дало бы две пары.
После возведения в степень и нормировки получаем для `кот` и `пёс`
по $0{,}253164$, для `спит` — $0{,}343139$, для `бежит` — $0{,}150532$.
Доля редкого `бежит` увеличилась с $1/8$ до примерно $0{,}1505$.
Это параметр обучающей задачи, а не поправка,
автоматически восстанавливающая полный softmax.

Отдельный приём — subsampling частых слов в положительном тексте.
В §2.3 той же статьи для частоты $f(w)>t$ предложена
вероятность удаления $1-\sqrt{t/f(w)}$.
Если $f(w)=0{,}01$ и $t=10^{-5}$,
сохраняется примерно $3{,}16\%$ вхождений.
При $f(w)\le t$ по этой формуле слово не удаляют.
Реализации могут использовать другой рецепт;
числа нужно сопоставлять с конкретной формулой.
Удаление до построения окон также меняет, какие слова станут соседями.

<details>
<summary>Распределение при отбрасывании совпадений в D2L</summary>

<a id="emb-filtered-noise"></a>

### Rejecting context words changes the noise distribution

D2L’s
[`get_negatives`](https://github.com/d2l-ai/d2l-en/blob/23d7a5aecceee57d1292c56e90cce307f183bb0a/chapter_natural-language-processing-pretraining/word-embedding-dataset.md#negative-sampling)
draws from frequency-based weights, then accepts a draw only if
`neg not in contexts`. This excludes every ID in the current context list,
not only one positive target. Duplicates among the accepted negatives
are still allowed.

Let $C$ be the set of excluded context IDs and let $q$ be the normalized
proposal distribution over eligible vocabulary IDs. If $q(C)<1$,
the distribution of accepted draws is

$$
\begin{gathered}
q_C(n)=\frac{q(n)\mathbf1[n\notin C]}{1-q(C)},\\
q(C)=\sum_{c\in C}q(c).
\end{gathered}
$$

For four IDs with proposal probabilities $(0.4,0.3,0.2,0.1)$
and $C=\{2,3\}$, half the proposal mass is rejected.
The accepted probabilities for IDs 1 and 4 are $0.8$ and $0.2$;
IDs 2 and 3 receive zero. Repeating ID 2 in the context list
does not remove its mass twice: $C$ is a set for this calculation.

If the context list has $m$ positions, the source requests $Km$ accepted
negative samples. Repeated context positions increase that count even
when the excluded set is unchanged. If all proposal mass is excluded,
the source rejection loop cannot fill its output; a usable sampler needs
at least one eligible ID with positive mass.

The independent-noise SGNS derivation below uses $q(c)$, without this
context-dependent rejection step. Its optimum cannot be applied unchanged
to a sampler whose accepted distribution is $q_C$. The course implementation
and the independent-draw mathematical objective specify different choices.

</details>

<a id="emb-sgns-pmi"></a>

### Связь с PMI

У пары `пёс → бежит` единичный положительный счётчик.
Эта же пара может попасть в шум. Чтобы определить, какую оценку
$s$ предпочитает SGNS, сравним число наблюдений с ожидаемым
числом шумовых совпадений. Вклад одной пары в цель —

$$
\begin{gathered}
A\log\sigma(s)+B\log\sigma(-s),\\
A=X_{wc},\qquad B=KX_{w\cdot}q(c).
\end{gathered}
$$

Положительная пара встречается $A$ раз.
Слово $w$ выступает центром $X_{w\cdot}$ наблюдаемых пар,
и на каждую приходится $K$ выборок; доля контекста $c$ равна $q(c)$.
При $A,B>0$ условие нулевой производной даёт

$$
\begin{gathered}
A(1-\sigma(s))-B\sigma(s)=0,\\
\sigma(s^*)=\frac A{A+B},
\qquad s^*=\log\frac AB.
\end{gathered}
$$

Если $q(c)=X_{\cdot c}/N$, получаем
$s^*=\mathrm{PMI}(w,c)-\log K$.
При степени $3/4$ вместо маргинальной частоты
в формуле остаётся именно выбранное $q(c)$;
это не одна общая константа для всех столбцов.

Для `пёс — бежит` при $K=2$ и несглаженном униграммном шуме
$A=1$, $B=2\cdot2\cdot(1/8)=1/2$,
поэтому $s^*=\log2$ и $\sigma(s^*)=2/3$.
При нашем сглаженном $q$ оценка равна примерно $0{,}507283$.

Вывод предполагает, что оценки разных ячеек можно выбирать независимо.
При малой размерности они связаны произведением двух таблиц,
поэтому все индивидуальные оптимумы обычно не достигаются.
Нулевой положительный счётчик при $B>0$ требует предела $s\to-\infty$.
Эти ограничения разобраны у
[Levy и Goldberg, §2–3.1](https://papers.neurips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization.pdf).

<details>
<summary>Две детали обучения: дерево softmax и маски SGNS</summary>

<a id="emb-hierarchical"></a>

### Hierarchical softmax

Hierarchical softmax сохраняет нормированное распределение,
но задаёт его через дерево бинарных решений.
Слова находятся в листьях, обучаемые выходные векторы —
во внутренних узлах.
Для заданного центра вероятность левого перехода из узла $n$
равна $\sigma(a_n^\top v_w)$, правого — её дополнению.
Вероятность листа равна произведению переходов по его пути.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/word-embeddings-2026-10-21/d2l-hi-softmax.svg|Путь по внутренним узлам дерева к слову w3 в hierarchical softmax]]

*Zhang, Lipton, Li, Smola,
[D2L, Hierarchical Softmax](https://d2l.ai/chapter_natural-language-processing-pretraining/approx-training.html#hierarchical-softmax).
Жирная линия к $w_3$ идёт влево, вправо, влево:
три множителя с соответствующими знаками логитов.
Светлые конечные узлы обозначают слова; векторами параметризуются
внутренние узлы, включая корень. Полный исходный SVG;
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).*

Для числового расчёта возьмём меньшее дерево с четырьмя листьями.
Пусть вероятность левого перехода в корне равна $0{,}6$,
в левом дочернем узле — $0{,}5$, в правом — $0{,}25$.
Вероятности листьев слева направо:

| Лист | Путь | Вероятность |
|---:|---|---|
| 1 | влево, влево | $0{,}6\cdot0{,}5=0{,}3$ |
| 2 | влево, вправо | $0{,}6\cdot0{,}5=0{,}3$ |
| 3 | вправо, влево | $0{,}4\cdot0{,}25=0{,}1$ |
| 4 | вправо, вправо | $0{,}4\cdot0{,}75=0{,}3$ |

Они суммируются в единицу, потому что в каждом внутреннем узле
масса делится на две доли с суммой 1.
Обучение минимизирует отрицательный логарифм вероятности правильного листа.
Логарифм произведения превращается в сумму бинарных потерь вдоль пути.
Для третьего листа из примера путь идёт вправо в корне и влево
в правом дочернем узле: потеря равна $-\log0{,}1=\log10$.
Метки двух решений равны 0 и 1, поэтому градиенты по их логитам —
$0{,}6-0=0{,}6$ и $0{,}25-1=-0{,}75$.
Левый дочерний узел в этом пути не участвовал и градиента не получает.
Обновляются входной вектор центра и параметры внутренних узлов пути.
В сбалансированном дереве длина пути порядка $\log_2V$.
В Huffman-дереве частые слова получают короткие коды,
но глубина отдельного редкого листа не обязана быть $\lceil\log_2V\rceil$.
Это другая параметризация выходного распределения,
а не способ получить точно те же вероятности, что у произвольного плоского softmax.

<a id="emb-batch-masks"></a>

### Positive labels and padding masks are separate arrays

A context window can contain a different number of words for each center.
D2L concatenates the positive context IDs and sampled negative IDs, then
pads rows to one batch width. Its `labels` array answers whether a pair
is positive. Its `masks` array answers whether the position belongs to
the training example at all.

The source’s two examples are `(1,[2,2],[3,3,3,3])` and
`(1,[2,2,2],[3,3])`: center ID, positive IDs, negative IDs.
They produce

| Array | First center | Second center |
|---|---|---|
| Pair IDs | `2 2 3 3 3 3` | `2 2 2 3 3 0` |
| Labels | `1 1 0 0 0 0` | `1 1 1 0 0 0` |
| Masks | `1 1 1 1 1 1` | `1 1 1 1 1 0` |

These two rows are a batching fixture. Their negative-to-positive ratios
are $4/2$ and $2/3$, so they are not output from `get_negatives`
with one shared integer $K$. The fixture isolates padding and labels.

The final zero label of the second row is padding, not a sixth negative
example. A zero label alone cannot tell these cases apart.
There are five positive positions, six negative positions and one padding
position. Repeated ID 2 remains a repeated observation.

```python
import torch
import torch.nn.functional as F

def batchify(data):
    """Return a minibatch of examples for skip-gram with negative sampling."""
    max_len = max(len(c) + len(n) for _, c, n in data)
    centers, contexts_negatives, masks, labels = [], [], [], []
    for center, context, negative in data:
        cur_len = len(context) + len(negative)
        centers += [center]
        contexts_negatives += [context + negative + [0] * (max_len - cur_len)]
        masks += [[1] * cur_len + [0] * (max_len - cur_len)]
        labels += [[1] * len(context) + [0] * (max_len - len(context))]
    return (torch.tensor(centers).reshape((-1, 1)), torch.tensor(
        contexts_negatives), torch.tensor(masks), torch.tensor(labels))

x_1 = (1, [2, 2], [3, 3, 3, 3])
x_2 = (1, [2, 2, 2], [3, 3])
centers, contexts_negatives, masks, labels = batchify((x_1, x_2))
keep = masks.bool()
assert centers.shape == (2, 1)
assert contexts_negatives.shape == labels.shape == masks.shape == (2, 6)
assert keep.sum().item() == 11 and labels[keep].sum().item() == 5

logits = torch.zeros((2, 6), dtype=torch.float64)
logits[1, 5] = 1000.  # A padding score must not become a negative example.
logits.requires_grad_()
loss = F.binary_cross_entropy_with_logits(logits[keep], labels[keep].double())
torch.testing.assert_close(loss, torch.tensor(2.).double().log())
loss.backward()
assert logits.grad[1, 5].item() == 0
wrong = F.binary_cross_entropy_with_logits(logits.detach(), labels.double())
assert wrong.item() > 10
```

*Zhang, Lipton, Li, Smola, D2L,
[`batchify` and the two-example fixture](https://github.com/d2l-ai/d2l-en/blob/23d7a5aecceee57d1292c56e90cce307f183bb0a/chapter_natural-language-processing-pretraining/word-embedding-dataset.md#loading-training-examples-in-minibatches).
The function uses the source’s tensor construction, with `d2l.tensor`
and `d2l.reshape` replaced by their PyTorch equivalents; the loss and
assertions are added here.
[CC BY-SA 4.0](/licenses/d2l-23d7a5a-CC-BY-SA-4.0.txt).*

The displayed loss averages over all 11 valid binary decisions.
Averaging each center’s loss first and then averaging the two centers
assigns a different weight to their decisions. If the first center’s
six decisions each have loss 1 and the second center’s five each have
loss 2, the global mean is $16/11$, while the mean of the two center
means is $1.5$. These are specified losses for illustrating the weights,
not the zero-logit output above.
The batching code specifies IDs, labels and masks; the reduction must
also be specified when implementing the optimizer step.

</details>

<a id="6-glove-аппроксимация-логарифма-совместных-частот"></a>

## GloVe: обучение по матрице соседств

<a id="emb-glove-ratios"></a>

### От отношений вероятностей к логарифмам счётчиков

GloVe сначала складывает наблюдения из всех окон.
В исходной строке матрицы для `спит` был счётчик 2 напротив
`кот` и 0 напротив `бежит`. После добавления окна
`кот спит бежит` они станут 3 и 1. Соответствующие цели
в GloVe — $\log 3$ и $\log 1=0$. Нулевая цель для
наблюдавшейся пары отличается от отсутствующей ячейки:
раньше у пары `спит → бежит` вообще не было слагаемого потери.

В [экспериментах GloVe, §4.2](https://aclanthology.org/D14-1162.pdf#page=7)
вклад пары в счётчик равен $1/r$, где $r$ — расстояние между словами.
При радиусе 1 все вклады всё ещё равны 1. Если расширить окно
в строке `кот спит бежит`, пара `кот → бежит` добавит $1/2$.
Это вес при сборе счётчиков; ниже функция $f(X_{ic})$ будет
взвешивать уже ошибку обучения по целому счётчику.

Авторы сравнивают соседей `ice` и `steam` на корпусе из 6 млрд токенов.
У `water` обе вероятности больше, чем у `solid` или `gas`,
но их отношение всего $1{,}36$: вода часто упоминается рядом и со льдом,
и с паром. У `solid` отношение равно $8{,}9$ в пользу `ice`;
для `gas` оно равно $0{,}085$, и связь выражена в обратную сторону.
`Fashion` редко встречается и со льдом, и с паром; для него
отношение тоже близко к 1.
Деление округлённых чисел из первых двух строк не обязано точно
воспроизвести опубликованную строку отношений.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/embedding-author-figures-2026-11-10/glove-table1-ratios.png|Исходная таблица GloVe: отношения вероятностей для solid, gas, water и fashion равны 8,9; 0,085; 1,36 и 0,96]]

*Pennington, Socher, Manning, [GloVe, таблица 1](https://aclanthology.org/D14-1162.pdf#page=3).
Первые две строки — вероятности одного и того же контекстного слова
при разных центрах. Последняя — результат деления первой строки на вторую
в каждом столбце. Таблица извлечена из PDF без перерисовки;
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).*

Логарифм отношения превращает сравнение в разность:

$$
\log\frac{p(c\mid i)}{p(c\mid j)}
=\log p(c\mid i)-\log p(c\mid j).
$$

Авторы предлагают представить этот логарифм скалярным произведением
$(v_i-v_j)^\top u_c$. Для `solid` оно должно быть положительным,
для `gas` — отрицательным. В исходной шкале отношение моделирует
$\exp((v_i-v_j)^\top u_c)$: разность оценок становится отношением
их экспонент.

Для одной пары $\log p(c\mid i)=\log X_{ic}-\log X_{i\cdot}$.
Второе слагаемое одинаково для всей строки $i$, поэтому вместо
его явного вычисления можно ввести смещение $b_i$ для центра.
Авторы добавляют такое же смещение $\tilde b_c$ для контекстной
стороны: при транспонировании $X$ две таблицы и их смещения
меняются местами, а форма оценки сохраняется.

$$
v_i^\top u_c+b_i+\tilde b_c\approx\log X_{ic}.
$$

Это мотивация выбранной модели, а не доказательство,
что данные обязаны иметь точное низкоранговое представление.
Полный ход выбора функции приведён в
[GloVe, §3](https://aclanthology.org/D14-1162.pdf).

Если взять одинаковые направленные пары и считать каждую за 1,
сумму потерь Skip-gram можно записать через ту же матрицу.
$X_{ic}$ тогда определяет, сколько раз учесть
$-\log p(c\mid i)$. Для GloVe эта ячейка задаёт и цель
$\log X_{ic}$, и вес ошибки $f(X_{ic})$. Сравнение есть
в [§3.1 статьи](https://aclanthology.org/D14-1162.pdf#page=4)
и в [схеме Лены Войты](https://lena-voita.github.io/nlp_course/word_embeddings.html#glove).

<a id="emb-glove-loss"></a>

### Взвешенная ошибка и один шаг

GloVe минимизирует

$$
\begin{gathered}
J=\sum_{(i,c):X_{ic}>0} f(X_{ic})\,r_{ic}^2,\\
r_{ic}=v_i^\top u_c+b_i+\tilde b_c-\log X_{ic}.
\end{gathered}
$$

Для выбора из исходной статьи

$$
\begin{gathered}
f(x)=
\begin{cases}
(x/x_{\max})^\alpha,&0<x<x_{\max},\\
1,&x\ge x_{\max},
\end{cases}\\
x_{\max}=100,\qquad
\alpha=3/4.
\end{gathered}
$$

Нулевые ячейки исключены до логарифма.
Редкие положительные счётчики получают меньший вес:
при $X=1$ он примерно $0{,}03162$,
при $X=2$ — $0{,}05318$,
при $X\ge100$ — 1.
Вес пары после порога не растёт,
но её целевой $\log X$ продолжает изменяться.
Функция не приравнивает счётчики 100 и 1000.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/embedding-author-figures-2026-11-10/glove-figure1-weighting.png|Функция веса GloVe растёт до x_max и после порога равна единице]]

*Pennington, Socher, Manning, [GloVe, рис. 1](https://aclanthology.org/D14-1162.pdf#page=4).
По горизонтали отложен счётчик $X_{ij}$, по вертикали — множитель
квадрата ошибки. За пунктиром вес постоянен, хотя целевое значение
$\log X_{ij}$ продолжает расти. График извлечён из PDF без перерисовки;
[CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/).*

В исходных четырёх строках для пары `кот → спит` имеем $X=2$.
Пусть $v=1$, $u=0$, оба смещения равны нулю.
Предсказанная сумма равна 0, невязка — $-\log2$,
вклад в $J$ — примерно $0{,}025552$.
Производные равны

$$
\begin{gathered}
\partial_v J_{ic}=2f(X)r\,u,\\
\partial_u J_{ic}=2f(X)r\,v,\\
\partial_{b_i}J_{ic}
=\partial_{\tilde b_c}J_{ic}=2f(X)r.
\end{gathered}
$$

Здесь градиент по $v$ нулевой, а по $u$ и обоим смещениям —
примерно $-0{,}073727$.
После SGD $0{,}1$ каждое из этих трёх значений
увеличивается на $0{,}007373$.
Предсказанная сумма приближается к $\log2$.

```python
from math import log
import torch

v = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
u = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
b = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
context_bias = torch.nn.Parameter(torch.tensor(0., dtype=torch.float64))
count = 2.
weight = min((count/100)**.75, 1.)

def objective():
    residual = v*u + b + context_bias - log(count)
    return weight * residual.square()

before = objective().detach()
objective().backward()
expected = torch.tensor(-2*weight*log(count), dtype=v.dtype)
torch.testing.assert_close(v.grad, torch.zeros_like(v))
for parameter in (u, b, context_bias):
    torch.testing.assert_close(parameter.grad, expected)
torch.optim.SGD([v, u, b, context_bias], lr=.1).step()
assert objective() < before
print("weight =", weight, "before =", before, "after =", objective().detach())
```

В GloVe нулевая ячейка не создаёт отрицательного примера,
тогда как SGNS регулярно получает шумовые пары
и для ненаблюдавшихся сочетаний.
Общие данные поэтому не делают функции потерь одинаковыми.

При симметричном $X$ роли $v$ и $u$ симметричны,
но обучение не обязывает их строки совпадать.
Авторы использовали $v_w+u_w$ как итоговое представление
[в §4.2](https://aclanthology.org/D14-1162.pdf).
Это выбранный способ объединения параметров,
а не дополнительное условие равенства таблиц.

<a id="7-что-появилось-в-пространстве"></a>

## Геометрия векторов слов

<a id="emb-geometry"></a>

### Близость и проверка аналогий

Для ненулевых векторов косинусное сходство равно

$$
\cos(v,w)=\frac{v^\top w}{\lVert v\rVert_2\lVert w\rVert_2}.
$$

Скалярное произведение учитывает и длины векторов,
косинус сравнивает направления.
У $v=(1,0)$ вектор $(100,1)$ имеет скалярное произведение 100,
а $(2,0)$ — 2.
По косинусу второй ближе: 1 против примерно $0{,}99995$.
Для нулевого вектора косинус не определён;
в коде нужно явно задать обработку такого случая.

Аналогию `man : king :: woman : ?` обычно проверяют
по ближайшему слову к $v_{\text{king}}-v_{\text{man}}+v_{\text{woman}}$.
Слова запроса исключают из кандидатов.
Нахождение queen на этой задаче — результат конкретных векторов,
корпуса и правила поиска, а не тождество для любого обучения.
Сходные контексты могут также воспроизводить стереотипы корпуса.

Не каждый смысловой признак соответствует одной координате.
При одном и том же ортогональном повороте обеих таблиц
скалярные произведения и косинусы сохраняются,
хотя координаты меняются.
Более того, у независимых таблиц можно применить
$v'=Av$, $u'=A^{-\top}u$ с обратимой $A$.
Оценки $u'^\top v'=u^\top v$ сохранятся,
а косинусы между входными $v'$ вообще говоря изменятся.
Следовательно, обучающая цель по парам
сама по себе не определяет единственную геометрию входной таблицы.

<a id="emb-evaluation"></a>
<a id="практический-эксперимент"></a>

### Как оценивать результат

Проверка на ближайших словах помогает найти ошибки,
но несколько удачных соседей не дают общей оценки качества.
В intrinsic-проверке вычисляют, например,
ранговую корреляцию модельного сходства пар с оценками людей
или точность на фиксированном наборе аналогий.
Нужно сохранять одинаковые кандидаты, обработку OOV,
нормировку и способ решения аналогии.

В extrinsic-проверке векторы подают в одну и ту же последующую модель,
например классификатор текстов.
Фиксируют разбиение данных и бюджет подбора,
а также указывают, заморожена таблица или дообучается.
Хорошая корреляция на словарном наборе
не гарантирует лучший результат на этой задаче.
При сравнении готовых таблиц указывают корпус и словарь,
а также какие векторы использованы: $E$, $U$ или их комбинация.
Эти два вида проверки сопоставлены в
[Voita, Evaluation](https://lena-voita.github.io/nlp_course/word_embeddings.html).

<a id="emb-polysemy"></a>
<a id="8-один-вектор-не-справляется-с-многозначностью"></a>

## Статические векторы и многозначность

У статического Word2Vec слово `bank` имеет одну входную строку
и для `river bank`, и для `bank account`.
Все вхождения обновляют общие параметры.
Вектор не обязательно является арифметическим средним двух значений,
но обучение смешивает наблюдения об обоих употреблениях.

Добавление измерений не позволяет lookup-операции
выбрать другую строку по контексту.
Для этого сама функция представления должна получить окружение.
Обычный Word2Vec также не умеет построить отдельную строку
для слова, которого не было в словаре;
подмена его UNK объединяет все такие слова.

<a id="emb-fasttext"></a>

### fastText и символьные фрагменты

fastText представляет слово через общие символьные n-граммы.
В статье используются длины фрагментов от 3 до 6 символов.
После добавления границ у `where` получаем `<where>`.
При длине 3 фрагменты равны
`<wh`, `whe`, `her`, `ere`, `re>`.
Для известного слова добавляется и отдельное представление целого слова.
В [статье fastText, §3.2](https://arxiv.org/html/1607.04606v2#S3.SS2)
оценка контекстной пары задана через сумму векторов слова и его фрагментов.

Теперь изменение вектора `her` может повлиять
на несколько содержащих его слов.
Для отсутствующего в словаре слова можно собрать представление
из символьных фрагментов без неизвестной цельнословной строки.
Это использует сходство написания, но не устанавливает смысл
каждого нового слова и не устраняет многозначность.

В [D2L, The fastText Model](https://d2l.ai/chapter_natural-language-processing-pretraining/subword-embedding.html#the-fasttext-model)
разобран этот составной вход.
[Официальный tutorial fastText](https://fasttext.cc/docs/en/unsupervised-tutorial.html#printing-word-vectors)
показывает получение вектора даже для отсутствующего слова.
Для этого нужен полный сохранённый model-файл с параметрами подслов:
текстовый экспорт готовых векторов известных слов
не содержит всего механизма построения OOV.

В реализации фрагменты адресуются через хеш-таблицу фиксированного размера.
Разные n-граммы могут попасть в одну ячейку и разделять параметры;
это не отдельная строка для каждого возможного написания.
У неизвестного слова отсутствует цельнословная строка, но его фрагменты
вычисляются тем же способом. Соответствующие ветви находятся в
[Dictionary::getSubwords и computeSubwords, v0.9.2](https://github.com/facebookresearch/fastText/blob/5b5943c118b0ec5fb9cd8d20587de2b2d3966dfe/src/dictionary.cc#L91-L202).
Если фрагмент не встречался при обучении, примеров именно с ним не было.
Его ячейка могла остаться близкой к инициализации либо измениться
из-за коллизий с другими фрагментами.

При чтении готового вектора нужно учитывать соглашение библиотеки.
[FastText::getWordVector в v0.9.2](https://github.com/facebookresearch/fastText/blob/5b5943c118b0ec5fb9cd8d20587de2b2d3966dfe/src/fasttext.cc#L111-L123)
складывает выбранные строки, затем делит результат на их число.
Для `where` при `minn=3, maxn=3` это пять фрагментов и одна строка слова.
Если сумма пяти векторов равна $(1,1)$, а строка слова — $(2,2)$,
библиотечное усреднение даст $(3,3)/6=(0{,}5,0{,}5)$.
Числа заданы для этого примера, не взяты из обученной модели.
Такое деление не делает L2-норму равной единице: здесь она равна $1/\sqrt2$.
Для ненулевого вектора сумма и среднее сохраняют одно направление,
поэтому косинусное сравнение их не различает; их масштабы при этом разные.

Фрагменты `whe` и `her` перекрываются и участвуют в одном векторе
слова `where`. В [[02 Areas/ML & DL/00 Учебник/02 Представление текста и токенизация/02 BPE, WordPiece и Unigram|главе о токенизации]]
на рисунке `Stanford` разделено на `Stan` и `ford`. Вход языковой модели
содержит две позиции с разными ID. Токенизатор сохраняет их порядок
и не собирает из них один вектор слова.

<details>
<summary>После статических векторов: контекст, общие веса и поиск</summary>

<a id="9-контекстные-представления"></a>
<a id="emb-contextual"></a>

### Контекстные состояния токенов

У контекстной модели после lookup работают слои,
получающие другие позиции последовательности.
Один и тот же входной ID поэтому может давать разные скрытые состояния
в `river bank` и `bank account`.

ELMo получает такие состояния из языковых моделей,
читающих текст в двух противоположных направлениях.
BERT использует двунаправленный Transformer-энкодер.
Их архитектуры появятся дальше;
здесь нужно различать исходную строку таблицы и результат обработки текста.

Даже у одного вхождения токена BERT есть несколько представлений:
выходы разных слоёв.
Можно выбрать последний слой, предпоследний,
сумму нескольких слоёв или их конкатенацию.
Сумма сохраняет размерность, конкатенация увеличивает её:
четыре вектора размерности $d$ дадут вектор размерности $4d$.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/bert/bert-feature-extraction-contextualized-embeddings.png|Способы объединения слоёв BERT и Dev F1 на CoNLL-2003 NER]]

*Jay Alammar,
[The Illustrated BERT — BERT for feature extraction](https://jalammar.github.io/illustrated-bert/#bert-for-feature-extraction).
Исходная схема сравнивает способы извлечь признаки разных слоёв BERT
для CoNLL-2003 NER; справа указаны Dev F1 из этого эксперимента.
Она не сравнивает Word2Vec с BERT и не показывает качество поиска документов.
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).*

Для задачи нужно указать, какое состояние и какой способ объединения
использованы.
«Embedding» без этого уточнения может означать входную строку,
контекстное состояние токена либо вектор всего текста.
Это разные объекты с разными способами получения.

<a id="10-входные-embeddings-и-выходная-матрица-языковой-модели"></a>
<a id="emb-tying"></a>

### Общая таблица на входе и выходе языковой модели

У декодерной языковой модели входная таблица
$E\in\mathbb R^{V\times d}$ превращает ID в векторы.
Выходные состояния, записанные строками
$H\in\mathbb R^{T\times d}$, дают оценки словаря
$Z=HW_{\mathrm{vocab}}$,
где $W_{\mathrm{vocab}}\in\mathbb R^{d\times V}$.

В варианте с общими весами, weight tying,
$W_{\mathrm{vocab}}=E^\top$.
Один набор параметров используется и во входе, и в выходе;
градиенты обоих применений складываются.
При $V=100\,000$, $d=300$ отдельные таблицы содержат
60 миллионов параметров, общая — 30 миллионов.
Это сокращает параметры именно этих таблиц,
а не число параметров всех блоков модели вдвое.

Word2Vec выше использует независимые таблицы.
Их нельзя отождествлять только потому,
что в обоих случаях встречаются слова «вход» и «выход».

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt2-2026-10-22/gpt2-output-projection-2.png|Выход GPT-2 через транспонированную входную таблицу токенов]]

*Jay Alammar,
[The Illustrated GPT-2, Model Output](https://jalammar.github.io/illustrated-gpt2/).
Состояние последнего блока сопоставляется со всеми строками таблицы токенов.
Для показанной таблицы $50257\times768$ строка состояния умножается
на её транспонированную версию. Последняя LayerNorm на схеме не показана.
Обозначение `<s>` условное: в GPT-2 используется `<|endoftext|>`.
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/);
оригинальное изображение без изменений.*

<a id="emb-tying-gradient"></a>

#### Два вклада в градиент общей таблицы

Возьмём учебную языковую модель из одной таблицы, без промежуточных слоёв.
В её локальном словаре `кот` имеет ID 0, `спит` — ID 1, `пёс` — ID 2:

$$
E=\begin{pmatrix}1&0\\0&1\\-1&0\end{pmatrix}.
$$

На входе `кот`, целевой следующий токен — `спит`.
Скрытое состояние здесь равно $h=E[0]=(1,0)$.
Выход использует ту же таблицу: $z=Eh=(1,0,-1)$.
После softmax вероятности приблизительно равны
$(0{,}665241,0{,}244728,0{,}090031)$,
а cross-entropy по ID 1 равна $1{,}407606$.

Запишем целевую метку как one-hot $y=(0,1,0)$.
Через выходное умножение каждая строка получает градиент
$(p_j-y_j)h$. Для строки 0 это $(0{,}665241,0)$.
Одновременно градиент по скрытому состоянию равен

$$
\begin{gathered}
\frac{\partial L}{\partial h}=E^\top(p-y)\\
\approx(0{,}575210,-0{,}755272),
\end{gathered}
$$

Поскольку $h$ выбран из строки 0, этот второй вклад добавляется именно к ней.
Складывая два вклада, получаем для строки 0
$(1{,}240451,-0{,}755272)$.
Строки 1 и 2 не участвовали во входном lookup,
но получили выходные градиенты $(-0{,}755272,0)$ и $(0{,}090031,0)$.
При общих весах обновление не ограничивается строками входных ID.

После одновременного SGD-шага $0{,}1$:

| ID | Новая строка $E$ |
|---:|---|
| 0 | $(0{,}875955,0{,}075527)$ |
| 1 | $(0{,}075527,1)$ |
| 2 | $(-1{,}009003,0)$ |

Для той же пары потеря снижается примерно до $1{,}175169$.
Сравнение со вторым, независимым набором параметров проверяется в коде:
сумма его входного и выходного градиентов совпадает с градиентом общей таблицы.

```python
import torch
import torch.nn.functional as F

initial = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]], dtype=torch.float64)
tied = torch.nn.Parameter(initial.clone())
target = torch.tensor([1])
loss = F.cross_entropy((tied @ tied[0])[None], target)
loss.backward()

# Два независимых параметра начинаются с тех же значений.
input_table = initial.clone().requires_grad_()
output_table = initial.clone().requires_grad_()
separate_loss = F.cross_entropy((output_table @ input_table[0])[None], target)
separate_loss.backward()
torch.testing.assert_close(tied.grad, input_table.grad + output_table.grad)
torch.testing.assert_close(input_table.grad[1:], torch.zeros_like(initial[1:]))
assert torch.count_nonzero(output_table.grad[1:]) == 2

torch.optim.SGD([tied], lr=.1).step()
after = F.cross_entropy((tied @ tied[0])[None], target)
torch.testing.assert_close(after,
    torch.tensor(1.175168994008524, dtype=initial.dtype))
assert after < loss.detach()
```

Это отдельный расчёт для общей таблицы, не упрощённый запуск GPT-2:
здесь нет attention, позиционных представлений и нормализации.
В [исходном GPT-2, функция model](https://github.com/openai/gpt-2/blob/e5c5054474f583d6d9499624649353995d63c70a/src/model.py#L147-L174)
та же `wte` используется в `tf.gather` для входа и в `tf.matmul`
для логитов, но между этими операциями стоят все блоки Transformer.
Обратный проход через них даёт входной вклад уже по цепочке их производных.

<a id="11-векторные-представления-для-поиска--отдельная-задача"></a>
<a id="emb-retrieval"></a>

### Представления запросов и документов

Контекстное состояние слова не является автоматически
хорошим представлением предложения.
Можно усреднить состояния или взять специальную позицию,
но полезность такого вектора зависит от обучения.

У запросов `отменить платёж` и `не отменять платёж`
почти одинаковый набор слов, но разные намерения.
Поисковый энкодер должен учитывать такие различия
вместе с целевой релевантностью.
Для этого используют пары запросов и документов,
положительные и отрицательные примеры
и соответствующую функцию потерь.

Обучение BERT восстанавливать замаскированные токены
не задаёт напрямую правило, по которому расстояние
между целыми документами должно отражать релевантность.
Выбор [CLS] или среднего не исправляет это без проверки.
Контекстное состояние, объединение токенов и обучение поиску
нужно рассматривать отдельно.
Мотивация отдельного обучения предложенческих векторов приведена в
[Sentence-BERT](https://arxiv.org/abs/1908.10084).

</details>

<a id="краткие-итоги"></a>

## Сравнение обучающих задач

| Метод | Данные и цель обучения |
|---|---|
| PPMI + SVD | Матрица соседств: восстановление при заданном ранге |
| Skip-gram с полным softmax | Пары центра и соседа: нормированная вероятность контекстного слова |
| CBOW | Окно слов: вероятность центра по сумме или среднему |
| SGNS | Пары из текста и шум из $q$: источник пары, с зависимостью от $K$ и $q$ |
| GloVe | Ненулевые счётчики: взвешенная ошибка $\log X$ с двумя смещениями |
| fastText | Контекстные пары: их оценки с составным вектором из символьных фрагментов |

## Источники

- Zhang, Lipton, Li, Smola,
  [D2L, The Dataset for Pretraining Word Embeddings](https://github.com/d2l-ai/d2l-en/blob/23d7a5aecceee57d1292c56e90cce307f183bb0a/chapter_natural-language-processing-pretraining/word-embedding-dataset.md):
  random context radius, rejection sampling, positive labels and padding masks.
- [Lena Voita, Word Embeddings](https://lena-voita.github.io/nlp_course/word_embeddings.html):
  Distributional Semantics, Count-Based Methods, Word2Vec, GloVe и Evaluation.
- [D2L, Word Embedding](https://d2l.ai/chapter_natural-language-processing-pretraining/word2vec.html);
  [Approximate Training](https://d2l.ai/chapter_natural-language-processing-pretraining/approx-training.html);
  [GloVe](https://d2l.ai/chapter_natural-language-processing-pretraining/glove.html);
  [The fastText Model](https://d2l.ai/chapter_natural-language-processing-pretraining/subword-embedding.html#the-fasttext-model).
  Выбранные исходники закреплены на `23d7a5aecceee57d1292c56e90cce307f183bb0a`.
- [CS224N, Word Vectors notes 1](https://web.stanford.edu/class/cs224n/readings/cs224n-2019-notes01-wordvecs1.pdf):
  §3, §4.2–4.4.
- [Mikolov et al., Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781);
  [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546),
  §2–2.3.
- [Levy, Goldberg, Neural Word Embedding as Implicit Matrix Factorization](https://papers.neurips.cc/paper/5477-neural-word-embedding-as-implicit-matrix-factorization.pdf),
  §2–3.1.
- [Pennington, Socher, Manning, GloVe](https://aclanthology.org/D14-1162/),
  §3 и §4.2.
- [Alammar, The Illustrated BERT](https://jalammar.github.io/illustrated-bert/#bert-for-feature-extraction):
  выбор признаков из разных слоёв.
- [Bojanowski et al., Enriching Word Vectors with Subword Information](https://arxiv.org/abs/1607.04606), §3.2;
  [fastText v0.9.2, getWordVector](https://github.com/facebookresearch/fastText/blob/5b5943c118b0ec5fb9cd8d20587de2b2d3966dfe/src/fasttext.cc#L111-L123):
  сумма в модели статьи и усреднение выбранных строк в библиотеке.
- [Alammar, The Illustrated GPT-2, Model Output](https://jalammar.github.io/illustrated-gpt2/)
  и [исходный model.py GPT-2](https://github.com/openai/gpt-2/blob/e5c5054474f583d6d9499624649353995d63c70a/src/model.py):
  общая таблица во входе и выходе.
- [[05 Источники/Courses/Harvard ML Systems/tinytorch/11_embeddings|TinyTorch 11 — Embeddings]];
  [[02 Areas/ML & DL/Courses/Stanford CS224N/Lecture 02 — Word Vectors and Word Senses|CS224N: Word Vectors and Word Senses]].

**Назад:** [[00 Учебник/03 Языковое моделирование/01a Исправление опечаток по контексту|Исправление опечаток по контексту]].

**Дальше:** [[02 Areas/ML & DL/00 Учебник/02 Представление текста и токенизация/02 BPE, WordPiece и Unigram|BPE, WordPiece и Unigram]].
