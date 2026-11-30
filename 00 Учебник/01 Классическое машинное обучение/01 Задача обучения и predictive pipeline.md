---
title: Задача обучения и конвейер предсказания
type: textbook-chapter
status: canonical
last_updated: 2026-11-22
reference_terms:
  - label: "Кодирование по целевой переменной и кросс-фиттинг"
    label_en: "Target encoding and cross-fitting"
    anchor: target-encoding-cross-fitting
primary_sources:
  - https://github.com/INRIA/scikit-learn-mooc/tree/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6
  - https://scikit-learn.org/stable/common_pitfalls.html
  - https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
  - https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html
  - https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html
  - https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html
  - https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html#sklearn.pipeline.Pipeline.fit
  - https://scikit-learn.org/1.9/modules/preprocessing.html#target-encoder
---

# Задача обучения и конвейер предсказания

Служба поддержки хочет заранее находить клиентов, которые могут уйти
в следующие 30 дней. К моменту предсказания известны длительность договора,
платежи, тариф и история обращений. Через 30 дней можно проверить, кто
действительно ушёл. По прошлым наблюдениям требуется построить правило,
которое будет работать для новых клиентов и дат.

Модель получает признаки клиента и выдаёт оценку риска. До её обучения
нужно определить, из каких записей собирать признаки, когда становится
известен ответ и на каких данных проверять предсказания. Затем потребуется
одинаково обрабатывать обучающую таблицу и новые строки: заполнять пропуски,
масштабировать числа, кодировать тарифы. Эта последовательность вместе
с классификатором называется конвейером предсказания, *predictive pipeline*.

## Сначала определить строку таблицы

В этой задаче строка соответствует паре «клиент — дата предсказания».
Один клиент может встречаться в таблице много раз, поскольку его риск
меняется со временем. Для каждого наблюдения есть вход $x_i$ и ответ $y_i$:
$y_i=1$, если клиент ушёл в течение следующих 30 дней, и $y_i=0$ иначе.
Договоримся заранее, какое событие означает уход: например, закрытие
договора. Отсутствие платежа и закрытие договора дают разные метки.

Ниже приведена небольшая условная таблица. Стаж указан в месяцах,
платёж — в денежных единицах. Все признаки зафиксированы на дату
предсказания; столбец $y$ заполнен после окончания горизонта.

| ID | Стаж | Платёж | Тариф | $y$ |
| --- | ---: | ---: | --- | ---: |
| A | 3 | 60 | basic | 1 |
| B | 9 | 100 | premium | 0 |
| C | 3 | 60 | premium | 0 |
| D | 9 | 100 | basic | 1 |

Из первых трёх признаковых столбцов составляют $X$, из последнего — $y$.
Идентификатор клиента нужен, чтобы связывать записи и проверять повторения;
в этом примере он не входит в $X$. В других задачах идентификатор может
быть полезным признаком, например в рекомендательной модели, но способ
проверки тогда должен соответствовать работе с известными или новыми
пользователями.

Для $n$ наблюдений и $d$ числовых признаков матрица имеет форму
$X\in\mathbb R^{n\times d}$, а вектор ответов — $y\in\{0,1\}^n$.
Исходная таблица пока содержит строки с названиями тарифов. Числовую
матрицу для классификатора получим после их кодирования.

Классификация предсказывает класс или его вероятность. Регрессия
предсказывает числовую величину: например, сумму расходов клиента
в следующем месяце. Число в исходном файле не всегда означает
количественный признак: код региона 77 нельзя интерпретировать как
величину, в семь раз превышающую код 11.

### Какие сведения доступны на дату решения

Если предсказание сделано 1 июля и договор закрыт 10 июля,
положительный ответ уже известен: событие произошло внутри 30-дневного
горизонта. Для отрицательного ответа нужно наблюдать весь период.
Отсутствие закрытия на 15 июля ещё не позволяет поставить $y=0$:
клиент может уйти до 31 июля.

Если брать свежие наблюдения сразу после появления ответа, среди них
будут только ранние положительные случаи; отрицательные ответы ещё
не успели определиться. Один способ избежать такого отбора — включать
в обучающий набор только наблюдения, для которых завершился весь
горизонт и доступна история за этот период. Оборвавшаяся выгрузка
не даёт оснований считать оставшиеся неизвестными ответы нулями.

Признаки тоже должны восстанавливать состояние на 1 июля. Поле
`account_closed_at`, появившееся после закрытия договора, раскрывает
будущий ответ. Аналогичная ошибка возникает, если в историческую
строку подставить текущий тариф вместо тарифа на дату предсказания.
Даже без столбца с явным ответом таблица может содержать сведения
из будущего.

Если несколько строк принадлежат одному человеку, их сходство
нужно учитывать при проверке. Для прогноза следующих месяцев у уже
известных клиентов подходит временное разбиение с проверкой доступности
меток. Для оценки на совершенно новых клиентах дополнительно разделяют
клиентов. Подробные схемы разобраны в
[[00 Учебник/00 Математические и ML-основания/05 Train, validation и test|главе о train, validation и test]].

<a id="inspecting-the-data-before-fitting-a-model"></a>

## Проверка данных на примере Adult Census

До обучения по распределениям признаков ищут пропуски, обрезанные
значения и подозрительные повторения. В курсе Inria для этого
используют реальный набор Adult Census. Задача здесь другая:
по данным переписи нужно определить категорию дохода.

*Оригинальные фрагменты и рисунки: Inria, scikit-learn MOOC,
[First look at our dataset](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/python_scripts/01_tabular_data_exploration.py),
CC BY 4.0. Текст курса сохранён на английском.*

Before building a predictive model, it is a good idea to look at the data:

* maybe the task you are trying to achieve can be solved without machine learning;
* you need to check that the information you need for your task is actually present in the dataset;
* inspecting the data is a good way to find peculiarities. These can arise during data collection (for example, malfunctioning sensor or missing values), or from the way the data is processed afterwards (for example capped values).

Let's look at the distribution of individual features, to get some insights
about the data. We can start by plotting histograms, note that this only
works for features containing numerical values:

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-adult-histograms.png|Гистограммы числовых столбцов Adult Census: рабочая неделя чаще всего составляет 40 часов, доходы и потери от капитала сосредоточены около нуля.]]

*Inria, scikit-learn MOOC,
[Visual inspection of the data](https://inria.github.io/scikit-learn-mooc/python_scripts/01_tabular_data_exploration.html#visual-inspection-of-the-data),
[CC BY 4.0](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/LICENSE).
Original published output of `adult_census.hist(figsize=(20, 14))`,
downloaded unchanged on 2026-10-31. This is a course output, not a Bookvar run.*

We can already make a few comments about some of the variables:

* `"age"`: there are not that many points for `age > 70`. The dataset
  description does indicate that retired people have been filtered out
  (`hours-per-week > 0`);
* `"education-num"`: peak at 10 and 13, hard to tell what it corresponds to
  without looking much further. We'll do that later in this notebook;
* `"hours-per-week"` peaks at 40, this was very likely the standard number of
  working hours at the time of the data collection;
* most values of `"capital-gain"` and `"capital-loss"` are close to zero.

По таблице сопряжённости в том же уроке видно, что `education`
и `education-num` кодируют одну и ту же категорию. Например,
`1st-4th` соответствует 2, а `Some-college` — 10. Числовой
столбец можно удалить без потери информации о категории.
Высокая корреляция сама по себе такого вывода не даёт.

В таблице 32 650 записей с меткой Male и 16 192 с Female.
Это состав выборки переписи, а не оценка состава населения.
Общая точность не показывает, одинаково ли модель ошибается
в этих группах. Для оценки по группам авторы ссылаются на
[Fairlearn](https://fairlearn.org).

*Продолжение оригинального текста курса.*

Another way to inspect the data is to
do a `pairplot` and show how each variable differs according to our target,
i.e. `"class"`. Plots along the diagonal show the distribution of individual
variables for each `"class"`. The plots on the off-diagonal can reveal
interesting interactions between variables.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-adult-pairplot.png|Матрица диаграмм Adult Census для возраста, образования и рабочих часов. Два класса дохода перекрываются, в том числе на панели возраст и рабочее время.]]

*Inria, scikit-learn MOOC,
[Visual inspection of the data](https://inria.github.io/scikit-learn-mooc/python_scripts/01_tabular_data_exploration.html#visual-inspection-of-the-data),
[CC BY 4.0](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/LICENSE).
Original published pairplot of age, education-num and hours-per-week
for the first 5,000 rows, with income classes distinguished in the legend.
Downloaded unchanged on 2026-10-31; not a Bookvar experiment.*

На панели «возраст и рабочие часы» среди людей старше 27 лет,
которые работают больше 40 часов, видны обе категории дохода.
Правило с этими порогами можно записать и испытать. По самому
рисунку нельзя узнать, окажется ли оно удачным на новых данных.
В [уроке Inria](https://inria.github.io/scikit-learn-mooc/python_scripts/01_tabular_data_exploration.html#creating-decision-rules-by-hand)
порог выбран вручную; в [[00 Учебник/01 Классическое машинное обучение/03 Деревья решений|главе о деревьях]] его выбирает алгоритм.

Если график помогает выбрать признак, правило или способ обработки,
строим его по обучающей части. Иначе метки из отложенных данных
повлияют на выбор модели и уже не дадут независимой проверки.

<span id="baseline-задаёт-смысл-метрике"></span>

## Базовая модель и мера ошибки

Пусть в проверочной выборке 100 клиентов: 95 остались, 5 ушли.
Правило «все останутся» правильно отвечает для 95 клиентов и получает
accuracy $0{,}95$. При этом оно пропускает все случаи ухода.

Сравним его с правилом, которое отметило десять клиентов: четверо
действительно ушли, шестеро остались. Вне списка ушёл ещё один клиент.
Получаем $TP=4$, $FP=6$, $FN=1$, $TN=89$. Тогда

$$
\begin{aligned}
\operatorname{accuracy}&=\frac{4+89}{100}=0{,}93,\\
\operatorname{precision}&=\frac4{4+6}=0{,}4,\\
\operatorname{recall}&=\frac4{4+1}=0{,}8.
\end{aligned}
$$

Правило с меньшей accuracy нашло четыре случая ухода из пяти.
Хорош ли такой результат, зависит от цены пропусков и ложных тревог.
Одной accuracy нельзя выразить оба требования. Precision показывает
долю действительно ушедших среди отмеченных, recall — долю найденных
среди всех ушедших. Выбор метрики и порога подробнее разобран в
[[00 Учебник/01 Классическое машинное обучение/05 Оценивание, кросс-валидация и выбор порога|главе об оценивании]].

Для регрессии постоянный прогноз выбирают с учётом функции потерь.
На ответах $(1,2,9)$ среднее равно 4, медиана — 2. Постоянный прогноз 4
даёт MSE $38/3$, а прогноз 2 — $50/3$. По MAE порядок обратный:
$10/3$ для прогноза 4 и $8/3$ для прогноза 2. Среднее минимизирует
сумму квадратов отклонений, медиана — сумму абсолютных отклонений;
вывод приведён в
[[00 Учебник/00 Математические и ML-основания/04 Функции потерь|главе о функциях потерь]].

В scikit-learn такие правила реализованы в `DummyClassifier`
и `DummyRegressor`. Их тоже обучают на обучающей части: например,
среднее для постоянного прогноза нельзя вычислять по проверочным
ответам. Сравнение базовой и сложной модели проводят на одних и тех
же проверочных объектах. Полный пример с California Housing,
MAE и $R^2$ сохранён в оригинале MOOC:
[[05 Источники/Courses/Scikit-learn MOOC/python_scripts/cross_validation_baseline.py|Comparing model performance with a simple baseline]].

### Как обучение связано с ошибкой

Обучающая выборка состоит из пар

$$
\mathcal D=\{(x_i,y_i)\}_{i=1}^{n}.
$$

Для функции $f_\theta$ средняя потеря на ней равна

$$
\hat R(\theta)=\frac1n\sum_{i=1}^{n}
\ell\!\left(y_i,f_\theta(x_i)\right).
$$

Это эмпирический риск. Например, в регрессии с квадратом ошибки
каждый объект вносит $(y_i-f_\theta(x_i))^2$. Линейная модель
подбирает коэффициенты, уменьшая выбранный критерий, иногда вместе
со штрафом за величину коэффициентов. Не каждый алгоритм буквально
находит глобальный минимум этой суммы: дерево строят последовательными
разбиениями, а метод ближайших соседей сохраняет обучающие объекты
для дальнейшего поиска.

Малая ошибка на обучающей таблице не устанавливает качество на новых
наблюдениях. Функцию $f_\theta$, способ её обучения и все преобразования
входа проверяют на данных, которые не использовались для их настройки.

## Что делают fit и predict

В примере MOOC первый классификатор использует ближайших соседей.
При `fit(X_train, y_train)` он сохраняет обучающие объекты и метки.
Для нового объекта `predict(X_new)` находит ближайшие сохранённые
объекты и выбирает наиболее частый класс среди них.

Пусть по одному признаку стажа сохранены наблюдения $(2,1)$,
$(5,0)$ и $(9,0)$, где второе число в паре — метка. Для нового
стажа 3 расстояния равны 1, 2 и 6. При одном соседе прогноз равен 1,
при трёх соседях большинство голосов даёт 0. Число соседей —
гиперпараметр, заданный до `fit`, а сохранённая выборка — состояние,
полученное при обучении.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-predictor-fit.svg|Обучающие признаки и ответы поступают в алгоритм fit; выходом служит сохранённое состояние модели.]]

*Inria, scikit-learn MOOC,
[Predictor.fit](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/figures/api_diagram-predictor.fit.svg),
CC BY 4.0. Алгоритм обучения получает признаки и ответы, затем сохраняет
состояние модели.*

У линейного классификатора сохранённым состоянием будут коэффициенты,
у дерева — выбранные разбиения и значения в листьях. Общий интерфейс
не означает одинаковый алгоритм обучения.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-predictor-predict.svg|Новые признаки и сохранённое состояние входят в predict; новых ответов на входе нет.]]

*Inria, scikit-learn MOOC,
[Predictor.predict](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/figures/api_diagram-predictor.predict.svg),
CC BY 4.0. Для предсказания нужны новые признаки и ранее сохранённое
состояние; будущие ответы не поступают на вход.*

Метод `predict_proba`, если модель его поддерживает, выдаёт оценки
вероятностей классов. Метод `score(X, y)` сравнивает прогнозы с ответами
по принятой в классе метрике. Проверочные ответы участвуют в сравнении,
но не в подборе коэффициентов. У используемого ниже `LogisticRegression`
это accuracy; `score` не выбирает метрику по прикладной задаче.
Для recall, MAE или иной меры нужно явно вызвать соответствующую функцию
или задать `scoring` при оценивании.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-predictor-score.svg|Модель отвечает по проверочным признакам; проверочные метки используются после предсказания для расчёта метрики.]]

*Inria, scikit-learn MOOC,
[Predictor.score](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/figures/api_diagram-predictor.score.svg),
[CC BY 4.0](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/LICENSE).
Сохранённое состояние и testing data дают предсказания; testing target
поступает в отдельный шаг вычисления метрики. Оригинал без перерисовки.*

## Почему предварительная обработка входит в модель

Возьмём клиента со стажем 6 месяцев и платежом 100.
У клиента A стаж 5 месяцев и платёж 80, у B — 1 месяц и платёж 100.
Евклидовы расстояния до них равны $\sqrt{1+400}\approx20{,}02$
и $\sqrt{25+0}=5$. Если выразить платежи в тысячах денежных единиц,
первое расстояние станет $\sqrt{1+0{,}0004}\approx1{,}0002$,
а второе останется равным 5. Ближайший сосед поменялся только
из-за выбора единиц.

Масштабирование задаёт, как различия по отдельным столбцам участвуют
в вычислениях. Стандартизация вычитает среднее обучающего столбца
и делит результат на его стандартное отклонение:

$$
x'_j=\frac{x_j-\mu_j}{s_j}.
$$

Для четырёх стажей $(3,9,3,9)$ среднее равно 6, дисперсия с делителем
$n$ равна 9, стандартное отклонение — 3. Поэтому обучающие значения
превратятся в $(-1,1,-1,1)$, а новый стаж 12 — в $(12-6)/3=2$.
Для платежей $(60,100,60,100)$ среднее равно 80, стандартное
отклонение — 20. Новый платёж 100 преобразуется в 1.

Это соглашение о делителе использует
[StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html).
Для постоянного столбца он берёт масштаб 1, избегая деления на ноль.
Стандартизация не превращает произвольное распределение в нормальное
и не устраняет выбросы.

После такого преобразования расстояния в примере соседей равны
$\sqrt{(1/3)^2+1^2}\approx1{,}054$ до A и $5/3\approx1{,}667$
до B. При согласованном пересчёте обучающего масштаба переход
от рублей к тысячам рублей уже не поменяет эти расстояния.

У линейных моделей масштаб также влияет на численную оптимизацию
и на смысл штрафа за коэффициенты. Если один признак умножить на 100,
то тот же прогноз можно получить с коэффициентом в 100 раз меньше,
но его вклад в L2-штраф уменьшится в 10 000 раз. Поэтому одинаковое
значение регуляризации при разных масштабах может задавать разные
предпочтения между решениями. Деревья с пороговыми разбиениями
по отдельным столбцам обычно не требуют стандартизации.

### Обучение преобразования и его применение

`StandardScaler.fit(X_train)` вычисляет и сохраняет `mean_`
и `scale_`. Метод возвращает сам обученный преобразователь,
а не изменённую таблицу.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-transformer-fit.svg|Fit получает обучающие признаки и сохраняет параметры преобразования.]]

*Inria, scikit-learn MOOC,
[Transformer.fit](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/figures/api_diagram-transformer.fit.svg),
[CC BY 4.0](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/LICENSE).
Обучающие признаки поступают в алгоритм оценки статистик.
Результат сохраняется в состоянии преобразователя. Оригинал без изменений.*

Вызов `transform(X_new)` использует эти числа, не оценивая их заново.
В нашем примере сохранены среднее стажа 6 и масштаб 3;
новый стаж 12 преобразуется в 2.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-transform.svg|Transform применяет сохранённые параметры к новой таблице и возвращает преобразованные признаки.]]

*Inria, scikit-learn MOOC,
[Transformer.transform](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/figures/api_diagram-transformer.transform.svg),
CC BY 4.0. Преобразователь использует сохранённые статистики и выдаёт
изменённые признаки, а не предсказания класса.*

Для скейлера `fit_transform(X_train)` объединяет обучение и применение
на обучающих данных. Сначала из $(3,9,3,9)$ получаются среднее 6
и масштаб 3, затем возвращается $(-1,1,-1,1)$.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-transformer-fit-transform.svg|Fit transform оценивает параметры на обучающей таблице и применяет их к этой же таблице.]]

*Inria, scikit-learn MOOC,
[Transformer.fit_transform](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/figures/api_diagram-transformer.fit_transform.svg),
[CC BY 4.0](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/LICENSE).
Одна обучающая таблица используется для оценки статистик и для
преобразования с этими статистиками. Оригинал без изменений.*

Если заново обучить скейлер на единственной новой строке со стажем 12,
её среднее окажется равным 12, а центрированное значение — нулю.
Классификатор получит 0 вместо ожидаемого 2. Если считать среднее
по обучению и проверке вместе, проверочные данные повлияют на
обученную процедуру. Такое использование отложенной информации
называется утечкой данных. Она нарушает схему оценки; конкретная
величина метрики при этом не обязана улучшаться в каждом эксперименте.

Преобразователь в интерфейсе scikit-learn называется *transformer*.
Это общий термин для объекта с `fit` и `transform`; он не означает
нейросетевую архитектуру Transformer.

### Пропуски и типы столбцов

Пропущенный платёж нельзя автоматически считать нулём: нулевой платёж
и неизвестный платёж означают разные наблюдения. Один из простых
вариантов — заполнение медианой обучающего столбца. Для известных
платежей $(60,80,100)$ медиана равна 80; пропуск заменяют этим числом,
в том числе у новых клиентов.

[SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html)
сохраняет статистики заполнения при `fit`. В конвейере сначала
заполняют пропуски, затем обучают скейлер на полученной таблице.
При необходимости добавляют отдельный индикатор отсутствия значения,
чтобы отличать настоящий платёж 80 от подставленного. Заполнение
не восстанавливает неизвестный истинный платёж; качество такой
замены нужно проверять.

Тип столбца определяют по смыслу. Числовой почтовый индекс остаётся
категорией, а дата, записанная строкой, может понадобиться для
вычисления возраста договора. Автоматическое правило «все строки —
категории» не заменяет проверку схемы.

<span id="смешанные-типы-данных-без-утечки"></span>

## Кодирование категорий и объединение столбцов

Пусть есть три тарифа: `basic`, `premium` и `student`.
Если заменить их числами 0, 1 и 2, линейная модель будет вычислять
вклад этого признака как $0w$, $1w$ и $2w$. Так мы навязали тарифам
порядок и одинаковые приращения вклада между соседними кодами.
Переименование категорий изменит это ограничение.

При one-hot кодировании каждому тарифу соответствует свой столбец:

$$
\begin{aligned}
\text{basic}&\mapsto(1,0,0),\\
\text{premium}&\mapsto(0,1,0),\\
\text{student}&\mapsto(0,0,1).
\end{aligned}
$$

Теперь линейная модель может подобрать отдельный коэффициент
для каждого тарифа. Если категорий много, число столбцов растёт.
Большинство элементов равно нулю, поэтому обычно используют
разреженное хранение. Целочисленное кодирование может подходить
для других моделей или осмысленно упорядоченных категорий;
выбор представления зависит и от признака, и от алгоритма.

Словарь категорий тоже является обученным состоянием.
В нашей таблице есть только `basic` и `premium`: кодировщик,
обученный на ней, выдаст два столбца, а не три. Что делать
с новым тарифом `student`, нужно задать до использования модели.

У
[OneHotEncoder(handle_unknown="ignore")](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html)
неизвестный тариф кодируется нулями во всех столбцах этого признака.
Это предотвращает ошибку выполнения, но не обучает модель распознавать
новый тариф. Если отброшена одна из известных категорий, её код тоже
может быть нулевым; в примере ниже категории не отбрасываются.

### Explicit order and unknown ordinal categories

*Original excerpt: Inria, scikit-learn MOOC,
[Encoding ordinal categories](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/python_scripts/03_categorical_pipeline.py),
CC BY 4.0. The worked code below is a Bookvar addition.*

By default, `OrdinalEncoder` uses a lexicographical strategy to map string
category labels to integers. This strategy is arbitrary and often
meaningless. For instance, suppose the dataset has a categorical variable
named `"size"` with categories such as "S", "M", "L", "XL". We would like the
integer representation to respect the meaning of the sizes by mapping them to
increasing integers such as `0, 1, 2, 3`.
However, the lexicographical strategy used by default would map the labels
"S", "M", "L", "XL" to 2, 1, 0, 3, by following the alphabetical order.

The `OrdinalEncoder` class accepts a `categories` constructor argument to
pass categories in the expected ordering explicitly.

```python
import numpy as np
from sklearn.preprocessing import OrdinalEncoder

sizes = [["S"], ["M"], ["L"], ["XL"]]
alphabetical = OrdinalEncoder().fit(sizes)
ordered_sizes = OrdinalEncoder(
    categories=[["S", "M", "L", "XL"]],
    handle_unknown="use_encoded_value", unknown_value=-1,
).fit(sizes)
np.testing.assert_array_equal(
    alphabetical.transform(sizes).ravel(), [2, 1, 0, 3]
)
np.testing.assert_array_equal(
    ordered_sizes.transform(sizes).ravel(), [0, 1, 2, 3]
)
print(ordered_sizes.transform([["XXL"]]))  # [[-1.]]
```

The explicit order fixes the meaning of comparisons between known sizes.
It does not establish equal physical distances between them. A linear
model using this one column still assigns the same change in its linear
score to S → M as to M → L. One-hot encoding allows separate coefficients.

The code −1 prevents an error for XXL, which was absent during `fit`.
It does not teach the model how XXL affects the target. A downstream
numeric model treats −1 as a number: for example, a threshold can place
it below every known size. The choice of an unknown code therefore needs
to be considered together with the model. The exact API contract is in
[OrdinalEncoder](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OrdinalEncoder.html).

### Numeric thresholds depend on category order

A numeric decision tree splits a column by a condition such as
$x_j\leq t$. Suppose four categories A, B, C and D have labels
0, 1, 0 and 1. With codes A=0, B=1, C=2 and D=3, no single threshold
puts A and C on one side and B and D on the other. A tree restricted
to one split can classify at most three of these four training rows.

Reorder the codes to A=0, C=1, B=2 and D=3. The threshold 1.5 now
separates the two classes exactly. The observations and labels have
not changed; the allowed one-split classifier has changed because
it receives a different numeric representation.

```python
from sklearn.tree import DecisionTreeClassifier

tree_categories = [["A"], ["B"], ["C"], ["D"]]
tree_labels = [0, 1, 0, 1]
stump_scores = []
for order in [["A", "B", "C", "D"], ["A", "C", "B", "D"]]:
    ordinal = OrdinalEncoder(categories=[order])
    numeric_codes = ordinal.fit_transform(tree_categories)
    stump = DecisionTreeClassifier(max_depth=1, random_state=0)
    stump.fit(numeric_codes, tree_labels)
    stump_scores.append(stump.score(numeric_codes, tree_labels))
print(stump_scores)  # [0.75, 1.0]
```

This example concerns numeric-threshold trees, including
`DecisionTreeClassifier`. Algorithms with native categorical splits
can consider groups of categories rather than consecutive numeric codes;
their categorical input must be configured according to that algorithm's
API. Merely applying `OrdinalEncoder` does not enable such splits.
See the [decision-tree mathematical formulation](https://scikit-learn.org/stable/modules/tree.html#mathematical-formulation)
and [[00 Учебник/01 Классическое машинное обучение/03 Деревья решений|the chapter on decision trees]].

### Rare categories and a shared infrequent column

*Original excerpt: Inria, scikit-learn MOOC,
[Evaluate our predictive pipeline](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/python_scripts/03_categorical_pipeline.py),
CC BY 4.0.*

We see that the `"Holand-Netherlands"` category is occurring rarely. This will
be a problem during cross-validation: if the sample ends up in the test set
during splitting then the classifier would not have seen the category during
training and would not be able to encode it.

In scikit-learn, there are some possible solutions to bypass this issue:

* list all the possible categories and provide them to the encoder via the
  keyword argument `categories` instead of letting the estimator automatically
  determine them from the training data when calling fit;
* set the parameter `handle_unknown="ignore"`, i.e. if an unknown category is
  encountered during transform, the resulting one-hot encoded columns for this
  feature will be all zeros;
* adjust the `min_frequency` parameter to collapse the rarest categories
  observed in the training data into a single one-hot encoded feature. If you
  enable this option, you can also set `handle_unknown="infrequent_if_exist"`
  to encode the unknown categories (categories only observed at predict time)
  as ones in that last column.

*Bookvar worked example and qualification of the last option follow.*

Take five invented training rows: France occurs three times,
Holand-Netherlands and Vietnam once each. These counts are chosen for the
example; they are not statistics from Adult Census. With `min_frequency=2`,
the encoder keeps a column for France and combines the two rare countries
in a shared column. The `categories_` attribute still lists the original
known categories; `infrequent_categories_` identifies the grouped ones.

```python
from sklearn.preprocessing import OneHotEncoder

countries = [["France"], ["France"], ["France"],
             ["Holand-Netherlands"], ["Vietnam"]]
grouped = OneHotEncoder(
    min_frequency=2, handle_unknown="infrequent_if_exist",
    sparse_output=False,
).fit(countries)
print(grouped.get_feature_names_out(["country"]).tolist())
# ['country_France', 'country_infrequent_sklearn']
print(grouped.infrequent_categories_[0].tolist())
# ['Holand-Netherlands', 'Vietnam']
print(grouped.transform([["France"], ["Vietnam"], ["Atlantis"]]))
# [[1. 0.]
#  [0. 1.]
#  [0. 1.]]

no_rare_bucket = OneHotEncoder(
    min_frequency=2, handle_unknown="infrequent_if_exist",
    sparse_output=False,
).fit([["France"], ["France"], ["France"]])
print(no_rare_bucket.infrequent_categories_)  # [None]
print(no_rare_bucket.transform([["Atlantis"]]))  # [[0.]]
```

Vietnam was observed during training; Atlantis was not. In the first
encoder both activate the shared column, so a downstream model uses the
same coefficient for them. That coefficient can be learned from the rare
training rows, but it does not provide evidence about an unseen country's
own effect. Grouping sacrifices distinctions between rare categories
in exchange for fewer parameters and more observations per shared column.
Whether this improves held-out performance must be tested.

The second encoder has no rare training categories and therefore no
infrequent column. An unseen country becomes all zeros, just as with
`handle_unknown="ignore"`. Calling `transform` does not add a new column.
Conversely, `handle_unknown="ignore"` produces all zeros for an unknown
country even when a rare-category column exists. These cases follow the
[OneHotEncoder contract](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html).

Counts, grouping and automatically inferred vocabularies must be learned
inside each training fold. An explicit vocabulary may instead come from
a schema known before the experiment. Listing a category in that schema
allows the encoder to represent it; it does not supply training examples
for its coefficient. A missing-value marker such as `?` also needs an
explicit interpretation: the encoder will otherwise treat that string
as an ordinary category.


<a id="target-encoding-cross-fitting"></a>

### Кодирование по целевой переменной

Если у клиентов сотни отделений, one-hot добавит по столбцу на
отделение. Можно заменить код отделения долей уходов среди его
клиентов. Для числового ответа вместо доли берут средний ответ.
Такое преобразование называют *target encoding*. Оно использует
ответы при обучении, но выдаёт число по одному коду отделения.

Проблема возникает, если считать долю по той же таблице, на которой
затем обучается классификатор. У единственного клиента отделения B
метка равна 1. Без сглаживания код B будет равен 1: классификатор
получит ответ к этой же строке как признак. Для клиентов из отделений,
представленных одной строкой, такой код может почти безошибочно
предсказывать обучающие ответы даже тогда, когда номер отделения
ничего не говорит об уходе.

Чтобы редкие категории меньше зависели от нескольких ответов,
оценку сдвигают к общей доле уходов. При постоянном коэффициенте
сглаживания $m$:

$$
e(c)=\frac{s_c+m\bar y}{n_c+m},
$$

где $s_c$ — число уходов в категории $c$, $n_c$ — число её строк,
а $\bar y$ — доля уходов во всей той части данных, по которой
считается код. При $m=2$ и $\bar y=1/2$ единственная положительная
строка даёт код $2/3$ вместо 1. Её ответ всё равно участвовал
в расчёте. Сглаживание уменьшает влияние ответа, но не исключает его.

Для обучающих строк применяют *кросс-фиттинг*: делят обучение на части
и кодируют каждую только по остальным. На схеме документации пять
частей. Для `Fold1` средние считают по остальным четырём, отмеченным
`Train`, а полученные коды подставляют в строки `Fold1`.
Операцию повторяют для остальных частей и возвращают строки
в исходный порядок.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/sklearn-target-encoder-cross-validation.svg|Схема кросс-фиттинга из scikit-learn. Слева пять частей исходной таблицы; внутри каждого из пяти проходов одна часть удерживается для подстановки кодов, остальные используются для расчёта. Справа закодированные части собраны обратно.]]

*The scikit-learn developers, [Target Encoder: cross fitting](https://scikit-learn.org/1.9/modules/preprocessing.html#target-encoder),
[исходный SVG](https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/doc/images/target_encoder_cross_validation.svg),
[BSD-3-Clause](/licenses/scikit-learn-1.9.1-BSD-3-Clause.txt).
Схема из документации версии 1.9.1, без изменений.*

Для расчёта вручную достаточно двух частей. Возьмём четыре учебных
наблюдения. Слева будут строки $(A,1),(C,0)$, справа —
$(A,0),(B,1)$, где второе число — ответ. В каждой части общая доля
уходов равна $1/2$. Для первого A код считаем по правой части.
Там у A один ответ 0, поэтому при $m=2$ код равен $1/3$.
Отделения C справа нет, ему подставляем общую долю $1/2$.
Для второго A используем левую часть, где у A один ответ 1;
получаем $2/3$. Отделение B слева отсутствует и тоже получает $1/2$.

| Строка и ответ | Код по всей таблице при $m=2$ | Код без своей части |
| --- | ---: | ---: |
| A, 1 | $1/2$ | $1/3$ |
| C, 0 | $1/3$ | $1/2$ |
| A, 0 | $1/2$ | $2/3$ |
| B, 1 | $2/3$ | $1/2$ |

У двух строк A закодированные значения различаются: для них
вычислялись две разные оценки. Для новой строки классификатор
уже обучен, поэтому можно использовать статистики по всем четырём
обучающим наблюдениям. Тогда у нового A код будет $1/2$, у
известного B — $2/3$, у неизвестного D — общая доля $1/2$.
Ответы новых клиентов не нужны.

```python
from numpy.testing import assert_allclose
from sklearn.model_selection import KFold
from sklearn.preprocessing import TargetEncoder

offices = [["A"], ["C"], ["A"], ["B"]]
outcomes = [1, 0, 0, 1]
cv = KFold(n_splits=2)  # [A, C] и [A, B] остаются отдельными частями

naive = TargetEncoder(target_type="binary", smooth=0).fit(offices, outcomes)
assert_allclose(naive.transform(offices).ravel(), [1/2, 0, 1/2, 1])

office_encoder = TargetEncoder(target_type="binary", smooth=2, cv=cv)
oof = office_encoder.fit_transform(offices, outcomes)
assert_allclose(oof.ravel(), [1/3, 1/2, 2/3, 1/2])
assert_allclose(office_encoder.transform(offices).ravel(), [1/2, 1/3, 1/2, 2/3])
assert_allclose(office_encoder.transform([["A"], ["B"], ["C"], ["D"]]).ravel(),
                [1/2, 2/3, 1/3, 1/2])
print("Training: 1/3, 1/2, 2/3, 1/2; new A, B, C, D: 1/2, 2/3, 1/3, 1/2")
```

В [`TargetEncoder`](https://scikit-learn.org/1.9/modules/generated/sklearn.preprocessing.TargetEncoder.html)
`fit_transform(X, y)` возвращает коды для обучения классификатора,
вычисленные по частям. В сохранённом энкодере остаются статистики
всего обучения для последующих вызовов `transform`. Поэтому
`fit(X, y).transform(X)` на тех же обучающих строках вернёт другую
матрицу: код B снова использует ответ самой строки.

При внешней кросс-валидации энкодер входит в конвейер. На каждом
разбиении его внутренний кросс-фиттинг выполняется только на
обучающей части. Наружная проверочная часть преобразуется
по сохранённым статистикам, без её ответов. Если несколько строк
принадлежат одному клиенту, исключение одной строки не гарантирует
независимости: внутренние части нужно строить с учётом групп.
При прогнозе будущего допустимы только метки, доступные на дату
прогноза. Случайное разбиение внутренних частей этого не обеспечивает.

### Объединение числовых и категориальных признаков

`ColumnTransformer` направляет числовые и категориальные столбцы
в разные ветви. После преобразования он соединяет результаты
по столбцам. Число строк сохраняется: признаки одного клиента
должны оставаться в одной строке.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-columns.svg|ColumnTransformer подаёт группы столбцов в разные преобразователи и соединяет их выходы по столбцам.]]

*Inria, scikit-learn MOOC,
[ColumnTransformer](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/figures/api_diagram-columntransformer.svg),
CC BY 4.0. Ветви обрабатывают разные группы столбцов, затем объединяют
выходы в одну матрицу для модели. Это общая схема курса; в нашем учебном
примере будет три входных и четыре выходных столбца.*

<span id="train-validation-и-test--разные-полномочия"></span>

## Обучение всего конвейера

Пусть $T_\phi$ обозначает предварительную обработку с сохранёнными
медианами, средними, масштабами и словарём, а $g_\theta$ — классификатор.
Предсказание имеет вид

$$
f_{\phi,\theta}(x)=g_\theta(T_\phi(x)).
$$

При обучении сначала получают состояние преобразований $\phi$
по обучающей части, затем вычисляют преобразованные признаки
и обучают на них классификатор. При предсказании используют
уже сохранённые $\phi$ и $\theta$.

В нашем примере медианы, масштабы и словарь определяются только
по признакам. Предварительная обработка может использовать и ответы,
как [[00 Учебник/00 Математические и ML-основания/05 Train, validation и test|отбор признаков с SelectKBest]].
Для таких шагов [Pipeline.fit](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html#sklearn.pipeline.Pipeline.fit)
передаёт обучающие ответы также преобразователю.

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-pipeline-fit.svg|Pipeline.fit обучает преобразователи, затем подаёт обработанные признаки и ответы в алгоритм обучения модели.]]

*Inria, scikit-learn MOOC,
[Pipeline.fit](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/figures/api_diagram-pipeline.fit.svg),
CC BY 4.0. Во время обучения преобразования получают своё состояние
и передают обработанные обучающие признаки следующему шагу.
Показан случай, когда преобразование не использует ответы, как в нашей
обработке числовых столбцов и тарифов.*

![[00 Учебник/Assets/Figures/curated/classical-ml-pipeline/mooc-pipeline-predict.svg|Pipeline.predict передаёт новую строку через обученные преобразователи и модель, не меняя сохранённого состояния.]]

*Inria, scikit-learn MOOC,
[Pipeline.predict](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/figures/api_diagram-pipeline.predict.svg),
CC BY 4.0. Новая строка проходит те же преобразования; их повторное
обучение в этот момент не выполняется.*

Следующий пример полностью воспроизводит преобразования маленькой
таблицы из начала главы. Четырёх строк недостаточно для оценки
реального риска ухода; они нужны, чтобы проследить работу API.
Код не загружает внешние данные.

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

X_train = pd.DataFrame({
    "tenure_months": [3, 9, 3, 9],
    "monthly_spend": [60, 100, 60, 100],
    "plan": ["basic", "premium", "premium", "basic"],
})
y_train = np.array([1, 0, 0, 1])

numeric = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
)
categorical = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
)
preprocess = ColumnTransformer([
    ("num", numeric, ["tenure_months", "monthly_spend"]),
    ("cat", categorical, ["plan"]),
])
model = make_pipeline(
    preprocess, LogisticRegression(C=1., solver="lbfgs", max_iter=1000)
)
model.fit(X_train, y_train)

X_new = pd.DataFrame({
    "tenure_months": [12, np.nan],
    "monthly_spend": [100, 80],
    "plan": ["basic", "student"],
})
fitted_preprocess = model.named_steps["columntransformer"]
encoded = fitted_preprocess.transform(X_new)
print(encoded)
# [[2. 1. 1. 0.]
#  [0. 0. 0. 0.]]

fitted_numeric = fitted_preprocess.named_transformers_["num"]
scaler = fitted_numeric.named_steps["standardscaler"]
mean_before = scaler.mean_.copy()
probabilities = model.predict_proba(X_new)
np.testing.assert_array_equal(scaler.mean_, mean_before)
print(probabilities.shape)  # (2, 2): строка на клиента, столбец на класс
```

В `ColumnTransformer` сначала указана числовая ветвь, затем
категориальная. Поэтому порядок выходных столбцов здесь:
стаж, платёж, индикатор `basic`, индикатор `premium`.
Первая строка становится $(2,1,1,0)$. Во второй пропущенный стаж
заменён медианой 6 и после центрирования даёт 0; платёж 80 тоже
даёт 0, а неизвестный тариф превращается в $(0,0)$.

Плотный выход `sparse_output=False` выбран для просмотра этой
небольшой матрицы. Для таблиц с большим числом категорий обычно
оставляют разреженный выход.

### От обученных коэффициентов к вероятности

Вызов `fit` уже подобрал коэффициенты классификатора. Они хранятся
в `coef_`, смещение — в `intercept_`. В нашем двоичном примере
`coef_` имеет форму $(1,4)$: один вектор из четырёх коэффициентов.
По тем же четырём столбцам, которые выдал `ColumnTransformer`,
получаем примерно следующие значения:

| Выходной признак | Коэффициент |
|---|---:|
| Стаж после стандартизации | 0 |
| Платёж после стандартизации | 0 |
| Индикатор basic | 0.674830 |
| Индикатор premium | −0.674830 |

Смещение практически равно нулю. Это результат обучения приведённого
кода с scikit-learn 1.9.1, округлённый для таблицы. Последние разряды
зависят от численной точности и настроек оптимизатора.
Форма коэффициентов, порядок классов и методы получения прогнозов
описаны в [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).

В учебной таблице basic всегда соответствует ответу 1, premium — 0.
Для обоих тарифов есть по одному клиенту с малым и большим стажем
и платежом. Эти два числовых признака не разделяют классы;
их коэффициенты в найденном решении равны нулю.
По четырём строкам нельзя заключить, что они бесполезны
для реального прогноза ухода.

В этом вызове `LogisticRegression` применяется L2-регуляризация.
Параметр `C` задаёт обратную силу штрафа; здесь `C=1`.
Увеличение модулей двух ненулевых весов приблизило бы вероятности
обучающих ответов к единице, но увеличило бы штраф за веса.
Найденное решение учитывает обе величины.

Первая новая строка после обработки равна $(2,1,1,0)$.
Ненулевой вклад даёт индикатор basic, поэтому её линейная оценка
равна его коэффициенту плюс смещение. Логистическая регрессия
преобразует эту оценку $z$ в вероятность класса 1:

$$
\begin{aligned}
z_1&\approx0{,}674830,\\
p_1&=\frac1{1+\exp(-z_1)}\\
&\approx0{,}662584.
\end{aligned}
$$

Во второй строке все четыре признака равны нулю, поэтому остаётся
только смещение: $z_2\approx0$, $p_2\approx0{,}5$.
Нулевой код неизвестного тарифа не означает отсутствие риска.
В этой строке модель не получила ни одного ненулевого признака;
при других значениях числовых столбцов прогноз мог бы быть другим.

Продолжим тот же сеанс Python и проверим расчёт с обученными весами:

```python
classifier = model.named_steps["logisticregression"]
weights = classifier.coef_[0]
bias = classifier.intercept_[0]
logits_from_parts = encoded @ weights + bias
positive_probability = 1. / (1. + np.exp(-logits_from_parts))

positive_column = list(model.classes_).index(1)
np.testing.assert_allclose(
    logits_from_parts, model.decision_function(X_new)
)
np.testing.assert_allclose(
    positive_probability, probabilities[:, positive_column]
)
print(np.round(weights, 6))  # [0. 0. 0.67483 -0.67483]
print(np.round(positive_probability, 6))  # [0.662584 0.5]
```

В нашем примере `classes_` равен `(0, 1)`, и второй столбец
`predict_proba` относится к уходу. Порядок нужно узнавать по `classes_`,
а не по смыслу имени переменной или названию тарифа.
При пороге $0{,}7$ первая строка не попадёт в список,
при пороге $0{,}6$ — попадёт. Порог изменяет решение после расчёта
вероятности и сам по себе не переобучает классификатор.
Функция потерь и подбор его коэффициентов выведены в следующей главе.

### Что меняется при кросс-валидации

В каждом разбиении весь конвейер обучается заново на своей обучающей
части. Например, для значений стажа $(0,2)$ скейлер сохраняет среднее 1.
Если в проверочной части находится значение 100, оно не меняет это
среднее. Скейлер, заранее обученный на $(0,2,100)$, сохранил бы 34:
такая предварительная обработка уже использовала проверочный объект.

В инструменты кросс-валидации передают необученный `Pipeline`,
а не матрицу, заранее преобразованную по всей выборке. Каждый
обученный экземпляр получает свои статистики и коэффициенты.
После выбора гиперпараметров конвейер можно заново обучить
на всех разрешённых обучающих данных; окончательная тестовая
часть остаётся вне этой процедуры.

`Pipeline` объединяет шаги, которые в него включили. Он не исправляет
признак из будущего, пересечение клиентов или отбор признаков,
заранее проведённый по всей таблице. Примеры правильного и
ошибочного использования преобразований приведены в документации
[Common pitfalls, §§12.1–12.2](https://scikit-learn.org/stable/common_pitfalls.html).

<span id="полный-цикл"></span>

## От функции потерь к качеству решения

Функция потерь при обучении и мера полезности готового решения могут
различаться. Логистическая регрессия подбирает вероятностную модель
с помощью log loss, а служба поддержки располагает бюджетом звонков.
Для неё нужно проверить, насколько хорошо модель ранжирует клиентов
в пределах этого бюджета.

Возьмём шесть проверочных прогнозов, уже отсортированных по убыванию:

| Оценка риска | Наблюдаемый уход |
| ---: | ---: |
| 0,9 | 1 |
| 0,8 | 0 |
| 0,7 | 1 |
| 0,6 | 0 |
| 0,4 | 1 |
| 0,2 | 0 |

При бюджете два звонка в список попадают первые двое:
precision равен $1/2$, recall — $1/3$. Порог $0{,}5$ отберёт
четверых, с precision $2/4$ и recall $2/3$, но превысит бюджет.
Поэтому качество нужно считать для правила отбора,
которое действительно будет применяться.

<span id="сквозной-пример-кому-позвонить-сегодня"></span>

### Риск ухода и эффект звонка

Высокий риск не показывает, кому звонок поможет. Клиент может уйти
независимо от разговора; другой клиент с меньшим риском может остаться
именно благодаря звонку. Метки ухода позволяют учить прогноз риска
в условиях, при которых они были собраны. Чтобы оценить дополнительное
удержание от вмешательства, нужны данные, позволяющие сравнить исходы
со звонком и без него, например рандомизированная проверка.

Для задачи обнаружения риска можно заранее задать полезность

$$
\begin{aligned}
U(t)&=V_{TP}TP(t)-C_{FP}FP(t)\\
&\quad-C_{FN}FN(t),
\end{aligned}
$$

где $V_{TP}$ — ценность обнаружения случая ухода,
$C_{FP}$ — цена ложной тревоги, $C_{FN}$ — цена пропуска.
Эти величины описывают выбранную функцию оценки. Называть её
полученной выручкой от звонков без оценки эффекта вмешательства
нельзя.

Горизонт тоже входит в постановку. Уход за 7 дней и за 30 дней
даёт разные ответы для одних и тех же клиентов. Если прогноз нужно
выдавать до первого платежа, история платежей больше не является
допустимым входом. В обоих случаях требуется заново собрать данные
и проверить процедуру.

## Диагностика до сравнения сложных моделей

При слишком высоком качестве сначала проверяют происхождение
признаков, повторяющиеся строки и совпадение клиентов между частями.
Если конвейер был настроен по тестовой метрике, окончательная
проверка перестала быть независимой.

При низком качестве проверяют несколько конкретных строк от
источника до прогноза: совпадают ли дата, единицы и порядок
столбцов; верно ли рассчитана метка; сколько значений заменено
импутацией; известны ли кодировщику тарифы. После этого разбирают
ошибки по времени и группам клиентов. Общая метрика может скрывать
то, что модель перестала работать на новом тарифе или в последнем
месяце.

Для повторного применения сохраняют весь обученный конвейер:
медианы заполнения, средние и масштабы, словарь и порядок
категорий, коэффициенты, порядок классов и правило отбора клиентов.
Новая строка должна проходить тот же путь, что и проверочная
строка в эксперименте.

<a id="практика-и-первоисточники"></a>

## Источники

Основное объяснение интерфейса и преобразований опирается
на шесть материалов scikit-learn MOOC.
Полные оригиналы сохранены на английском, без сокращения до аннотаций:

- [[05 Источники/Courses/Scikit-learn MOOC/python_scripts/01_tabular_data_exploration.py|First look at our dataset]] — объект, признаки, целевая переменная, типы и исследование Adult Census;
- [[05 Источники/Courses/Scikit-learn MOOC/python_scripts/02_numerical_pipeline_introduction.py|First model with scikit-learn]] — обучение, предсказание и оценивание модели;
- [[05 Источники/Courses/Scikit-learn MOOC/python_scripts/02_numerical_pipeline_scaling.py|Preprocessing for numerical features]] — статистики скейлера и последовательность fit/transform;
- [[05 Источники/Courses/Scikit-learn MOOC/python_scripts/03_categorical_pipeline.py|Encoding of categorical variables]] — порядковое и one-hot кодирование, неизвестные категории;
- [[05 Источники/Courses/Scikit-learn MOOC/python_scripts/03_categorical_pipeline_column_transformer.py|Using numerical and categorical variables together]] — объединение ветвей в один конвейер;
- [[05 Источники/Courses/Scikit-learn MOOC/python_scripts/cross_validation_baseline.py|Comparing model performance with a simple baseline]] — сравнение с постоянным прогнозом.

Исходный код курса зафиксирован на
[коммите 0cc70c4](https://github.com/INRIA/scikit-learn-mooc/tree/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6),
лицензия [CC BY 4.0](https://github.com/INRIA/scikit-learn-mooc/blob/0cc70c41c640578c28eb7fd38d8c1c19e09c8aa6/LICENSE).
Условные таблицы клиентов и расчёты в этой главе добавлены
для разбора механизма; это не результаты экспериментов на Adult Census.

Предыдущая глава:
[[02 Areas/ML & DL/00 Учебник/01 Классическое машинное обучение/00 Карта модуля|Карта модуля и источники]].
Далее:
[[00 Учебник/01 Классическое машинное обучение/02 Линейная регрессия и классификация|Линейная регрессия и классификация]].
