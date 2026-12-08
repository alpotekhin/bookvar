---
title: GRPO и DeepSeek-R1
type: textbook-chapter
status: canonical
last_updated: 2026-12-08
last_verified: 2026-12-08
reference_terms:
  - label: "GRPO: сравнение ответов на один запрос"
    label_en: "GRPO: comparing responses to one prompt"
    anchor: grpo-overview
  - label: "Расчёт группового преимущества и однородные группы"
    label_en: "Group advantages and uniform-reward groups"
    anchor: grpo-group-example
  - label: "От награды за ответ к токеновому градиенту"
    label_en: "From outcome rewards to token gradients"
    anchor: grpo-estimator
  - label: "Clipping при положительном и отрицательном преимуществе"
    label_en: "Clipping with positive and negative advantages"
    anchor: grpo-signed-clipping
  - label: "Целевая функция GRPO"
    label_en: "The GRPO objective"
    anchor: grpo-objective
  - label: "Оценка KL и различие её градиентов"
    label_en: "The KL estimator and its different gradients"
    anchor: grpo-kl-estimator
  - label: "Текущая, старая и опорная модели"
    label_en: "Current, old, and reference policies"
    anchor: grpo-policy-versions
  - label: "Реализация групповой оценки и маскирования"
    label_en: "Group estimation and response masking"
    anchor: grpo-implementation
  - label: "Процессные награды и суммы будущих оценок"
    label_en: "Process rewards and future-step sums"
    anchor: grpo-process-rewards
  - label: "Нормировка наград по сложности запроса"
    label_en: "Reward normalization and prompt difficulty"
    anchor: grpo-normalizations
  - label: "Нормировка по длине и накопление градиента"
    label_en: "Length normalization and gradient accumulation"
    anchor: grpo-length-normalization
  - label: "Взвешивание данных в GRPO, Dr. GRPO, RFT и MaxRL"
    label_en: "Data weighting in GRPO, Dr. GRPO, RFT, and MaxRL"
    anchor: drgrpo-rft-maxrl
  - label: "Смещение группового среднего и leave-one-out"
    label_en: "Group-mean bias and leave-one-out baselines"
    anchor: grpo-baseline-bias
  - label: "Dr. GRPO: отказ от двух нормировок"
    label_en: "Dr. GRPO: removing two normalizations"
    anchor: grpo-dr-grpo
  - label: "Rejection fine-tuning: обучение на отобранных решениях"
    label_en: "Rejection fine-tuning: learning from selected solutions"
    anchor: grpo-rft
  - label: "MaxRL: популяционные веса и конечная группа"
    label_en: "MaxRL: population weights and finite groups"
    anchor: grpo-maxrl
  - label: "MaxRL и пропуск полностью неуспешных групп"
    label_en: "MaxRL and skipped all-failure groups"
    anchor: grpo-maxrl-zero-groups
  - label: "Контролируемое сравнение RL-методов"
    label_en: "Controlled comparisons of RL methods"
    anchor: grpo-controlled-ablation
  - label: "DAPO: отбор групп, отсечение и штраф за длину"
    label_en: "DAPO: dynamic sampling, clipping, and length penalties"
    anchor: dapo-dynamic-sampling
  - label: "KL, варианты функции потерь и настройки TRL"
    label_en: "KL, loss variants, and TRL settings"
    anchor: grpo-kl-settings
  - label: "Проверяемая конфигурация GRPOConfig"
    label_en: "A checkable GRPOConfig configuration"
    anchor: grpo-trl-config
  - label: "Расхождение генерации и обучения, температура и support"
    label_en: "Inference/training mismatch, temperature, and support"
    anchor: grpo-sampling-mismatch
  - label: "Устаревшие генерации: токеновое и полное перевзвешивание"
    label_en: "Stale rollouts: token and full-trajectory reweighting"
    anchor: offpolicy-ratios
  - label: "GSPO: геометрическое среднее и последовательностный clipping"
    label_en: "GSPO: geometric means and sequence-level clipping"
    anchor: gspo
  - label: "Различия R1-Zero и полного R1"
    label_en: "R1-Zero versus the full R1 pipeline"
    anchor: reasoning-case-studies
  - label: "R1-Zero: генерации, обновления и смена reference"
    label_en: "R1-Zero: rollouts, updates, and reference refreshes"
    anchor: grpo-r1-zero
  - label: "DeepSeek-R1: cold start, RL, отбор данных и повторный SFT"
    label_en: "DeepSeek-R1: cold start, RL, data selection, and a second SFT"
    anchor: grpo-r1-pipeline
  - label: "Kimi k1.5: partial rollouts, replay и маски"
    label_en: "Kimi k1.5: partial rollouts, replay, and masks"
    anchor: grpo-kimi-partial-rollouts
  - label: "Квадратичная цель Kimi k1.5"
    label_en: "Kimi k1.5's quadratic objective"
    anchor: grpo-kimi-objective
  - label: "Kimi k1.5: бонус за длину и неверные ответы"
    label_en: "Kimi k1.5: length rewards and incorrect answers"
    anchor: grpo-kimi-length-reward
  - label: "Qwen3: четыре стадии и режимы think/no_think"
    label_en: "Qwen3: four stages and think/no_think modes"
    anchor: grpo-qwen3-stages
  - label: "Самокоррекция: наблюдаемый текст и границы выводов"
    label_en: "Self-correction: observed text and limits of inference"
    anchor: grpo-self-correction
  - label: "Сбои GRPO и диагностические показатели"
    label_en: "GRPO failures and diagnostic metrics"
    anchor: grpo-failures
  - label: "Открытые реализации GRPO и границы воспроизведения"
    label_en: "Open GRPO implementations and reproduction limits"
    anchor: grpo-open-implementations
aliases:
  - Group Relative Policy Optimization
  - R1-Zero и DeepSeek-R1
prerequisites:
  - "[[02 Areas/ML & DL/00 Учебник/12 Post-training и Alignment/06 RLVR и verifiers]]"
previous: "[[00 Учебник/12 Post-training и Alignment/06 RLVR и verifiers]]"
next:
  - "[[02 Areas/ML & DL/00 Учебник/12 Post-training и Alignment/08 Reasoning distillation]]"
primary_sources:
  - https://arxiv.org/abs/2402.03300
  - https://arxiv.org/abs/2501.12948
  - https://arxiv.org/abs/2503.20783
  - https://arxiv.org/abs/2503.14476v2
  - https://arxiv.org/abs/2506.14245v2
  - https://arxiv.org/abs/2602.02710
  - https://arxiv.org/abs/2507.18071
  - https://arxiv.org/abs/2501.12599
  - https://arxiv.org/abs/2505.09388
  - https://arxiv.org/abs/2505.24298v2
source_unit_id:
  - assignment-05-reasoning-rl-setting-and-notation
  - assignment-05-deliverable-baseline-calcs-003
  - assignment-05-deliverable-baseline-calcs-004
  - assignment-05-deliverable-derive-difficulty-reweightings-023
  - assignment-05-deliverable-derive-difficulty-reweightings-024
  - assignment-05-deliverable-derive-difficulty-reweightings-025
  - assignment-05-deliverable-derive-surrogate-objectives-030
  - assignment-05-deliverable-think-about-advantage-normalization-026
  - assignment-05-deliverable-think-about-importance-reweighting-032
  - assignment-05-deliverable-think-about-length-normalization-019
  - assignment-05-deliverable-think-about-rft-022
  - assignment-05-on-policy-grpo-derivation
  - assignment-05-task-aggregate-loss-across-microbatch-constant
  - assignment-05-task-aggregate-loss-across-microbatch-sequence
  - assignment-05-task-baseline-calcs
  - assignment-05-task-compute-group-normalized-rewards-grpo
  - assignment-05-task-compute-group-normalized-rewards-drgrpo
  - assignment-05-task-compute-group-normalized-rewards-maxrl
  - assignment-05-task-derive-difficulty-reweightings
  - assignment-05-task-derive-surrogate-objectives
  - assignment-05-task-think-about-advantage-normalization
  - assignment-05-task-think-about-importance-reweighting
  - assignment-05-task-think-about-length-normalization
  - assignment-05-task-think-about-rft
  - lecture-16-grpo
  - lecture-16-grpo-bias-failures
  - lecture-16-kimi-case
  - lecture-16-qwen-case
  - lecture-16-r1-case
  - lecture-16-rlvr-experiments
---

# GRPO и DeepSeek-R1

<a id="rlvr-notation"></a>
<!-- source_unit_id: assignment-05-reasoning-rl-setting-and-notation -->

На уравнение $3x+6=18$ модель дала четыре ответа. Два раза она записала
число 4 в нужном формате; ещё один верный ответ не прошёл разбор,
а за запись с числом 12 проверка засчитала только формат.
В [[00 Учебник/12 Post-training и Alignment/06 RLVR и verifiers#rlvr-equation-example|главе о RLVR]]
мы получили четыре награды: $1.1$, $0$, $1.1$ и $0.1$.
В GRPO из каждой вычитают среднюю награду за это же уравнение.
Два ответа оказываются выше среднего, два — ниже.

<a id="grpo-overview"></a>
<a id="grpo-group-example"></a>
<span id="где-находится-grpo"></span>
<span id="сквозной-численный-пример"></span>

## Преимущество ответа в группе

В GRPO (*Group Relative Policy Optimization*) несколько ответов на один
запрос образуют группу. В
[[00 Учебник/12 Post-training и Alignment/04 Policy gradient и PPO для LLM|PPO]]
базовый уровень даёт обучаемый критик. В GRPO его вычисляют из самих
попыток решить задачу: награды за другие запросы в это среднее не входят.
Награду может вернуть программа, как в нашем примере, или обученная
модель, как в исходном
[DeepSeekMath, §4.1](https://arxiv.org/html/2402.03300v3#S4.SS1).

| Ответ | Результат проверки | Награда |
|---|---|---:|
| $o_1$: `FINAL: 4` | Верное число | 1,1 |
| $o_2$: `Ответ 4` | Парсер не извлёк число | 0 |
| $o_3$: `FINAL: 4.0` | Верное число | 1,1 |
| $o_4$: `FINAL: 12` | Неверное число в правильном формате | 0,1 |

Из каждой награды вычитают среднее $\bar r$ и делят разность на
стандартное отклонение $s$ с небольшой добавкой в знаменателе:

$$
\hat A_i=\frac{r_i-\bar r}{s+\varepsilon_{norm}}.
$$

Награды нашей группы:

$$r=(1.1,0,1.1,0.1).$$

Их среднее:

$$\bar r=\frac{1.1+0+1.1+0.1}{4}=0.575.$$

Четыре отклонения равны $0.525$, $-0.575$, $0.525$ и $-0.475$.
Их квадраты в сумме дают 1,1075. Делим на число ответов:

$$
s=\sqrt{\frac{1.1075}{4}}\approx0.5262.
$$

Отсюда получаем преимущества:

$$
\hat A\approx(0.998,-1.093,0.998,-0.903).
$$

Оба извлечённых правильных числа получили положительный вес. У записи с
числом 12 преимущество отрицательное, хотя она принесла 0,1 за формат:
награда оказалась ниже среднего. Если бы все числа были неверны, этот же
балл за формат мог бы дать положительное преимущество. Знак сообщает,
как оценён ответ относительно своей группы, а не верен ли он.

Если все четыре ответа получили 1,1, то $s=0$, а после вычитания среднего
все преимущества равны нулю. Так же ведёт себя группа из одних нулей.
Штраф по KL при этом может менять параметры, даже если награда четырёх
ответов не дала направления для шага. При $G=1$ вычитается единственная
награда из самой себя, поэтому для сравнения нужны хотя бы два ответа.

Сумму квадратов мы разделили на $G$. С поправкой Бесселя ($G-1$)
получилось бы $s\approx0.6076$ вместо 0,5262, поэтому при сверке
реализаций нужно смотреть, как они считают стандартное отклонение.
В листинге оно вычисляется с делителем $G$, а в знаменатель
преимущества добавляется $10^{-4}$.

В первой схеме Ламберта блок `Value Model` передаёт оценки ценности
в GAE. Во второй схеме критика нет: блок справа вычисляет преимущества
из наград $r_1,\ldots,r_G$ одной группы. Опорная модель остаётся в обеих
схемах, но в GRPO её оценки входят непосредственно в штраф функции потерь.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/ppo-2026-10-24/ppo-framework.png|PPO: policy and value models, frozen reference and reward models, and GAE]]

*Nathan Lambert, [RLHF Book — PPO](https://rlhfbook.com/c/06-policy-gradients).
GAE combines value predictions with rewards that include the KL penalty.
The value model and policy are trained; the reference and reward models
are frozen in this schematic. The GRPO diagram below replaces the value
model and GAE with a comparison among responses to the same prompt.
[Complete original PNG](https://github.com/natolambert/rlhf-book/blob/3f573487c58548c16a548cd5fb8979a0189384c7/book/images/ppo_tikz.png),
unchanged; [MIT license notice](/licenses/rlhf-book-MIT.txt).
The original paper comparison is linked as
[DeepSeekMath, Figure 4](https://arxiv.org/pdf/2402.03300#page=13).*

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/grpo-review-2026-09/group-advantages.png|GRPO: rewards and group-relative advantages without a value model]]

*Модель порождает несколько ответов, оценщик присваивает им награды, а среднее
и стандартное отклонение вычисляются отдельно для этой группы. Опорная модель
нужна для штрафа по KL, а не для вычисления средней награды. Nathan Lambert,
[RLHF Book, Reinforcement Learning](https://rlhfbook.com/c/06-policy-gradients),
[исходный рисунок](https://github.com/natolambert/rlhf-book/blob/3f573487c58548c16a548cd5fb8979a0189384c7/book/images/grpo_tikz.png), MIT.*

<span id="от-награды-за-ответ-к-обновлению-отдельных-токенов"></span>

## Преимущество ответа и вероятность токена

<a id="grpo-estimator"></a>
<!-- source_unit_id: assignment-05-task-baseline-calcs -->
<!-- source_unit_id: assignment-05-deliverable-baseline-calcs-003 -->
<!-- source_unit_id: assignment-05-deliverable-baseline-calcs-004 -->
<!-- source_unit_id: lecture-16-grpo -->
<!-- source_unit_id: assignment-05-on-policy-grpo-derivation -->

Ответы породила сохранённая копия модели $\pi_{old}$. Обозначим префикс
перед токеном через $s_{i,t}=(q,o_{i,<t})$, логарифм условной вероятности токена — через
$l_{i,t}(\theta)=\log\pi_\theta(o_{i,t}\mid s_{i,t})$;
$l_{i,t}(old)$ обозначает тот же логарифм для модели, породившей ответы.
Для каждого токена ответа вычисляется отношение

$$
\rho_{i,t}(\theta)=\exp\bigl(l_{i,t}(\theta)-l_{i,t}(old)\bigr).
$$

Чтобы понять, какие параметры затронет награда за текст, начнём с
вероятности всего ответа. Это произведение условных вероятностей
его токенов, поэтому градиент логарифма вероятности складывается
из градиентов по отдельным позициям:

$$
\nabla_\theta\log\pi_\theta(o_i\mid q)
=\sum_t\nabla_\theta l_{i,t}(\theta).
$$

В оценке REINFORCE одно преимущество умножается на всю сумму. Если ответ
начался с верного переноса шестёрки, но закончился ошибкой при делении,
оба участка получают вес неудачного ответа. Итоговая награда не указывает,
на каком шаге возникла ошибка.

GRPO сохраняет эту общую оценку $\hat A_i$, но применяет отношение вероятностей
и ограничение PPO к каждому токену. Это вспомогательная целевая функция
для обновления по уже собранным ответам:

$$
\begin{aligned}
\rho^c_{i,t}&=\operatorname{clip}(\rho_{i,t},1-\epsilon,1+\epsilon),\\
L^{clip}_{i,t}&=\min(\rho_{i,t}\hat A_i,\rho^c_{i,t}\hat A_i).
\end{aligned}
$$

<a id="grpo-signed-clipping"></a>

<span id="ручной-расчёт-ограничения"></span>

### Ограничение при двух знаках преимущества

Пусть $\epsilon=0.2$. Возьмём по одному токену из двух ответов на уравнение.

- Для $o_1$, где проверка приняла число 4, $\hat A_1=0.998$, отношение вероятностей токена выросло до
  $\rho=1.35$. Неограниченное слагаемое равно $1.35\cdot0.998=1.347$, ограниченное —
  $1.2\cdot0.998=1.198$. Минимум равен 1,198 и не меняется, пока $\rho>1.2$.
- Для $o_2$, где парсер отверг формат, $\hat A_2=-1.093$, отношение упало до $0.70$.
  Неограниченное слагаемое равно $-0.765$, ограниченное — $0.8\cdot(-1.093)=-0.874$. Минимум равен
  $-0.874$ и остаётся таким, пока $\rho<0.8$.

Функция потерь равна отрицательному среднему $L^{clip}$, поэтому градиентный
спуск максимизирует ограниченную целевую функцию. Ограничение одностороннее:
если вероятность токена из успешного ответа, напротив, упала до $0.7$ от прежней,
слагаемое $0.7\hat A$ остаётся активным и подталкивает её вверх. При прежней
вероятности токена 0,10 рост до 0,135 даёт постоянное слагаемое, а падение
до 0,07 оставляет ненулевую производную. Параметры общие
для всех токенов, поэтому даже при нулевой производной этого слагаемого
другие слагаемые могут изменить вероятность данного токена.

<a id="grpo-first-update"></a>

### Один шаг на четырёх ответах

Заменим четыре текста четырьмя действиями по одному токену. Условимся,
что в собранной группе каждое действие встретилось один раз, а начальные
логиты равны нулю: вероятность каждого токена $1/4$. В начале шага все
$\rho_i=1$, ограничение не сработало. Старые вероятности в знаменателе
сохранены без градиента, поэтому производная отношения не равна нулю:
$\nabla\rho_i=\rho_i\nabla\log\pi_\theta(o_i\mid q)$.

Если убрать штраф по KL, первый шаг градиентного подъёма с темпом 1
прибавит к логиту $j$ величину $\hat A_j/4$. Общая для всех ответов
часть производной по этому логиту, $-\pi_\theta(o_j\mid q)\sum_i\hat A_i/4$,
исчезает: сумма преимуществ равна нулю. Здесь $p$ — новая вероятность
ответа, а $\rho=p/(1/4)$ — её отношение к сохранённой.

| Ответ | Логит | $p$ | $\rho$ |
|---|---:|---:|---:|
| $o_1$ | 0,2494 | 0,3111 | 1,2442 |
| $o_2$ | −0,2731 | 0,1845 | 0,7378 |
| $o_3$ | 0,2494 | 0,3111 | 1,2442 |
| $o_4$ | −0,2256 | 0,1934 | 0,7737 |

У двух ответов с положительным преимуществом отношение вероятностей
стало больше 1,2, у остальных — меньше 0,8. Если повторно взять ту же
группу, все четыре слагаемых попадут на плато, и градиент от награды
обнулится. Ограничение не помешало
первому шагу пересечь границы; оно изменило производную после пересечения.
В настоящей модели на те же параметры действуют другие ответы и штраф
по KL, а после новой генерации обновится и знаменатель.

<a id="grpo-objective"></a>

<span id="полная-целевая-функция"></span>

## Функция потерь и штраф по KL

Обозначим оценку KL для выбранного токена через $\hat k_{i,t}$.
В исходном GRPO сначала усредняют слагаемые по токенам ответа, затем по
ответам группы:

$$
\begin{aligned}
\mathcal L_{GRPO}&=\frac1G\sum_i\mathcal L_i,\\
\mathcal L_i&=-\frac1{|o_i|}\sum_t
\left[L^{clip}_{i,t}-\beta\hat k_{i,t}\right].
\end{aligned}
$$

<a id="grpo-kl-estimator"></a>

DeepSeekMath оценивает KL по выбранному токену, не суммируя по всему
словарю. Если
$u_{i,t}=\pi_{ref}(o_{i,t}\mid s_{i,t})/\pi_\theta(o_{i,t}\mid s_{i,t})$, то

$$
\hat k_{i,t}=u_{i,t}-\log u_{i,t}-1.
$$

Она равна нулю при $u=1$ и неотрицательна для любого $u>0$. Например, при
$u=2$ получаем $2-\log2-1\approx0.3069$. Неотрицательность следует из
неравенства $\log u\le u-1$.

Зафиксируем префикс и допустим, что обе стратегии допускают одни и те же
токены. Если выбрать токен из текущей стратегии $\pi_\theta$, то в
[оценке DeepSeekMath, уравнение 4](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS1)
первое слагаемое в среднем обнуляется, а второе даёт
$D_{KL}(\pi_\theta\|\pi_{ref})$:

$$
\begin{aligned}
\mathbb E_{o\sim\pi_\theta}[u-1]&=0,\\
\mathbb E_{o\sim\pi_\theta}[-\log u]
&=D_{KL}(\pi_\theta\|\pi_{ref}).
\end{aligned}
$$

После нескольких обновлений сохранённые токены всё ещё распределены по
$\pi_{old}$, поэтому их среднее без поправки уже не обязано совпадать с этим
KL. Даже когда токены взяты из текущей стратегии, при вычислении градиента
по уже собранной выборке их не пересэмплируют. Поэтому равенство ожиданий
не обещает равенства градиентов.

Например, пусть текущие вероятности двух токенов равны $(0.6,0.4)$, а
опорные — $(0.5,0.5)$. Если точно усреднить указанную оценку по текущим
вероятностям, получится $D_{KL}=0.020136$. Но при фиксированных весах выборки
производная одной только формулы $u-\log u-1$ по логиту первого токена равна
0.1; производная самого KL равна примерно 0.097312. Вторая учитывает также
изменение вероятностей, с которыми взяты токены. Это различие между
производной ожидания и ожиданием частной производной, а не численная ошибка.

<details id="grpo-code-kl">
<summary>Код: Градиент KL при фиксированной выборке</summary>

```python
import math
import torch

kl_logit = torch.tensor(math.log(0.6 / 0.4), dtype=torch.float64, requires_grad=True)
kl_policy = torch.stack((kl_logit.sigmoid(), 1 - kl_logit.sigmoid()))
kl_reference = torch.tensor([0.5, 0.5], dtype=torch.float64)
kl_ratio = kl_reference / kl_policy
kl_estimate = kl_ratio - kl_ratio.log() - 1
exact_kl = (kl_policy * (kl_policy / kl_reference).log()).sum()
sampled_kl = (kl_policy.detach() * kl_estimate).sum()
exact_kl_gradient, = torch.autograd.grad(exact_kl, kl_logit, retain_graph=True)
sampled_kl_gradient, = torch.autograd.grad(sampled_kl, kl_logit)
print(f"KL: {exact_kl.item():.6f}; estimator: {sampled_kl.item():.6f}")
print(f"gradients: {exact_kl_gradient.item():.6f}, {sampled_kl_gradient.item():.6f}")
```

</details>

<a id="grpo-policy-versions"></a>

На одном и том же токене вычисляют до трёх вероятностей:

| Стратегия | Роль при шаге обучения |
|---|---|
| $\pi_{old}$ | Породила ответ. Её вероятность стоит в знаменателе $\rho$. |
| $\pi_\theta$ | Обучаемая модель. Её вероятность стоит в числителе $\rho$ и в знаменателе $u$. |
| $\pi_{ref}$ | Задаёт опорную вероятность в числителе $u$, если включён штраф по KL. |

Вероятность $\pi_{old}$ задаёт масштаб ограничения для конкретной
группы генераций. Штраф KL измеряет отклонение от другой модели,
$\pi_{ref}$. Опору можно держать замороженной дольше одного сбора
ответов: в R1-Zero её заменяли каждые 400 шагов оптимизатора.

<a id="grpo-implementation"></a>

<span id="минимальная-реализация-математики"></span>

## Расчёт преимущества и маска ответа

<details id="grpo-code-loss">
<summary>Код: Функции преимущества и потерь</summary>

```python
import torch

@torch.no_grad()
def group_advantages(rewards, eps=1e-4, scale=True):
    rewards = torch.as_tensor(rewards)
    if rewards.is_complex():
        raise ValueError("rewards must be real-valued")
    if rewards.dtype not in (torch.float32, torch.float64):
        rewards = rewards.float()
    if rewards.ndim not in (1, 2) or rewards.shape[-1] < 2 or rewards.numel() == 0:
        raise ValueError("rewards must have shape [G] or [B, G], with G >= 2")
    if not torch.isfinite(rewards).all() or not 0 < eps < float("inf"):
        raise ValueError("finite rewards and a positive finite eps are required")
    centered = rewards - rewards.mean(dim=-1, keepdim=True)
    if not scale:
        return centered
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    return centered / (std + eps)

def clipped_token_loss(new_lp, old_lp, advantages, mask, clip_eps=0.2):
    # Входы: [B, T], [B, T], [B], [B, T]. Маска отмечает только токены ответа.
    if new_lp.ndim != 2 or old_lp.shape != new_lp.shape or mask.shape != new_lp.shape:
        raise ValueError("new_lp, old_lp and mask must have the same [B, T] shape")
    if new_lp.dtype not in (torch.float32, torch.float64):
        raise ValueError("use float32 or float64 log probabilities")
    if mask.dtype != torch.bool or mask.device != new_lp.device:
        raise ValueError("mask must be boolean and on the same device as new_lp")
    lengths = mask.sum(-1)
    if new_lp.shape[0] == 0 or (lengths == 0).any() or not 0 < clip_eps < 1:
        raise ValueError("nonempty responses and 0 < clip_eps < 1 are required")
    advantages = torch.as_tensor(advantages, device=new_lp.device)
    if old_lp.is_complex() or advantages.is_complex():
        raise ValueError("log probabilities and advantages must be real-valued")
    old_lp = old_lp.detach().to(new_lp)
    advantages = advantages.to(new_lp).detach()
    if advantages.shape != (new_lp.shape[0],):
        raise ValueError("advantages must have shape [B]")
    if not (torch.isfinite(new_lp[mask]).all()
            and torch.isfinite(old_lp[mask]).all()
            and torch.isfinite(advantages).all()):
        raise ValueError("valid-token log probabilities and advantages must be finite")
    # Убираем заполнители до exp: произведение NaN на ноль всё ещё равно NaN.
    log_ratio = new_lp.masked_fill(~mask, 0) - old_lp.masked_fill(~mask, 0)
    ratio = log_ratio.exp()
    if not torch.isfinite(ratio).all():
        raise ValueError("probability ratio overflow: check the policy update")
    a = advantages[:, None]
    surrogate = torch.minimum(
        ratio * a,
        ratio.clamp(1 - clip_eps, 1 + clip_eps) * a,
    )
    per_sequence = surrogate.masked_fill(~mask, 0).sum(-1) / lengths
    return -per_sequence.mean()
```

</details>

Здесь `B` — число **ответов**, а группы уже преобразованы в отдельные
преимущества. Для наград формы `[число запросов, G]` перед вызовом второй
функции нужен `advantages.reshape(-1)` с тем же порядком ответов. Маска
включает токены ответа, в том числе сгенерированный EOS, но исключает запрос
и заполнители. Логарифмы вероятностей должны относиться к одним и тем же
выбранным токенам после сдвига предсказаний на одну позицию.

`old_lp`, награды и преимущества здесь — фиксированные данные. Градиент
проходит только через новые логарифмы вероятностей. Код реализует исходное
усреднение по ответам без KL; он не является полным тренером. Обработка
обрезанных ответов, штраф, синхронизация весов с генератором и накопление
градиента остаются отдельными частями системы.

В задании 5 курса CS336 формула тоже делит сумму квадратов на $G$,
но для реализации указан стандартный вызов `torch.std` с поправкой
Бесселя ($G-1$). Здесь `unbiased=False` сохраняет деление на $G$ из
ручного расчёта. При сопоставлении выводов кода нужно проверить,
какой делитель использован в каждом случае.

Экономия GRPO заключается в отсутствии отдельной модели ценности, её
оптимизатора и вычисления GAE. Расходы на генерацию не исчезают: для каждого
запроса нужны $G$ ответов, их оценки и логарифмы вероятностей. Если ответы
длинные, эта часть может стоить дороже сэкономленного прохода модели ценности.

В первой группе ниже — награды за уравнение, во второй одинаковые
награды дают нулевые преимущества. Затем проверим ограничение на двух
двухтокеновых ответах с преимуществами $+1$ и $-1$: у первого
токена каждого ответа производная уже нулевая, у второго — ещё нет.

<details id="grpo-code-sign">
<summary>Код: Проверка ограничения для обоих знаков</summary>

```python
group_rewards = torch.tensor([[1.1, 0., 1.1, .1], [1., 1., 1., 1.]], dtype=torch.float64)
group_a = group_advantages(group_rewards)
assert torch.equal(group_a[1], torch.zeros(4, dtype=torch.float64))
old_token_lp = torch.full((2, 2), -2., dtype=torch.float64)
new_token_lp = (old_token_lp + torch.tensor([[1.35, .7], [.7, 1.35]], dtype=torch.float64).log()).requires_grad_()
token_mask = torch.ones((2, 2), dtype=torch.bool)
clip_example_loss = clipped_token_loss(new_token_lp, old_token_lp, [1., -1.], token_mask)
clip_example_loss.backward()
print([round(v, 6) for v in group_a[0].tolist()])
print(f"clipped loss: {clip_example_loss.item():.6f}")
print(new_token_lp.grad.tolist())
```

</details>

<a id="grpo-process-rewards"></a>

<span id="когда-награда-дана-за-отдельные-шаги"></span>

### Награда за шаги решения

В [DeepSeekMath, §4.1.3](https://arxiv.org/html/2402.03300v3#S4.SS1.SSS3)
разобран и другой вариант GRPO. Модель награды оценивает завершение каждого
шага решения. Оценки всех шагов из группы ответов нормируют совместно,
а преимущество токена получают суммированием нормированных оценок шагов,
которые заканчиваются не раньше этого токена. По мере продвижения по ответу
уже пройденные шаги выходят из этой суммы.

Пусть два ответа содержат по два шага с оценками $(1,0)$ и $(1,-1)$.
Общее среднее четырёх оценок равно 0.25, стандартное отклонение — около 0.829156.
После нормировки получаются $(0.904534,-0.301511)$ и
$(0.904534,-1.507557)$. Токены первого шага первого ответа получают сумму
0.603023, второго шага — только -0.301511. Во втором ответе соответствующие
величины равны -0.603023 и -1.507557. Награды здесь условные, а не результаты
запуска обученного оценщика.

<details id="grpo-code-process">
<summary>Код: Сумма наград по шагам</summary>

```python
step_rewards = torch.tensor([[1., 0.], [1., -1.]], dtype=torch.float64)
normalized_steps = group_advantages(step_rewards.flatten(), eps=1e-8).reshape(2, 2)
step_advantages = normalized_steps.flip(-1).cumsum(-1).flip(-1)
# Для примера каждый шаг занимает два токена; оценка приходит на его конце.
process_token_advantages = step_advantages.repeat_interleave(2, dim=-1)
print(normalized_steps.tolist())
print(process_token_advantages.tolist())
```

</details>

Функция `clipped_token_loss` выше принимает одно преимущество на ответ и
реализует только вариант с итоговой наградой. Для процессного варианта
понадобится матрица преимуществ по токенам. Если включён PRM, оценка шага остаётся выводом обученной модели, как в
[[00 Учебник/12 Post-training и Alignment/03 Reward modeling|разборе моделей награды]].
В итеративном варианте DeepSeekMath (Algorithm 1, §4.1.4) дополнительно
обновляют саму модель награды и включают в её данные 10% прошлых
примеров. Проверяющая программа из главы о RLVR, напротив, не меняла свои
правила по мере обучения стратегии.

<span id="почему-нормировка-по-стандартному-отклонению-спорна"></span>

## Нормировка наград по группе

<a id="grpo-normalizations"></a>
<!-- source_unit_id: lecture-16-grpo-bias-failures -->
<!-- source_unit_id: assignment-05-task-compute-group-normalized-rewards-grpo -->
<!-- source_unit_id: assignment-05-task-aggregate-loss-across-microbatch-sequence -->

Деление на стандартное отклонение ставит награды разных запросов
на сопоставимую шкалу. Если награды почти совпадают, то маленькая
разница между ними получает большой множитель независимо от того,
возникла ли она из-за качества решения или из-за шума оценщика.
В [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer) можно
отключить это деление или использовать общий масштаб по пакету. Центрирование
и выбор масштаба при этом остаются разными операциями.

Например, $r=(1,1,1,0)$ и $r=(0.51,0.50,0.50,0.50)$ после собственной
нормировки внутри группы дают преимущества сопоставимого масштаба, хотя во
втором случае абсолютная разница оценок ничтожна. В первой группе преимущества
равны примерно $(0.577,0.577,0.577,-1.732)$, во второй —
$(1.732,-0.577,-0.577,-0.577)$, если опустить малое $\varepsilon_{norm}$.
Нормировка не умеет различать существенную разницу качества и шум оценщика.

Для бинарной награды при вероятности успеха $p$ стандартное отклонение равно
$\sqrt{p(1-p)}$. В приближении большой группы преимущество успешного ответа
равно $\sqrt{(1-p)/p}$, а неуспешного — $-\sqrt{p/(1-p)}$. При $p=0.01$
редкий успех имеет вес около $9.95$, но он редко попадает в выборку; группа
из одних неудач по-прежнему даёт ноль. Большой вес наблюдаемого редкого успеха
нельзя путать с гарантированно большим ожидаемым прогрессом на трудной задаче.

<a id="grpo-length-normalization"></a>

## Нормировка по длине

Если сначала усреднить потери по токенам каждого ответа, короткая и длинная
последовательности получат одинаковый вес. Если сложить потери всех токенов и
разделить на их общее число, длинные ответы получат больший вес. В общем случае
это разные взвешенные целевые функции, а не две оценки одной величины.
Например, для ответов длиной 2 и 20 одинаковая потеря 1 на каждом токене даёт
итог 1 в обоих случаях, но веса ответов различны: $1/2,1/2$ против
$2/22,20/22$. Если потери первого и второго ответов станут 1 и 2, среднее по
ответам равно $1.5$, а по токенам — $(2+40)/22\approx1.909$.
Эти веса особенно важны для неудачных ответов: деление на длину ослабляет
отрицательный сигнал для каждого токена длинного ошибочного решения.

При накоплении градиента знаменатель должен соответствовать полному пакету.
Нельзя усреднить два микропакета разного размера поровну, если требовалось
среднее по всем токенам. На тех же 2 и 20 токенах получается следующее:

<details id="grpo-code-aggregation">
<summary>Код: Общий знаменатель при накоплении</summary>

```python
per_token_losses = torch.cat((torch.ones(2), torch.full((20,), 2.))).double().requires_grad_()
sequence_mean = (per_token_losses[:2].mean() + per_token_losses[2:].mean()) / 2
token_mean = per_token_losses.sum() / 22
constant_mean = per_token_losses.sum() / (2 * 20)
microbatch_loss = per_token_losses[:2].sum() / 22 + per_token_losses[2:].sum() / 22
full_gradient, = torch.autograd.grad(token_mean, per_token_losses, retain_graph=True)
micro_gradient, = torch.autograd.grad(microbatch_loss, per_token_losses, retain_graph=True)
wrong_gradient, = torch.autograd.grad(sequence_mean, per_token_losses)
torch.testing.assert_close(full_gradient, micro_gradient)
print(f"sequence={sequence_mean.item():.6f}, token={token_mean.item():.6f}, constant={constant_mean.item():.6f}")
print(f"token weights: {full_gradient[0].item():.6f}, {full_gradient[2].item():.6f}")
print(f"equal microbatch weights: {wrong_gradient[0].item():.6f}, {wrong_gradient[2].item():.6f}")
```

</details>

Средние равны 1.5, 1.909091 и 1.05. Последнее использует условный предел
20 токенов для каждого из двух ответов. При среднем по токенам каждый имеет
вес $1/22$; при равном усреднении микропакетов первые два имеют вес $1/4$,
остальные — $1/40$. Поэтому разбиение само меняет обновление. В примере
разделены только суммы; дополнительное автоматическое деление фреймворка на
число шагов накопления тоже нужно учитывать, чтобы не применить его дважды.
Эта проверка соответствует вопросам о накоплении в CS336 Assignment 5, §4.2.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/grpo-review-2026-09/length-difficulty-bias.png|Dr. GRPO: token weights under length and difficulty normalization]]

*Два запроса, по четыре ответа на каждый. Квадраты обозначают токены,
направление стрелки — знак обновления, её длина — вес после деления на длину
ответа. Размер синего круга показывает дополнительный множитель от разброса
наград. Zichen Liu et al.,
[Understanding R1-Zero-Like Training, Figure 5, с. 7](https://arxiv.org/pdf/2503.20783v1#page=7),
CC BY 4.0; исходный рисунок без перерисовки.*

<a id="drgrpo-rft-maxrl"></a>
<!-- source_unit_id: assignment-05-deliverable-think-about-length-normalization-019 -->
<!-- source_unit_id: assignment-05-deliverable-think-about-rft-022 -->
<!-- source_unit_id: assignment-05-deliverable-derive-difficulty-reweightings-023 -->
<!-- source_unit_id: assignment-05-deliverable-derive-difficulty-reweightings-024 -->
<!-- source_unit_id: assignment-05-deliverable-derive-difficulty-reweightings-025 -->
<!-- source_unit_id: assignment-05-deliverable-think-about-advantage-normalization-026 -->
<!-- source_unit_id: assignment-05-task-think-about-length-normalization -->
<!-- source_unit_id: assignment-05-task-compute-group-normalized-rewards-drgrpo -->
<!-- source_unit_id: assignment-05-task-aggregate-loss-across-microbatch-constant -->
<!-- source_unit_id: assignment-05-task-think-about-rft -->
<!-- source_unit_id: assignment-05-task-derive-difficulty-reweightings -->
<!-- source_unit_id: assignment-05-task-think-about-advantage-normalization -->
<!-- source_unit_id: assignment-05-task-compute-group-normalized-rewards-maxrl -->

<span id="grpo-dr-grpo-rft-и-maxrl-четыре-разных-взвешивания-данных"></span>

## Веса ответов в GRPO, Dr. GRPO, RFT и MaxRL

Пусть пакет содержит $B$ запросов, для каждого сгенерировано $G$ ответов,
а $L_{ij}$ — число токенов ответа. Награда $r_{ij}$ равна нулю или единице.
Среднее и стандартное отклонение по запросу $i$:

$$
\begin{aligned}
\mu_i&=\frac1G\sum_{j=1}^{G}r_{ij},\\
\sigma_i&=\sqrt{\frac1G\sum_j(r_{ij}-\mu_i)^2}.
\end{aligned}
$$

Чтобы отделить вес ответа от его градиента, введём $S_{ij}$ — сумму
градиентов логарифмов вероятностей его токенов. Здесь
$s_{ijt}=(x_i,y_{ij,<t})$ — запрос с уже написанной частью ответа:

$$
S_{ij}=\sum_{t=1}^{L_{ij}}
\nabla_\theta\log\pi_\theta(y_{ijt}\mid s_{ijt}).
$$

Сравним веса при одном и том же наборе ответов. В начале обновления новая
и старая стратегии совпадают, поэтому ограничение не активно. Если временно
убрать штраф по KL, градиент исходного GRPO имеет вид

$$
\hat g_{GRPO}=\frac1{BG}\sum_{i,j}
\frac{r_{ij}-\mu_i}{(\sigma_i+\epsilon)L_{ij}}S_{ij}.
$$

Два делителя действуют на разных уровнях. $\sigma_i$ задаёт масштаб
для всей группы; $L_{ij}$ перераспределяет вес конкретного ответа
между его токенами. При равных преимуществах токен из ответа длиной 20
весит в десять раз меньше токена из ответа длиной 2.

<a id="grpo-baseline-bias"></a>

В среднее группы входит награда того самого ответа, который мы сравниваем
со средним. Для фиксированного запроса можно вычислить эффект этого
включения, пока мы не делим веса на длину и стандартное отклонение:

$$
\begin{aligned}
\hat g&=\frac1G\sum_j(r_j-\bar r)\nabla_\theta\log\pi_\theta(y_j\mid x),\\
\mathbb E[\hat g]&=\frac{G-1}{G}\nabla_\theta\mathbb E[r].
\end{aligned}
$$

Здесь ответы независимы и одинаково распределены, награда внешняя, а
$\nabla\log\pi(y_j\mid x)$ включает сумму по всем токенам **без** деления
на длину. Вклад собственного $r_j/G$ убирает $1/G$ ожидаемого градиента;
остальные награды независимы от градиента логарифма вероятности данного ответа
и дают ноль в ожидании.
Базовая оценка по остальным ответам (*leave-one-out*) устраняет именно этот
эффект: $b_{-j}=\sum_{k\ne j}r_k/(G-1)$ и
$r_j-b_{-j}=G(r_j-\bar r)/(G-1)$. Деление на зависящее от ответов стандартное
отклонение, случайную длину, а также ограничение PPO или перевзвешивание
старых генераций в это доказательство не входят:
для полной GRPO-оценки выше одного множителя $(G-1)/G$ недостаточно.

На двух независимых действиях это можно проверить полным перебором.
Пусть действие 1 приносит награду 1 и выбирается с вероятностью $p=0.2$.
Производная логарифма вероятности действия по логиту равна $a-p$.
Всего возможны четыре группы; их вероятности известны точно:

<details id="grpo-code-baseline">
<summary>Код: Градиент с двумя базовыми уровнями</summary>

```python
from itertools import product

binary_p = 0.2
baseline_expectations = {"reinforce": 0., "group_mean": 0., "leave_one_out": 0.}
for actions in product((0., 1.), repeat=2):
    chance = math.prod(binary_p if a else 1-binary_p for a in actions)
    reward_mean = sum(actions) / 2
    score = [a-binary_p for a in actions]
    baseline_expectations["reinforce"] += chance * sum(a*s for a, s in zip(actions, score)) / 2
    baseline_expectations["group_mean"] += chance * sum((a-reward_mean)*s for a, s in zip(actions, score)) / 2
    baseline_expectations["leave_one_out"] += chance * sum((actions[j]-actions[1-j])*score[j] for j in range(2)) / 2
print({name: round(value, 6) for name, value in baseline_expectations.items()})
```

</details>

Получаются 0.16, 0.08 и 0.16. Среднее собственной группы уменьшило ожидаемый
градиент вдвое, а базовый уровень по другому ответу восстановил 0.16.
Здесь один токен на ответ, нет нормировки по длине, стандартного отклонения
или ограничения; переносить эти три числа на полную функцию потерь нельзя.

<a id="grpo-dr-grpo"></a>

### Dr. GRPO

Dr. GRPO не делит преимущество на стандартное отклонение наград и заменяет
нормировку каждого ответа по его длине одним постоянным знаменателем:

$$
\begin{aligned}
\hat g_{Dr}&=\frac1Z\sum_{i,j}(r_{ij}-\mu_i)S_{ij},\\
Z&=BGL_{max}.
\end{aligned}
$$

Именно $Z=BGL_{max}$ использует Assignment 5 ($L_{max}=512$ в полном
референсном запуске). Это не оценка фактического числа токенов пакета, а
фиксированный масштаб, благодаря которому длина сгенерированных ответов не
меняет знаменатель от шага к шагу.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/grpo-review-2026-09/length-and-accuracy-ablation.png|Dr. GRPO: response length and accuracy in the normalization ablation]]

*В этом эксперименте на Qwen2.5-1.5B награда и среднее качество близки у двух
методов, но у GRPO растёт длина прежде всего ошибочных ответов. Это пример
того, почему одного графика награды недостаточно. Zichen Liu et al.,
[Figure 6 и условия эксперимента, с. 8](https://arxiv.org/pdf/2503.20783v1#page=8),
CC BY 4.0. Результат относится к описанным модели, шаблону и задачам MATH;
он не устанавливает универсального превосходства одной нормировки.*

<a id="grpo-rft"></a>

### Rejection fine-tuning, или обучение на отобранных решениях

RFT сохраняет только успешные сгенерированные решения и делает на них обычный
шаг SFT:

$$
\hat g_{RFT}=\frac1Z\sum_{i,j}\mathbf1[r_{ij}=1]S_{ij}.
$$

В коде это соответствует `baseline="none"`,
`advantage_normalizer="none"`, `loss_normalization="constant"`. Неверные
ответы имеют нулевой вес и могут быть исключены ещё до прямого прохода. RFT
проще и часто дешевле, но после отбора сводится к обучению по сохранённым
траекториям: метод не понижает вероятность конкретных неверных ответов явным
отрицательным членом и наследует ошибки фильтра.

<a id="grpo-maxrl"></a>

### MaxRL

В учебном варианте MaxRL из CS336 центрированная награда делится на среднюю
успешность группы:

$$
\hat g_{MaxRL}=\frac1Z\sum_{i,j}
\frac{r_{ij}-\mu_i}{\mu_i+\epsilon}S_{ij}.
$$

Приближённо это повышает вес запросов, которые текущая модель решает редко. При
малой, но ненулевой $\mu_i$ множитель становится большим, поэтому в отчёте
нужны квантили весов и нормы градиента, а $\epsilon$ является частью
спецификации. Если вся группа получила ноль, числитель также равен нулю и
обучающего сигнала нет: $\epsilon$ предотвращает деление на ноль, но не создаёт
информацию. В статье о MaxRL функция потерь нормируется фактическим числом токенов пакета.
В задании 5 намеренно оставлен постоянный $Z$, чтобы в абляции менялся только
способ нормировки преимущества;
результат такого варианта нельзя подписывать просто «MaxRL» без оговорки.

Мотивация такого веса видна из $\nabla\log p=\nabla p/p$: одинаковое
абсолютное улучшение вероятности успеха сильнее меняет её логарифм, когда
исходная вероятность мала. При $p=0.1$ и $p=0.9$ множители $1/p$ равны
10 и примерно 1.11. Однако подстановка эмпирической доли успехов вместо
неизвестного $p$ добавляет шум; формула для бесконечной выборки не является
доказательством несмещённости оценки по маленькой группе.

<a id="grpo-maxrl-zero-groups"></a>

У статьи MaxRL есть также различие между теоретической оценкой и практическим
Algorithm 1. При $N$ попытках, $K$ успехах и
$S_j=\nabla\log\pi_\theta(y_j|x)$ теоретическая оценка с контрольной переменной
из §4.2 равна

$$
\widetilde g_N=
\frac{\sum_j r_jS_j}{K}-\frac1N\sum_jS_j.
$$

Когда $K=0$, в теоретической оценке обнуляют только первую дробь.
Вторая сумма может остаться ненулевой. Если усреднить её по всем группам,
включая группы без успехов, математическое ожидание равно нулю.
В реализации §4.3 при $K=0$ обнуляют обе части. Так же поступает
учебный вариант выше, хотя делители для потерь по токенам различаются.

Для бинарной задачи с $p=0.2,N=2$ теоретическая оценка имеет ожидание 0.288,
а вариант с пропуском полностью неуспешной группы — 0.16. У первой остаётся
вклад 0.128 от группы двух неудач: её вероятность 0.64, а контрольный член
равен 0.2. Отбрасывание этого вклада — практическое изменение оценки,
а не следствие теоремы о несмещённости. См.
[MaxRL, §4.1–4.3 и Appendix F](https://arxiv.org/html/2602.02710v1#S4).

<details id="grpo-code-maxrl">
<summary>Код: Перебор групп для MaxRL</summary>

```python
maxrl_theoretical = 0.
maxrl_practical = 0.
for actions in product((0., 1.), repeat=2):
    chance = math.prod(binary_p if a else 1-binary_p for a in actions)
    successes = sum(actions)
    average_score = sum(a-binary_p for a in actions) / 2
    successful_score = (
        sum(a*(a-binary_p) for a in actions) / successes if successes else 0.
    )
    theoretical_update = successful_score - average_score
    maxrl_theoretical += chance * theoretical_update
    maxrl_practical += chance * theoretical_update if successes else 0.
print(f"MaxRL theoretical={maxrl_theoretical:.6f}, skip-failures={maxrl_practical:.6f}")
```

</details>

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/grpo-2026-10-24/maxrl-weight-functions.svg|MaxRL: task weights as a function of success probability and finite order]]

*Веса задач в зависимости от вероятности успеха. Для конечного
порядка $T$ вес MaxRL равен $[1-(1-p)^T]/p$, а $1/p$ получается только в
пределе. Это популяционные величины, а не веса одного шумного пакета.
Fahim Tajwar et al., [MaxRL, Figure 2](https://arxiv.org/html/2602.02710v1#S5.F2),
CC BY 4.0. Полный исходный SVG без изменений.*

В пределе большой группы получаются следующие множители
при центрированной награде. Длину и ограничение пока не учитываем.

| $p$ | Dr. GRPO | $1/\sqrt{p(1-p)}$ | $1/p$ |
|---:|---:|---:|---:|
| 0.01 | 1 | 10.05 | 100 |
| 0.50 | 1 | 2 | 2 |
| 0.99 | 1 | 10.05 | 1.01 |

Здесь $p$ — истинная вероятность успеха, а не доля успехов в конкретном пакете.
У группы размера $G$ с $k$ успехами стандартная нормировка даёт успешному
ответу $\sqrt{(G-k)/k}$ при $0<k<G$. Поэтому при фиксированном $G$
его максимальный вес без малого слагаемого равен $\sqrt{G-1}$, а не бесконечности.

<a id="grpo-controlled-ablation"></a>

<a id="что-сравнивает-честная-абляция"></a>

### Контролируемое сравнение методов

Stanford фиксирует запросы, бюджет генерации, проверяющую программу,
инициализацию, число обновлений и процедуру оценивания. Во всех четырёх
вариантах ниже потери делят на постоянный $Z=BGL_{max}$;
меняются базовый уровень и делитель преимущества:

| вариант | база | делитель |
|---|---|---|
| `GRPO_constant` | mean | std |
| `Dr_GRPO` | mean | none |
| `RFT` | none | none |
| `MaxRL_course` | mean | mean |

Темп обучения предварительно настраивается для базового варианта. Преимущество
нового метода при этих настройках показывает пользу изменения в данных условиях.
Но более низкий результат ещё не доказывает недостаток самого алгоритма:
выбранный темп обучения мог оказаться для него неподходящим. Полный опыт курса требует четыре запуска с
разными начальными значениями генератора случайных чисел;
сокращённый опыт обязан показывать каждый запуск и разброс, а не одну лучшую
кривую.

<span id="проверка-расчёта"></span>

### Веса в группе с одним успехом

В группе из четырёх ответов с наградами $(1,0,0,0)$ получаем
$\bar r=0.25$ и $s=\sqrt{3}/4$. Успешный ответ имеет преимущество
$\sqrt3\approx1.732$, каждый неуспешный — $-1/\sqrt3\approx-0.577$.
Сумма равна нулю, но это не означает нулевого градиента: преимущества
умножаются на градиенты **разных** ответов. Обнуление всего обновления
произошло бы лишь при специальных совпадениях этих градиентов.

Без деления на $s$ веса равны $(0.75,-0.25,-0.25,-0.25)$, как в Dr. GRPO.
Если вместо $s$ делить на $\bar r=0.25$, получим $(3,-1,-1,-1)$, как
в учебном MaxRL при пренебрежимо малом $\epsilon$. RFT использует
$(1,0,0,0)$: из четырёх ответов обновление строится только по успешному.

<a id="dapo-dynamic-sampling"></a>

<span id="dapo-какие-группы-попадают-в-обновление"></span>

## DAPO: отбор групп и функция потерь

Пусть для уравнения $3x+6=18$ модель сгенерировала четыре ответа.
Если проверка только конечного числа вернула $(1,1,1,1)$, после
вычитания среднего все преимущества равны нулю. Для $(0,0,0,0)$
получится то же самое. При $(1,0,1,0)$ сравнение даёт сигнал:
два ответа выше среднего, два ниже. В [DAPO, §3.2](https://arxiv.org/html/2503.14476v2#S3.SS2)
обе однородные группы отбрасывают, а смешанную оставляют целиком,
вместе с неверными ответами. Берут новые запросы и продолжают
генерацию, пока не заполнят пакет группами с обоими исходами.
В примере награды записаны как 0 и 1; в статье исходные оценки
правильности равны −1 и 1.

Дополнительная генерация меняет и состав пакета. Пусть запросы A и B
встречаются одинаково часто, а модель решает их за одну попытку
с вероятностями 0,99 и 0,5 соответственно. При четырёх независимых
попытках вероятность смешанной группы равна $1-p^4-(1-p)^4$.
Для A это 0,0394, для B — 0,875. Среди сохранённых групп доля B
будет около $0.875/(0.0394+0.875)=0.957$, хотя до отбора она равнялась
половине. Столь же редко пройдёт отбор задача с $p=0.01$. Если
записывать только принятые группы, по журналу уже не видно, сколько
задач отсеялось как слишком лёгкие и сколько как слишком трудные.
Для сравнения запусков нужны число сгенерированных токенов и время,
включая отброшенные группы, а не только число шагов оптимизатора.

В том же обновлении DAPO меняет ещё три вещи
([Yu et al., §3.1–3.4](https://arxiv.org/html/2503.14476v2#S3)):

- **Clip-Higher.** Нижнюю границу отношения вероятностей оставили 0,8,
  верхнюю подняли с 1,2 до 1,28. Для токена с положительным преимуществом
  и старой вероятностью 0,01 плато целевой функции начинается при
  новой вероятности 0,0128 вместо 0,012. При отношении 1,25
  исходный GRPO уже не поощряет рост этого токена, а DAPO ещё поощряет.
  Это граница слагаемого потерь, а не предел самой вероятности.
- **Среднее по токенам.** Вместо двух средних, сначала внутри ответа,
  затем по ответам, суммируют слагаемые и делят на фактическое число
  участвующих токенов. Из двух ответов длиной 2 и 20 второй даёт 20
  слагаемых из 22, а не половину суммы. Это тот же расчёт, что в
  [[#grpo-length-normalization|разделе о длине ответа]].
- **Штраф за длину.** В опыте авторов до 16 384 токенов добавка к награде
  равна нулю, между 16 384 и 20 480 она линейно падает до −1.
  У правильного ответа на 18 432 токена добавка −0,5,
  итоговая награда $1-0.5=0.5$. Это изменение награды; исключение
  обрезанного ответа из потерь — отдельная операция.

<span id="когда-все-ответы-верны-а-решения-ещё-неточны"></span>

### Правильность ответа и ход решения

Пусть все четыре ответа заканчиваются числом 4,
но только два содержат верный ход решения. По итоговому числу доля успеха
равна $4/4$, а среди засчитанных ответов доля верных рассуждений — $2/4$.
Отбор по уравнению 11 DAPO исключит эту группу: доля правильных ответов
равна единице. Даже если штраф за длину различает эти четыре ответа,
он не проверяет шаги решения.

В [репликации Wen et al., §5](https://arxiv.org/html/2506.14245v2#S5)
авторы проверяли эти показатели раздельно. Обозначим через $C$ число
правильных конечных ответов, а через $D$ — сколько из них сопровождаются
рассуждением, которое принял оценщик. Тогда $P(CA)=C/G$,
а $P(CC\mid CA)=D/C$ при $C>0$. Во втором отношении в знаменатель не входят
ответы с неверным результатом.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/grpo-dapo-2026-11-14/wen-figure4.svg|В репликации DAPO показаны два распределения по обучающим задачам: доля верных ответов и доля верных рассуждений среди них. К 380–400 шагам первая близка к единице, у второй медиана около 0,7.]]

*Xumeng Wen et al., [Reinforcement Learning with Verifiable Rewards
Implicitly Incentivizes Correct Reasoning in Base LLMs, рис. 4](https://arxiv.org/html/2506.14245v2#S5.F4).
[Оригинальный SVG](https://arxiv.org/html/2506.14245v2/rollout_verify_easy.svg),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), без изменений.*

На графике сравниваются распределения двух долей по обучающим задачам,
на которых модель научилась почти всегда выдавать верное число. На
правом участке первая доля близка к единице, а медиана второй около 0,7.
Ход решения проверяла другая языковая модель, а не формальный доказатель
([приложение A.3](https://arxiv.org/html/2506.14245v2#A1.SS3)).
Это не оценка всех задач и не доказательство, что оставшиеся рассуждения
неверны. Эксперимент показывает, что рост награды за число не заменяет
отдельную проверку рассуждения.

В [рисунке 2 DAPO](https://arxiv.org/html/2503.14476v2#S2.F2)
авторы показывают, как после изменения верхней границы clipping
меняются энтропия распределения по токенам и точность. По одной
энтропии нельзя определить, нашла ли модель больше верных решений.
В этой же работе сообщается рост с 30 до 50 на AIME 2024 при
последовательном добавлении изменений к исходному варианту обучения
Qwen2.5-32B. В [таблице 1](https://arxiv.org/html/2503.14476v2#S4.T1)
это средняя точность по 32 повторениям оценки (avg@32), а не вероятность
найти хотя бы один верный ответ из 32. Последняя строка относится к
комбинации всех изменений: эксперимент не измерял их независимый вклад
при другом порядке.

<a id="grpo-kl-settings"></a>

<span id="штраф-по-kl-не-определяется-одним-названием-grpo"></span>

## Настройки потерь в TRL 0.24.0

DeepSeekMath включает штраф относительно опорной модели. В проверенной
[реализации TRL](https://github.com/huggingface/trl/blob/ccdaa0065cee4174d2b4eb60f1856c51e51232ed/trl/trainer/grpo_config.py)
по умолчанию стоят `beta=0.0` и `loss_type="dapo"`. Следовательно, вызов
класса `GRPOTrainer` без явных настроек не воспроизводит ни исходную формулу
DeepSeekMath, ни обучение R1. В
[TRL 0.24.0](https://huggingface.co/docs/trl/v0.24.0/grpo_trainer#loss-types)
`loss_type="dapo"` задаёт нормировку по активным токенам, но сам по себе
не включает ни динамический отбор групп, ни штраф за длину.
Поэтому журнал запуска должен содержать хотя бы следующие настройки:

```yaml
algorithm: grpo
group_size: 8
scale_rewards: false
beta: 0.0
loss_aggregation: token_mean
```

<a id="grpo-trl-config"></a>

<a id="минимальный-пример-запуска-в-trl"></a>

<span id="как-задать-вариант-алгоритма-в-trl"></span>

### Пример GRPOConfig

Следующая конфигурация выбирает усреднение по последовательностям, групповую
нормировку наград и ненулевой штраф. Параметры подобраны для разбора формулы, а не взяты из запуска DeepSeek-R1:

<details id="grpo-code-trl">
<summary>Код: Конфигурация TRL 0.24.0</summary>

```python
from trl import GRPOConfig

args = GRPOConfig(
    output_dir="qwen-grpo-demo",
    num_generations=8,
    max_completion_length=512,
    temperature=0.8,
    learning_rate=1e-6,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    beta=0.001,
    scale_rewards="group",
    loss_type="grpo",
    epsilon=0.2,
    bf16=False,
    fp16=False,
    use_cpu=True,             # создаём и проверяем конфигурацию, не запускаем обучение
    report_to="none",
)
```

</details>

Для запуска нужны ещё модель, токенизатор, набор запросов с эталонами и
проверяющая функция, контракт которой совпадает с форматом ответа. Например,
проверка `FINAL: число` из предыдущей главы не подходит без изменения к
датасету, где ответ оформлен как `\boxed{...}`. До обучения полезно
сгенерировать один пакет и вручную сверить каждый вердикт с текстом ответа.

На одном процессе произведение размера микропакета и числа шагов накопления
здесь равно восьми, что согласуется с `num_generations=8`. При распределённом
запуске нужно учитывать число процессов. Ссылка выше фиксирует проверенную
реализацию параметров; полный GPU-запуск этим фрагментом не проверяется.
Этот блок проверяет создание `GRPOConfig` на CPU; веса, данные
и сам `GRPOTrainer` он не загружает. Названия полей можно сверить с
[исходником v0.24.0](https://github.com/huggingface/trl/blob/v0.24.0/trl/trainer/grpo_config.py).

<a id="grpo-sampling-mismatch"></a>

<span id="несовпадение-моделей-генерации-и-обучения"></span>

## Распределения генерации и обучения

Если ответы генерирует vLLM, а вероятности для градиента пересчитывает
Transformers, стоит сравнить два результата на одних и тех же префиксах.
Разные ядра и точность могут дать $\pi_{inference}\ne\pi_{train}$
даже при одинаковых весах. Тогда градиент считают для одной стратегии,
а ответы берут из другой:

$$y\sim\pi_{inference},\qquad \nabla\log\pi_{train}(y)R(y).$$

Это различие может появиться даже при одинаковых ядрах: температура,
top-p и top-k меняют распределение выборки относительно исходного softmax.
Сохранённые вероятности должны соответствовать явно выбранному соглашению
о распределении генерации и обучаемой стратегии. Если усечение запретило
некоторые токены, простое перевзвешивание не восстановит отсутствующие
примеры. Ошибку численной реализации и намеренное изменение способа
генерации следует измерять раздельно.

[TRL](https://huggingface.co/docs/trl/grpo_trainer) предлагает усечённое
или маскированное перевзвешивание вероятностей. При раздельном запуске генератор
и процесс обучения размещают на разных ускорителях; при совместном размещении
память делят параметры модели, кеш ключей и значений и состояние оптимизатора.

<a id="offpolicy-ratios"></a>
<!-- source_unit_id: assignment-05-deliverable-derive-surrogate-objectives-030 -->
<!-- source_unit_id: assignment-05-deliverable-think-about-importance-reweighting-032 -->
<!-- source_unit_id: assignment-05-task-derive-surrogate-objectives -->
<!-- source_unit_id: assignment-05-task-think-about-importance-reweighting -->

<span id="когда-один-пакет-генераций-используют-несколько-раз"></span>

## Обновления по сохранённым ответам

Обучение на данных текущей стратегии (*on-policy*) предполагает, что ответы
порождены той же моделью, для которой оценивается градиент. Если после генерации
разбить 256 ответов на пакеты по восемь и сделать 32 **шага оптимизатора**,
то только первый шаг использует данные текущей стратегии. Для остальных
параметры модели, породившей ответы, $\pi_0$, уже отличаются от обучаемых.
Это не то же самое, что 32 микропакета с накоплением градиента и одним общим
шагом: при накоплении параметры между микропакетами не меняются.

Точное перевзвешивание распределения целых ответов использует отношение

$$
w(y)=\frac{\pi_\theta(y\mid x)}{\pi_0(y\mid x)}
=\prod_{t=1}^{L}\frac{\pi_\theta(y_t\mid x,y_{<t})}
{\pi_0(y_t\mid x,y_{<t})}.
$$

При условии достаточного носителя $\pi_0$ это произведение корректирует
распределение всей последовательности, но может иметь очень большую дисперсию.
GRPO вместо него применяет отношение
$w_t=\pi_\theta(y_t\mid s_t)/\pi_0(y_t\mid s_t)$ и ограничение PPO отдельно
к токенам. Такая замена не корректирует распределение предшествующего текста
и последующего продолжения: они по-прежнему получены от $\pi_0$. Получается
другая, приближённая цель, а не точное перевзвешивание целой траектории.

Эту цель можно записать явно. Пусть длина ответа фиксирована и равна $L$.
Для каждой позиции $t$ определим распределение $\widetilde\pi_t$: один
токен выбирается текущей моделью, остальные — старой. При этом каждая модель
видит уже полученный префикс. Вероятность такой последовательности равна
$\pi_0(y\mid x)w_t$. Поэтому без clipping и базового уровня токеновое
перевзвешивание даёт градиент цели

$$
J_{token}(\theta)=\sum_{t=1}^{L}
\mathbb E_{y\sim\widetilde\pi_t}[R(y)].
$$

Действительно, заменив каждое ожидание на
$\mathbb E_{y\sim\pi_0}[w_tR(y)]$ и продифференцировав только $w_t$,
получим $\mathbb E_{\pi_0}[R(y)\sum_t w_t\nabla\log\pi_\theta(y_t\mid s_t)]$.
Будущие токены здесь по-прежнему выбирает старая модель. Обновление оценивает
изменение одного решения при прежнем способе продолжить ответ, а не изменение
всей последовательности текущей моделью. В этой записи награда фиксирована,
старая модель не дифференцируется, а длина не зависит от выбора токенов.

Рассмотрим два независимых двоичных токена. Награда равна единице только
для ответа `11`. Старая модель выбирает единицу с вероятностью $p_0=0.2$,
текущая — с вероятностью $p=0.6$. Пусть общий обучаемый параметр — логит
$\theta$, так что $\partial p/\partial\theta=p(1-p)$.
Текущее ожидаемое вознаграждение равно $p^2$, а его производная —
$2p^2(1-p)=0.288$. Из старой модели ответ `11` поступает с вероятностью
$0.04$. Полное отношение вероятностей $(p/p_0)^2=9$ восстанавливает эту
производную. Токеновое отношение равно только трём: оно даёт $0.096$,
производную $J_{token}=2p_0p$. Без перевзвешивания получилось бы $0.032$.

<details id="grpo-code-offpolicy">
<summary>Код: Перевзвешивание двух токенов</summary>

```python
offpolicy_p0 = .2
offpolicy_logit = torch.tensor(math.log(.6/.4), dtype=torch.float64, requires_grad=True)
offpolicy_p = offpolicy_logit.sigmoid()
offpolicy_old_success = offpolicy_p0**2
# Только ответ 11 имеет ненулевую награду; его log-prob равен 2*log(p).
offpolicy_score, = torch.autograd.grad(2*offpolicy_p.log(), offpolicy_logit, retain_graph=True)
offpolicy_ratio = offpolicy_p/offpolicy_p0
offpolicy_gradients = {
    "unweighted": offpolicy_old_success*offpolicy_score,
    "token": offpolicy_old_success*2*offpolicy_ratio*(1-offpolicy_p),
    "sequence": offpolicy_old_success*offpolicy_ratio.square()*offpolicy_score,
}
offpolicy_exact, = torch.autograd.grad(offpolicy_p.square(), offpolicy_logit, retain_graph=True)
offpolicy_surrogate, = torch.autograd.grad(2*offpolicy_p0*offpolicy_p, offpolicy_logit)
print({name: round(value.item(), 6) for name, value in offpolicy_gradients.items()})
print(f"true gradient={offpolicy_exact.item():.6f}, token surrogate={offpolicy_surrogate.item():.6f}")
```

</details>

Упражнение CS336 предлагает следующий промежуточный вариант: перевзвешивать
пары соседних токенов произведением их двух отношений. Тогда каждому слагаемому
соответствует распределение, в котором текущая модель выбирает два токена пары,
а остальные выбирает старая. Цель — сумма ожидаемых наград для этих
распределений. Для ответа из двух токенов единственная пара покрывает весь
ответ, и оценка совпадает с полным перевзвешиванием. Для более длинного ответа
вне пары остаются старые токены, поэтому полного исправления распределения
по-прежнему нет. Разбиение на блоки меняет и смещение, и разброс весов.
Вывод и упражнение: [CS336 A5, §6.1–6.2.1, с. 32–34](https://github.com/stanford-cs336/assignment5-alignment/blob/c2734a26308710949fe13226960a1e8cece94b7e/cs336_spring2026_assignment5_alignment.pdf).

Для $A\ge0$ ограничение прекращает усиливать действие после $w_t>1+\epsilon$; для
$A<0$ — прекращает ослаблять его после $w_t<1-\epsilon$. Поэтому логируют не
только среднее отношение, но и долю ограниченных слагаемых отдельно
для двух знаков преимущества, крайние значения отношений и число обновлений
со времени генерации. Для положительных весов также полезен эффективный
размер выборки $(\sum_i w_i)^2/\sum_i w_i^2$: он уменьшается,
если почти весь вес приходится на несколько ответов.

<a id="grpo-async-rollouts"></a>

### Как ответы устаревают в очереди

В синхронном сборе группа ждёт самый длинный ответ. В AReaL генераторы
продолжают работать, пока другой пул ускорителей обновляет модель.
Поэтому пакет может содержать ответы, начатые при разных версиях
параметров. Длинный ответ даже может начинаться на одной версии
и продолжаться на другой: при установке весов генератор сохраняет
уже написанные токены и возобновляет запрос.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/grpo-areal-2026-12-08/areal-async-rl.png|AReaL: генераторы отправляют траектории в буфер, оценщик возвращает награды, обучающие процессы публикуют параметры для новых генераций]]

*Синие стрелки показывают путь траектории от генератора через
контроллер и буфер к обучающим процессам. Награда приходит отдельно
из блока `Reward Service`. Фиолетовые стрелки идут в обратном
направлении: сервис параметров передаёт обновлённые веса генераторам.
Wei Fu et al., [AReaL, рис. 2](https://arxiv.org/html/2505.24298v2#S4.F2).
[Исходный PNG](https://arxiv.org/html/2505.24298v2/overview.png) без изменений,
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).*

Пусть часть ответа сгенерирована версией 12, а к моменту обучения
актуальна уже версия 15. Для перевзвешивания нужен логарифм
вероятности токена при генерации — для первой части при версии 12.
Для clipping в AReaL берут другую точку отсчёта: веса перед текущим
шагом обучения. Вероятности при этих весах пересчитывают для всего
пакета. Если принять версию 12 и за центр ограничения, то давно
записанный ответ будет ограничивать шаг относительно устаревшей модели.
Обе роли описаны в [AReaL, §5.2](https://arxiv.org/html/2505.24298v2#S5.SS2);
это свойство асинхронного варианта PPO, а не часть исходной формулы GRPO.

<a id="gspo"></a>

<span id="gspo-одно-отношение-вероятностей-на-весь-ответ"></span>

## GSPO: отношение вероятностей для ответа

GSPO использует геометрическое среднее отношений вероятностей токенов:

$$
\begin{aligned}
d_t&=\log\pi_\theta(y_t\mid s_t)\\
&\quad-\log\pi_0(y_t\mid s_t),\\
s(y)&=\exp\left[\frac1L\sum_{t=1}^{L}d_t\right].
\end{aligned}
$$

Один $s(y)$ затем входит в ограниченную целевую функцию для всего ответа:

$$
\begin{aligned}
s^c_{ij}&=\operatorname{clip}(s_{ij},1-\epsilon,1+\epsilon),\\
J_{GSPO}&=\frac1{BG}\sum_{i,j}
\min(A_{ij}s_{ij},A_{ij}s^c_{ij}).
\end{aligned}
$$

На практике суммируют разности логарифмов, а не перемножают вероятности.
`response_mask` исключает запрос и заполнители как из суммы, так и из $L$.
Геометрическое среднее не является точным отношением вероятностей
последовательности: извлечение корня уменьшает резкие изменения веса,
но вносит смещение. Его градиент естественно содержит $1/L$; поэтому
нельзя одновременно назвать формулу GSPO и приписать ей постоянную
нормировку Dr. GRPO без дополнительного определения.

Рассмотрим ответ из двух токенов с отношениями $1.5$ и $0.6$.
Точное отношение для последовательности равно $0.9$, а вес GSPO —
$\sqrt{0.9}\approx0.9487$. При положительном преимуществе и
$\epsilon=0.2$ GRPO ограничит слагаемое первого токена, но не второго;
в GSPO общий вес останется внутри интервала, и оба токена получат
градиент через одно и то же слагаемое. Это не только иной масштаб:
меняется то, какие части ответа продолжают участвовать в обновлении.
См. [GSPO, §4](https://arxiv.org/html/2507.18071v2#S4).

При $A=1$ посчитаем обе производные на тех же двух токенах:

<details id="grpo-code-gspo">
<summary>Код: Сравнение градиентов GRPO и GSPO</summary>

```python
gspo_old_lp = torch.full((1, 2), -2., dtype=torch.float64)
gspo_new_lp = (gspo_old_lp + torch.tensor([[1.5, .6]], dtype=torch.float64).log()).requires_grad_()
gspo_mask = torch.ones((1, 2), dtype=torch.bool)
grpo_comparison_loss = clipped_token_loss(gspo_new_lp, gspo_old_lp, [1.], gspo_mask)
grpo_comparison_gradient, = torch.autograd.grad(grpo_comparison_loss, gspo_new_lp, retain_graph=True)
sequence_log_ratio = (gspo_new_lp - gspo_old_lp).mean(-1)
gspo_ratio = sequence_log_ratio.exp()
gspo_loss = -torch.minimum(gspo_ratio, gspo_ratio.clamp(.8, 1.2)).mean()
gspo_gradient, = torch.autograd.grad(gspo_loss, gspo_new_lp)
print(f"trajectory ratio={sequence_log_ratio.exp().square().item():.6f}, GSPO ratio={gspo_ratio.item():.6f}")
print(grpo_comparison_gradient.tolist())
print(gspo_gradient.tolist())
```

</details>

GRPO даёт градиенты потери $(0,-0.3)$, GSPO — примерно
$(-0.474342,-0.474342)$. В первом случае токен с отношением 1.5 уже ограничен,
во втором оба токена получают один общий коэффициент. Интервал 0.8–1.2 здесь
выбран для сравнения арифметики. В экспериментах статьи GSPO используют
существенно более узкие границы; переносить 0.2 из GRPO как стандартную
настройку GSPO нельзя.

<span id="r1-zero-и-r1--два-разных-эксперимента"></span>

## Обучение DeepSeek-R1-Zero и DeepSeek-R1

<a id="reasoning-case-studies"></a>
<!-- source_unit_id: lecture-16-r1-case -->
<!-- source_unit_id: lecture-16-rlvr-experiments -->
<!-- source_unit_id: lecture-16-kimi-case -->
<!-- source_unit_id: lecture-16-qwen-case -->

<a id="grpo-r1-zero"></a>

### DeepSeek-R1-Zero

R1-Zero дообучали с подкреплением прямо из DeepSeek-V3-Base, без отдельного
SFT между предобучением и RL. Запрос требовал записать рассуждение и ответ
в отдельных тегах. В математике оценщик проверял конечный результат, в
задачах программирования запускал тесты. Награду за правильность складывали
с наградой за формат с равными весами
([отчёт v2, §2.2](https://arxiv.org/html/2501.12948v2#S2.SS2)).

В опыте DeepSeek средняя точность одного ответа на AIME 2024 выросла
с 15,6 до 77,9%. При выборе из 16 ответов по согласованности получили
86,7% — это отдельный протокол. Среднюю длину измеряли на обучающих
задачах. Несмотря на рост этих показателей, R1-Zero мог смешивать языки
и выдавать трудные для чтения решения. Из-за этих проблем для полного R1
добавили начальный SFT и отдельную награду за язык.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/grpo-review-2026-09/r1-zero-training-dynamics.png|R1-Zero: training dynamics of accuracy and response length]]

*Слева — качество R1-Zero на AIME 2024: один ответ и выбор по согласованности
16 ответов — разные протоколы оценивания. Справа — средняя длина ответа во
время обучения. Совместный рост двух кривых сам по себе не доказывает, что
увеличение длины является единственной причиной улучшения. DeepSeek-AI,
[расширенный отчёт, Figure 1, с. 4](https://arxiv.org/pdf/2501.12948v2#page=4);
тот же авторский рисунок опубликован в [Nature, Figure 1](https://www.nature.com/articles/s41586-025-09422-z/figures/1), CC BY 4.0.*

В расширенной версии отчёта указаны $G=16$, температура генерации 1 и
коэффициент KL 0.001. После 8 200 шагов предел длины увеличили с
32 768 до 65 536 токенов. Поэтому скачок на позднем участке графика нельзя
объяснять только изменением параметров модели: изменился и разрешённый бюджет
генерации. Оба изменения описаны в
[R1 v2, §2.1–2.3](https://arxiv.org/html/2501.12948v2#S2.SS1).

За один сбор получали 8192 ответа. Их случайно распределяли по 16
минипакетам по 512 и делали 16 шагов оптимизатора до нового сбора.
Это отличается и от 16 независимых сборов, и от 16 микропакетов
на один шаг. В отчёте R1 v2 формула записана через отношение
вероятностей целого ответа, а токеновая формула этой главы следует
DeepSeekMath. По одной записи из отчёта нельзя восстановить точный код
обновления R1.

<a id="grpo-self-correction"></a>

<span id="что-означает-наблюдаемый-момент-самокоррекции"></span>

### Самопроверка в ответах R1-Zero

В отчёте приведён пример, где модель останавливается и пересматривает решение.
В таком примере можно проверить, в каком месте изменился записанный вывод
и верно ли исправление. Сам текст не показывает, какие вычисления внутри
модели привели к ответу. Liu et al. нашли похожие пересмотры ответа у базовых
моделей ещё до RL. Слово `wait` поэтому не годится как мера улучшения:
надо сравнить решения до и после обучения, отделив верные исправления от
повторов и бесполезных смен направления.
[Understanding R1-Zero-Like Training, §2.3 и Appendix D](https://arxiv.org/html/2503.20783v1#S2.SS3).

<a id="grpo-r1-pipeline"></a>

### Полный DeepSeek-R1

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/deepseek-r1/figure2-pipeline.png|DeepSeek-R1: cold start, reinforcement learning, data selection, and a second SFT]]

*Схема читается слева направо. Фиолетовые блоки — модели, серо-синие — данные.
Стрелка `Sampling` означает передачу сгенерированных примеров, а не весов.
Справа сверху снова стоит DeepSeek-V3-Base: смешанный SFT начинается с базовой
модели. DeepSeek-AI,
[DeepSeek-R1 v2, Figure 2, с. 6](https://arxiv.org/pdf/2501.12948v2#page=6),
[публикация рисунка в Nature](https://www.nature.com/articles/s41586-025-09422-z/figures/2), CC BY 4.0.*

**Начальный SFT.** Для DeepSeek-V3-Base собирают длинные решения, в том
числе полученные от R1-Zero. В отборе и правке авторы уделяют внимание
читаемости и итоговому резюме. Эта порция данных задаёт форму ответа до
того, как модель начнёт генерировать новые решения для RL.
Подробности: [приложение B.3.2](https://arxiv.org/html/2501.12948v2#A2.SS3.SSS2).

**Первый этап RL.** Модель порождает новые решения и получает награды за
проверяемый результат. Дополнительно вводится оценка языковой согласованности:
доля слов требуемого языка в рассуждении. Такой балл может вырасти при прежней математической точности. В отдельном
опыте на дистиллированной 7B-модели авторы получили более стабильное
соблюдение языка и небольшое снижение точности решения. Для первого RL-этапа
самого R1 в §3.2.1 указан $\epsilon=10$; значение 0,2 выше относится к
учебному примеру.

**Создание обучающей смеси.** Из генераций промежуточной модели отбирают
решения; к ним добавляют данные для письма, ответов на общие вопросы и других
задач. На этой смеси снова обучают DeepSeek-V3-Base. Здесь результат первого
RL-этапа используется через сгенерированные данные: его веса не служат
начальной точкой второго SFT. Состав смеси, фильтры и инициализация определяют,
что именно получит следующая модель. Процедура отбора подробно разобрана в
[[02 Areas/ML & DL/00 Учебник/12 Post-training и Alignment/08 Reasoning distillation|следующей главе]].

**Заключительный этап RL.** Для задач с проверяемым ответом сохраняется
программная награда. Общие инструкции и оценки моделей предпочтений
подключают в последние 400 из 1700 шагов. Релевантность ответа оценивают
по заключению, безопасность — по всему сгенерированному тексту.
См. [R1 v2, §3.1–3.2](https://arxiv.org/html/2501.12948v2#S3).

В [таблице 3](https://arxiv.org/html/2501.12948v2#S3.T3) переход от
второго SFT (R1-Dev3) к R1 меняет результаты неравномерно: с 78,1 до 79,8
на AIME 2024, с 78,1 до 83,3 на IF-Eval и с 62,1 до 87,6 на AlpacaEval 2.0.
Это сравнение двух этапов конвейера целиком. Одной таблицы недостаточно,
чтобы выделить эффект именно модели предпочтений или последних 400 шагов.

<a id="grpo-kimi-partial-rollouts"></a>

<a id="kimi-k15-rl-требует-не-только-objective-но-и-производственного-контура"></a>

### Kimi k1.5: стоимость длинных решений

Пока один запрос закончен за тысячу токенов, генерация другого может
идти ещё десятки тысяч токенов. В Kimi k1.5 незаконченные ответы
переносят на следующую итерацию: сохраняют префикс и дописывают его,
а не начинают заново. Весам за это время разрешено обновиться.
См. [Kimi k1.5, §2.6.2](https://arxiv.org/html/2501.12599v1#S2.SS6.SSS2).

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/grpo-2026-10-24/kimi-partial-rollouts.svg|Kimi k1.5: partial rollouts and replayed response segments]]

*Прошлые сегменты ответа поступают из replay buffer, а текущий сегмент
генерируется на очередной итерации. Это повторное использование уже написанных
токенов, а не независимая новая попытка от исходного запроса. Kimi Team,
[Kimi k1.5, Figure 3(b)](https://arxiv.org/html/2501.12599v1#S2.F3),
CC BY-NC-ND 4.0. Полный исходный SVG без изменений.*

Для траектории задают лимит новых токенов за итерацию. Пусть в учебном
примере лимит равен 2048, а модель к этой границе не закончила ответ.
В буфер попадает префикс из 2048 токенов. На следующей итерации модель
получает запрос вместе с ним и начинает с токена 2049. Если между
итерациями обновили веса, начало и продолжение принадлежат разным стратегиям.
Другие рабочие процессы тем временем могут брать короткие задачи. В отчёте также допускают исключение некоторых прошлых сегментов из
функции потерь и раннюю остановку повторяющихся фрагментов. Поэтому журнал
должен различать уже сохранённый контекст, вновь сгенерированные токены и
токены, по которым действительно вычислялся градиент. Экономия повторной
генерации сама по себе не означает точного on-policy обновления всей цепочки.

<a id="grpo-kimi-objective"></a>

Алгоритм Kimi k1.5 тоже не совпадает с формулой GRPO выше. В §2.3.2 авторы
получают из регуляризованной задачи квадратичную потерю по логарифму отношения
вероятностей ответа. В практической оценке участвуют центрированная награда
и квадрат отклонения log-ratio; опорная модель меняется между итерациями,
а состояние оптимизатора сбрасывается. Отсутствие отдельного критика — общая
черта нескольких методов, а не достаточный признак GRPO.

Обозначим логарифм отношения вероятностей целого ответа через $\ell_j$,
а центрированную награду — через $a_j=r_j-\bar r$:

$$
\begin{aligned}
\ell_j&=\log\pi_\theta(y_j,z_j\mid x)\\
&\quad-\log\pi_{ref}(y_j,z_j\mid x).
\end{aligned}
$$

Направление обновления
из уравнения (3) отчёта можно записать как

$$
g=\frac1k\sum_j(a_j-\tau\ell_j)
\nabla_\theta\log\pi_\theta(y_j,z_j\mid x).
$$

Слагаемое $a_j$ усиливает ответы с наградой выше средней. Член
$-\tau\ell_j$ противодействует отклонению вероятности от reference:
если вероятность выросла, он отрицателен; если упала, положителен.
При $a=(0.5,-0.5)$, $\ell=(0.2,-0.2)$ и $\tau=0.5$ коэффициенты равны
$(0.4,-0.4)$. Здесь нет плато clipping, как в PPO: поправка меняется
непрерывно с $\ell$. Это сравнение формул обновления, а не доказательство,
что один способ лучше другого.

<details id="grpo-code-kimi">
<summary>Код: Градиент потерь Kimi k1.5</summary>

```python
kimi_old_lp = torch.tensor([-2., -2.], dtype=torch.float64)
kimi_new_lp = torch.tensor([-1.8, -2.2], dtype=torch.float64, requires_grad=True)
kimi_a = torch.tensor([.5, -.5], dtype=torch.float64)
kimi_tau = .5
kimi_log_ratio = kimi_new_lp - kimi_old_lp
# Отрицательный градиент этой потери совпадает с g при фиксированных данных.
kimi_loss = -(kimi_a * kimi_new_lp - .5 * kimi_tau * kimi_log_ratio.square()).mean()
kimi_gradient, = torch.autograd.grad(kimi_loss, kimi_new_lp)
print(f"Kimi ascent coefficients: {(kimi_a-kimi_tau*kimi_log_ratio).tolist()}")
print(f"loss gradient, including 1/k: {kimi_gradient.tolist()}")
```

</details>

Градиенты потери по двум логарифмам равны $(-0.2,0.2)$ после усреднения
по двум ответам. В модели они далее умножаются на производные логарифмов
вероятностей по общим параметрам. Средняя награда здесь — практическая
замена $\tau\log Z$ из исходного вывода; это приближение, а не тождество
для произвольного $\tau$.

<a id="grpo-kimi-length-reward"></a>

Управление длиной влияет и на награду. В Kimi k1.5 короткое правильное решение
может получить бонус, длинное — штраф; неправильному решению бонус за краткость
не дают. При длинах 100 и 300 токенов нормированная величина из отчёта
$0.5-(L-L_{min})/(L_{max}-L_{min})$ равна соответственно $0.5$ и $-0.5$.
Для правильных решений сохраняется этот знак; для неправильных положительную
часть заменяют нулём. Так «ответить неверно, но быстро» не становится
самостоятельно вознаграждаемой стратегией. Если все длины равны, добавка нулевая.
Авторы вводят штраф не с начала обучения, чтобы сначала дать модели освоить
решение задач. Это явное изменение предпочтения между качеством и стоимостью,
а не техническая нормировка функции потерь.
[Kimi k1.5, §2.3.3](https://arxiv.org/html/2501.12599v1#S2.SS3.SSS3).

<a id="grpo-qwen3-stages"></a>

<a id="qwen3-несколько-стадий-вместо-одной-кнопки-reasoning"></a>

### Qwen3: обучение двух режимов ответа

В отчёте Qwen3 мая 2025 года крупные модели проходят четыре стадии:
начальный SFT на длинных решениях, RL для рассуждений, объединение режимов
с рассуждением и без него, затем RL на общих задачах. Третья стадия нужна
потому, что длинное решение полезно не для любого запроса. Модель должна
уметь как решать сложную задачу, так и отвечать на простой вопрос без
избыточного разбора.

Часть небольших моделей семейства обучали дистилляцией от крупных.
Стоимость четырёх стадий для большой модели нельзя переносить
на каждый маленький чекпойнт. Описание относится к выпуску Qwen3
мая 2025 года; статья о GSPO вышла позднее. См.
[Qwen3 Technical Report, §4.1–4.5](https://arxiv.org/html/2505.09388v1#S4).

Для cold start сначала отбрасывают непроверяемые запросы и слишком простые
вопросы, решаемые без цепочки рассуждений. Кандидатов генерирует QwQ-32B;
фильтры проверяют ответ, повторы, смешение языков и согласованность рассуждения
с итогом. Следующий RL-этап использует отдельные 3995 пар «запрос — проверка»,
не использованных для cold start. Это не означает, что всего данных во всех
четырёх стадиях было 3995.

На стадии слияния режимов SFT продолжают именно с модели после reasoning RL.
Это отличается от второго SFT в схеме R1, где снова берут базовые веса.
Данные с рассуждением получают от текущей модели посредством отбора решений,
а для коротких ответов собирают отдельную смесь. Флаги `/think` и `/no_think`
в запросе или системном сообщении определяют выученный формат ответа.
В non-thinking режиме у ответа остаётся пустой блок `<think>...</think>`;
в многошаговом диалоге действует последний флаг. Поэтому режим задаётся
обучением и сериализацией диалога, а не заменой архитектуры Transformer.

В заключительном General RL используют три источника награды: правила,
оценивание ответа относительно эталона моделью Qwen2.5-72B-Instruct и
отдельную модель предпочтений для запросов без эталона. Поэтому этот этап
нельзя описывать как одну проверку правильного числа. Для агентных задач
генерация включает многошаговое взаимодействие с реальной средой и её
обратную связь. Какую часть ответа оценивают и какие действия разрешает
среда, определяет конкретная задача. См.
[Qwen3, §4.4](https://arxiv.org/html/2505.09388v1#S4.SS4).

<a id="grpo-failures"></a>

<span id="характерные-сбои-и-наблюдаемые-показатели"></span>

## Диагностика обучения

| симптом | проверка и возможная причина |
|---|---|
| награда растёт, проверочное качество — нет | проверить награду на новых задачах и намеренных атаках: возможны обход проверки или утечка данных |
| длина быстро растёт | сравнить правильность при фиксированном лимите длины; проверить награду за длину и завершение ответа |
| энтропия падает | проверить размер шага и число уникальных ответов: модель могла потерять разнообразие |
| у 90% групп нулевая дисперсия | проверить долю успехов: задачи могут быть слишком лёгкими или слишком трудными |
| KL резко меняется | проверить версии модели и отношения вероятностей: ответы могли устареть, а обновление — оказаться чрезмерным |
| функция потерь становится NaN | проверить $\epsilon$, конечность вероятностей и маски; малый разброс наград усиливает ошибки |
| формат улучшается без правильности | разделить составляющие награды: вес требования к формату может подавлять правильность |

Если награда растёт, начните со сравнения её составляющих с pass@1
и pass@$k$ на отложенных задачах. Чтобы понять цену роста, сопоставьте
квантили длины, долю ответов с EOS и число сгенерированных токенов
на одно успешное решение. Для самого обновления полезно записывать
долю смешанных групп, энтропию, KL, квантили отношений вероятностей
и долю слагаемых на плато clipping отдельно для каждого знака.

<a id="grpo-open-implementations"></a>

## Открытые реализации

- [Open-R1](https://github.com/huggingface/open-r1): примеры перехода
  от SFT до GRPO; есть схемы для одного узла и распределённого генератора vLLM.
- [Open Instruct](https://github.com/allenai/open-instruct): Tülu 3 RLVR и
  открытые промежуточные контрольные точки.
- [verl](https://github.com/verl-project/verl): Ray workers, FSDP/Megatron,
  vLLM/SGLang и конфигурации GRPO/DAPO для крупных запусков.
- [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF): Ray + vLLM + DeepSpeed,
  динамический отбор задач и несколько алгоритмов обучения с подкреплением.

У некоторых дистиллированных моделей шаблон уже помещает `<think>`
в префикс запроса. Если программа проверяет только вновь сгенерированный
суффикс, открывающего тега там не будет. Сначала проверяют, что именно
получает функция награды. В зависимости от контракта меняют шаблон или
границу разбора, а не обучают модель повторно ставить тег.

<span id="практика-и-первоисточники"></span>

## Источники

### Объяснения и реализации

- Hugging Face — [Reasoning Course](https://huggingface.co/reasoning-course) и
  [GRPOTrainer guide](https://huggingface.co/docs/trl/main/grpo_trainer).
- Stanford CS336 — [лекция 16 о RLVR](https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf)
  и [задание 5](https://github.com/stanford-cs336/assignment5-alignment/tree/c2734a26308710949fe13226960a1e8cece94b7e):
  разбор нормировок, накопления градиента и перевзвешивания сохранённых ответов.
- Nathan Lambert — [RLHF Book course](https://rlhfbook.com/course), лекции по
  градиентам стратегии, RLVR и современному дообучению; доступны слайды.
- [Open-R1 blog](https://huggingface.co/blog/open-r1) — реконструкция
  неопубликованных деталей данных и кода R1, а также схема проекта.

### Первоисточники

- Shao et al., 2024 — [DeepSeekMath](https://arxiv.org/abs/2402.03300):
  исходная публикация GRPO.
- DeepSeek-AI, 2025 — [DeepSeek-R1](https://arxiv.org/abs/2501.12948):
  R1-Zero, стадии R1, результаты и дистилляция; расширенная версия v2
  уточняет данные, гиперпараметры и протоколы оценки.
- Liu et al., 2025 — [Understanding R1-Zero-Like Training](https://arxiv.org/abs/2503.20783):
  Dr. GRPO, анализ нормировок по разбросу наград и длине ответа.
- Tajwar et al., 2026 — [Maximum Likelihood Reinforcement Learning](https://arxiv.org/abs/2602.02710):
  исходная постановка MaxRL; её знаменатель отличается от учебной абляции A5.
- Yu et al., 2025 — [DAPO](https://arxiv.org/abs/2503.14476v2): отбор неоднородных групп, нормировка по токенам и штраф за длину.
- Zheng et al., 2025 — [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071):
  геометрическое среднее отношений вероятностей и ограничение на уровне ответа.
- Kimi Team, 2025 — [Kimi k1.5](https://arxiv.org/abs/2501.12599), и Yang et
  al., 2025 — [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388):
  многостадийное обучение рассуждениям и стоимость генерации.
- Ahmadian et al., 2024 — [Back to Basics: REINFORCE Style Optimization for Learning from Human Feedback](https://arxiv.org/abs/2402.14740):
  оценки градиента без отдельной функции ценности.

В [[00 Учебник/12 Post-training и Alignment/08 Reasoning distillation|следующей главе]]
разберём, как из сгенерированных решений составили набор для SFT
и как на этом материале учили модели меньшего размера.
