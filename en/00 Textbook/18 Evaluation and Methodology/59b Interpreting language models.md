---
title: Interpreting language models
description: "Use probes, intermediate readouts, activation patching, and sparse autoencoders to investigate number agreement."
type: textbook-chapter
status: canonical
locale: en
source_language: en
translation_of: "00 Учебник/18 Evaluation и методология/59b Интерпретируемость языковых моделей.md"
translation_status: current
canonical_revision: "b2f9a55ad207cf1279d04bf2fa4d575e8d4281966d47be203e48bb5cb41a555c"
translation_reviewed: "2026-12-08"
last_updated: 2026-12-08
last_verified: 2026-12-08
reference_terms:
  - label: "Linear probes and memorization controls"
    anchor: interp-probe
  - label: "Logit lens and tuned lens: reading an intermediate layer"
    anchor: interp-lens
  - label: "Activation patching and logit difference"
    anchor: interp-patching
  - label: "Induction heads and circuit tests"
    anchor: interp-circuits
  - label: "Sparse autoencoders and reconstruction checks"
    anchor: interp-sae
primary_sources:
  - https://web.stanford.edu/~jurafsky/slp3/10.pdf
  - https://aclanthology.org/D19-1275/
  - https://arxiv.org/abs/2303.08112v6
  - https://aclanthology.org/2025.emnlp-main.529/
  - https://arxiv.org/abs/2309.16042
  - https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html
  - https://arxiv.org/abs/2209.11895v1
  - https://arxiv.org/abs/2406.04093v1
previous: "[[00 Учебник/18 Evaluation и методология/59 Оценивание моделей и контаминация]]"
next: "[[00 Учебник/15 Embeddings, Retrieval и RAG/60 Embeddings и metric learning]]"
---

In *The key to the cabinets …*, the verb agrees with *key*, so *is*
fits even though *cabinets* is closer. Change *key* to *keys* and
*are* fits instead. Suppose the model ranks the correct verb higher
in both cases. We can test where the subject's number is readable
and whether replacing an activation changes the margin between the
two verbs.

Compare the same two next-token logits, $z_{\mathrm{is}}$ and
$z_{\mathrm{are}}$, for both prefixes. Before running the experiment,
check that both continuations with their leading spaces are single
tokens and that the positions you plan to compare align across the
two inputs. Otherwise the intervention may change more than you
intended.

<a id="interp-probe"></a>

## What can we read from an activation?

A *probe* is a separate classifier trained on the model's activations.
Let $h$ be the hidden state at the last position after a chosen
layer. Freeze the language model, label each input with the subject's
number, and train only $w$ and $b$ in $\sigma(w^\top h+b)$. If the
classifier succeeds on held-out inputs, we know that this readout
can recover subject number from $h$.

If the same nouns appear in both sets, the classifier may learn
to recognize `key`. Hold out whole lemmas to test whether that
readout transfers to new words. Include both mismatch patterns:
*The key to the cabinets …* and *The keys to the cabinet …*. A rule
that agrees with the nearest noun picks the wrong verb in each case.

Hewitt and Liang used a control task for part-of-speech probes.
They sampled a random label for each word type and kept that label
fixed across all its occurrences. A probe can learn these arbitrary
assignments without learning anything about syntax. The difference
between accuracy on the real and control tasks, measured in
percentage points, is their measure of *selectivity*.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/interpretability-2026-11-22/hewitt-liang-selectivity-fig2.png|Hewitt and Liang's plot: as the MLP probe reaches ten hidden units, part-of-speech accuracy levels off, but control accuracy keeps rising and the gap narrows.]]

*John Hewitt and Percy Liang, [Designing and Interpreting Probes with Control Tasks](https://aclanthology.org/D19-1275/), [Figure 2](https://aclanthology.org/D19-1275.pdf#page=2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original plot, extracted without changes.*

One MLP in the paper reaches 97.3% on the real task and 92.8% on the control,
a gap of 4.5 points. The linear probe reaches 97.2% and 71.2%,
respectively, a gap of 26.0 points. Almost identical headline scores
come with very different abilities to learn random word labels.
Neither score shows that the language model itself needs the
feature the probe found.

<a id="interp-lens"></a>

## Reading a prediction from an intermediate layer

At the end of a decoder's forward pass, final normalization $N_f$
and the vocabulary projection $W_U$ convert the last hidden state
into logits. The *logit lens* applies the same readout to an
intermediate state $h_\ell$: $\tilde z_\ell=W_U N_f(h_\ell)$.
Plotting $\tilde z_{\ell,\mathrm{is}}-\tilde z_{\ell,\mathrm{are}}$
across layers shows where this readout starts favoring one
continuation over the other.

The decoder does not compute these intermediate logits during
ordinary generation. An early layer might carry information in a
direction that the final readout does not expose. Belrose and
colleagues train a separate affine translator $A_\ell h_\ell+b_\ell$
at each layer before applying the final readout. The *tuned lens*
uses the original decoder's next-token distribution as its target.
The decoder stays frozen; only the translator's weights are updated.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/interpretability-2026-11-22/belrose-tuned-lens-fig2.png|Belrose and colleagues show a dotted path from intermediate state h1 through a learned translator to the vocabulary readout, bypassing the remaining decoder blocks.]]

*Nora Belrose et al., [Eliciting Latent Predictions from Transformers with the Tuned Lens, v6](https://arxiv.org/abs/2303.08112v6), [Figure 2](https://arxiv.org/pdf/2303.08112v6#page=2), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figure groups the final normalization with the readout; equation (3) makes it explicit.*

Follow the dotted path in the figure: it ends at a diagnostic
prediction and never replaces the normal forward pass. If the
lens at an early layer favors *is*, that shows what this particular
readout can recover there. To test whether the activation affects
the decoder's actual prediction, we can replace it and measure the
result.

<a id="interp-patching"></a>

## Replacing an activation

Start with a clean forward pass on *The key to the cabinets* and save
its activations. Run *The keys to the cabinets* and record the
unmodified prediction for this contrast. Then run the contrast
again, replacing one activation with the clean activation from the
same layer and token position. Recompute the rest of the forward
pass with the same weights. Reusing already computed outputs from
downstream blocks would hide the effect of the replacement.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/interpretability-2026-11-22/yeo-activation-patching-fig1.png|Yeo and colleagues show the clean input on the left and a modified first word on the right. The dotted line marks the transfer of a hidden state before measuring the right-hand output.]]

*Wei Jie Yeo, Ranjan Satapathy, and Erik Cambria, [Towards Faithful Natural Language Explanations](https://aclanthology.org/2025.emnlp-main.529/), [Figure 1](https://aclanthology.org/2025.emnlp-main.529.pdf#page=3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The diagram shows the transfer; the protocol in § 3.1 specifies matching layer and position indices.*

Write $m=z_{\mathrm{is}}-z_{\mathrm{are}}$. In a toy decoder the
state is $h=(a,b,c)$ and everything downstream of the intervention
reduces to $m=1.5a+0.5b$. The clean run gives $(1,1,1)$ and $m=2$;
the contrast gives $(-1,-1,-1)$ and $m=-2$. The sign of $c$
distinguishes the two inputs, but $c$ does not enter the downstream
calculation.

| Copied from the clean run | State after patching | Margin $m$ |
| --- | --- | ---: |
| Nothing | $(-1,-1,-1)$ | $-2$ |
| Just $a$ | $(1,-1,-1)$ | $1$ |
| Just $b$ | $(-1,1,-1)$ | $-1$ |
| Just $c$ | $(-1,-1,1)$ | $-2$ |
| All three coordinates | $(1,1,1)$ | $2$ |

Patching $a$ shifts the margin by $1-(-2)=3$. Changing the
input in the first place shifted it by $2-(-2)=4$. The fraction of
that change recovered by the patch is

$$
R = \frac{m_{\mathrm{patch}} - m_{\mathrm{contrast}}}
         {m_{\mathrm{clean}} - m_{\mathrm{contrast}}}.
$$

The recoveries for $a$, $b$, and $c$ are $3/4$, $1/4$, and $0$.
A probe could read the label perfectly from $c$ in this example,
yet replacing it has no effect on the prediction.

The ratio is unstable when the clean and contrast margins nearly
coincide. Use several sentence pairs and report the raw margins
as well as normalized recovery. A patch can move the answer
beyond the clean baseline or farther away from it. In those cases,
$R$ falls outside $[0,1]$; it is a normalized change in a metric,
not a probability.

Patching identifies an effect for a particular intervention and
contrast. A transferred state may carry several features at once.
Try reversing the patch or removing the component and checking
whether the original answer deteriorates. Even failure to change
the answer is ambiguous: another part of the model may compensate
for the intervention.

<a id="interp-circuits"></a>

## Testing a circuit: induction heads

Consider the prefix $A,B,C,A$. An induction head can raise the
logit for $B$ because $B$ followed $A$ earlier in the prefix.
Matching token identities directly would find the earlier $A$.
The head needs to read from the position after it.

In a two-layer circuit, a head in the first layer writes information
about the previous token into the residual stream at each position
after the first. The state at $B$ now carries information about both
the current $B$ and the earlier $A$. The second head reads the
previous token into its key and the current token into its value.
The query from the last $A$ matches the key at $B$, then reads
information about $B$ from that position's value.
The query–key dot product (QK) determines the attention score.
The value and output projections (OV) determine what the head
adds to the residual stream at the resulting weight.

<a id="interp-induction-qk-ov"></a>

![[00 Учебник/Assets/Figures/curated/interpretability-induction-2026-12-08/olsson-induction-qk-ov.png|Two diagrams from Olsson and colleagues trace a query from a later word fragment, a key at an earlier position, the value transfer, and the change in the continuation's logit.]]

*Catherine Olsson et al., [In-context Learning and Induction Heads, v1, p. 25](https://arxiv.org/pdf/2209.11895v1#page=27),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Both panels and the original caption are intact; only the surrounding page text was removed.*

In the top panel, the later `Pot` supplies the query in teal. The key
at the earlier `ters` carries information from the preceding `Pot`
via the green path. The red line shows the value transfer; violet
marks the effect on the logit for `ters` after the later `Pot`.
The lower panel shows a richer query that also takes information
from the previous token.

Suppose the last $A$ gives attention scores $(0,3,0,0)$ to the
four positions $A,B,C,A$. The weight on $B$ is then
$e^3/(e^3+3)\approx0.87$. If the transformed value at $B$ would add
one unit to the $B$ logit at full weight, it adds $0.87$ here.
Zero only the matching score and the weight drops to $1/4$.
Zero the value instead and the weight stays at $0.87$, but its
contribution to the $B$ logit disappears. These scores and values
are for a toy head, not measurements from a trained model.

Olsson and colleagues compared weight analyses with ablation results
in small models. Testing on repeated random tokens helps separate
copying from remembered phrases. It does not show that the same
circuit explains every form of in-context learning.

<a id="interp-sae"></a>

## A sparse dictionary of directions

A *sparse autoencoder* (SAE) learns to reconstruct saved activations
from a frozen language model. Its encoder scores a set of directions
for each $h$. A TopK encoder keeps the $k$ highest scores and sets
the other coefficients to zero. The decoder adds the chosen
directions with those weights: $\hat h=b+\sum_j z_j d_j$. The dictionary
can have more directions than $h$ has dimensions, even though each
activation uses at most $k$ of them.

Given scores $(2,0.1,1,-1)$ and $k=2$, the encoder returns
$z=(2,0,1,0)$. With $b=0$, $d_1=(0.5,0,0)$, and $d_3=(0,1,0)$,
the decoder returns $2d_1+d_3=(1,1,0)$. The training signal is
the error against the saved activation. It needs no labels such
as “singular subject.”

Return to $h=(1,1,1)$. Replacing it with $(1,1,0)$ loses the
third coordinate and leaves $m=2$. The reconstruction $(0,1,1)$
has the same squared error but drops the margin to $0.5$.
A useful evaluation therefore measures the effect of substituting
$\hat h$ for $h$ in the original decoder as well as the error
between the two vectors.

<details>
<summary>Check patch recovery and reconstruction error</summary>

~~~python
from math import isclose

clean = (1.0, 1.0, 1.0)
contrast = (-1.0, -1.0, -1.0)

def margin(h):
    return 1.5 * h[0] + 0.5 * h[1]

def patch(dst, src, i):
    return tuple(src[j] if j == i else v for j, v in enumerate(dst))

def recovery(h):
    return (margin(h) - margin(contrast)) / (margin(clean) - margin(contrast))

assert (margin(clean), margin(contrast)) == (2, -2)
assert (clean[2] > 0, contrast[2] > 0) == (True, False)
assert [recovery(patch(contrast, clean, i)) for i in range(3)] == [0.75, 0.25, 0]
stable, shifted = (1., 1., 0.), (0., 1., 1.)

def squared_error(h):
    return sum((a - b) ** 2 for a, b in zip(clean, h))

assert squared_error(stable) == squared_error(shifted) == 1
assert isclose(margin(stable), 2) and isclose(margin(shifted), 0.5)
print("probe reads the unused coordinate; recovery: 0.75 / 0.25 / 0")
~~~

</details>

Gao and colleagues plot normalized reconstruction error against
the increase in GPT-2 small's cross-entropy after substitution.
Around a normalized error of $0.1$, some methods incur more
loss than others at the same number of active coefficients. This
test measures what predictions survived reconstruction. It does
not tell us whether a single direction has a useful description.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/interpretability-2026-11-22/gao-reconstruction-and-loss-fig5b.png|Gao and colleagues compare normalized MSE on the horizontal axis and the cross-entropy increase on the vertical axis. Methods with similar MSE can have different downstream losses.]]

*Leo Gao et al., [Scaling and evaluating sparse autoencoders, v1](https://arxiv.org/abs/2406.04093v1), [Figure 5(b)](https://arxiv.org/pdf/2406.04093v1#page=5), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Right panel extracted with axes and legend intact.*

A direction that activates strongly on *keys* and *cabinets* might
track plurality. Test it on *The key to the cabinets …* to see whether
it affects agreement with the subject or merely tracks a plural noun.
To measure the effect of removing that direction, subtract $z_j d_j$
from the original $h$. This preserves the residual $h-\hat h$.
Subtracting from $\hat h$ instead would mix the ablation with the
effect of replacing the activation by its reconstruction.

## Sources

- Daniel Jurafsky and James H. Martin, [Interpretability](https://web.stanford.edu/~jurafsky/slp3/10.pdf), §§ 10.2–10.3 and 10.6: probes, intermediate readouts, and induction heads.
- [Hewitt and Liang](https://aclanthology.org/D19-1275/), §§ 2–3 and Figure 2: control labels and selectivity.
- [Belrose et al., v6](https://arxiv.org/html/2303.08112v6), §§ 2–4: the logit lens, the tuned lens training objective, and separate intervention tests.
- [Yeo, Satapathy, and Cambria](https://aclanthology.org/2025.emnlp-main.529/), § 3.1 and Figure 1: the activation patching protocol.
- [Zhang and Nanda](https://arxiv.org/abs/2309.16042), §§ 2–4: differences across patching metrics and contrasts.
- [Olsson et al.](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html), *Induction Heads*, *Direct ablation*, and *Mechanistic plausibility*.
- [Gao et al., v1](https://arxiv.org/html/2406.04093v1), §§ 2 and 4 and Figure 5: TopK, reconstruction error, and downstream loss.

**Previous:** [[00 Учебник/18 Evaluation и методология/59 Оценивание моделей и контаминация|Model evaluation and contamination]].
**Next:** [[00 Учебник/15 Embeddings, Retrieval и RAG/60 Embeddings и metric learning|Embeddings and metric learning]].
