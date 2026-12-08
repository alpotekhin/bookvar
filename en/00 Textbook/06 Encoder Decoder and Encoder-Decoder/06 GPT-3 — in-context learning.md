---
title: GPT-3 — scaling and in-context learning
type: textbook-chapter
status: canonical
locale: en
translation_status: current
canonical_revision: "325f08aab197ce1b7698b125700c1d8e6d263d531f0b1fa97d470f76f7e80211"
translation_reviewed: "2026-12-08"
translation_of: "00 Учебник/06 Encoder, Decoder и Encoder-Decoder/06 GPT-3 — in-context learning.md"
last_updated: 2026-12-08
primary_sources:
  - https://arxiv.org/abs/2005.14165v4
  - https://github.com/openai/gpt-3/tree/d7a9bb505df6f630f9bab3b30c889e52f22eb9ea
  - https://stanford-cs324.github.io/winter2022/lectures/capabilities/
  - https://jalammar.github.io/how-gpt3-works-visualizations-animations/
  - https://aclanthology.org/2022.emnlp-main.759/
  - https://aclanthology.org/P19-1472/
previous: "[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/05 GPT-2 — zero-shot через язык]]"
next: "[[02 Areas/ML & DL/00 Учебник/07 Анатомия современной LLM/01 LLaMA как базовая архитектура]]"
---

# GPT-3: scaling and in-context learning

For a premise/hypothesis pair,
[[en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/04 GPT-1 — generative pre-training|GPT-1]]
was fine-tuned with a classifier, while the
[[en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/05 GPT-2 — zero-shot through language#gpt2-relation-prefix|GPT-2]]
textbook example scores three labels as text after `Relation:`. With GPT-3, completed pairs
are placed before that same pair and the continuations are scored again with the same
weights. Brown et al. compared this shift from zero-shot to few-shot across eight models from
125 million to 175 billion parameters.

<a id="gpt3-relation-shots"></a>

## One task with zero, one, or two examples

The first two pairs already have labels. The final pair about the cat
is the same query used in the GPT-2 chapter and still ends at the colon.
Its reference label stays outside the prompt so it can be used to check
the prediction afterward.

~~~text
Premise: A robin is singing.
Hypothesis: A bird is singing.
Relation: entailment

Premise: The door is open.
Hypothesis: The door is shut.
Relation: contradiction

Premise: A cat sleeps.
Hypothesis: An animal rests.
Relation:
~~~

For **zero-shot**, keep only the final pair. For **one-shot**, put the
door example before it. For **two-shot**, use the whole block.
With no separate instruction, these prompts take 20, 45, and 72 tokens
under the released GPT-2 byte-level BPE that GPT-3 retained
([§2.1](https://arxiv.org/html/2005.14165v4#S2.SS1)).
The colon, ID 25, is still the final token. Its index moves from
19 to 44 or 71. Use the output at that position to score the start
of the label.

In all three prompts, ` entailment` takes two tokens (39793, 434).
Read the probability of ` entail` from the first distribution, then
feed that token and score `ment`. For example, if the first probability
moves from $0.40$ to $0.60$ and the second stays at $0.50$, the product
moves from $0.20$ to $0.30$. That is enough to reverse the choice if
` neutral` still scores $0.25$. The token counts and arithmetic are
checked; the probabilities are illustrative, not GPT-3 measurements
or an item from ANLI.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt-continuity-2026-11-10/min-figure2-demonstrations.png|Three labeled lines go into the prompt; the fourth ends at a blank. Positive is shown separately as the model's prediction.]]

*Sewon Min et al., [Rethinking the Role of Demonstrations, Figure 2, p. 11049](https://aclanthology.org/2022.emnlp-main.759.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The complete figure is cropped from the paper; the labels are unchanged.*

Min et al. illustrate a different task: classifying the sentiment of
a news snippet. The model reads three lines with completed labels and
a fourth line with a blank. The `Positive` below the LM box is the
prediction, not part of the input. Remove the three labeled lines for
the no-demonstration condition. The new snippet stays the same and the
reference label used to compute accuracy is kept separately.

In [Min et al., §4.1](https://aclanthology.org/2022.emnlp-main.759.pdf#page=3),
the demonstration inputs stay fixed but their labels are randomly
drawn from the same label set. On the classification and multiple-choice
tasks studied, performance drops only modestly for most models. The
examples still show the format, permissible labels, and type of input.
That experiment does not establish that correct labels are dispensable
when the examples must specify a previously unseen rule.

<a id="where-the-learning-happens"></a>

## Demonstrations and fine-tuning

In ordinary fine-tuning, an input–correct-answer pair defines a loss.
Backward computes gradients, an optimizer changes parameters, and the
saved checkpoint retains those updates. This is how
[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/04 GPT-1 — генеративное предобучение|GPT-1]]
trains a classifier for a new task.

In GPT-3's few-shot experiments, completed pairs become part of the
input sequence, followed by a new question without an answer.
Let $D$ denote demonstrations, $q$ the question, and $y$ the answer:

$$
P_\theta(y\mid D,q)=\prod_{t=1}^{|y|}
P_\theta(y_t\mid D,q,y_{<t}).
$$

Remove $D$ from the next prompt and the model no longer reads those
lines. They were not written into $\theta$; they changed the input tokens
and the states computed from them.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/figure-replacements-2026-10-30/gpt3-demonstrations-frame-171.png|Two completed description-and-code pairs precede an unfinished third pair. The generated continuation is separate from the input.]]

*Jay Alammar, [How GPT3 Works — examples in the prompt](https://jalammar.github.io/how-gpt3-works-visualizations-animations/).
Two completed description–code pairs precede an unfinished third pair.
The continuation is generated below; no weight update is shown.
Complete frame 171 of the [original animation](https://jalammar.github.io/images/gpt3/09-gpt3-generating-react-code-example.gif),
exported to lossless PNG without cropping or relabeling,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Alammar presents the prompt format as his reconstruction, not a recorded GPT-3 run.
The paper's zero-/one-/few-shot comparison remains available in
[Figure 2.1](https://arxiv.org/pdf/2005.14165v4#page=7).*

Shots count complete demonstrations, not sentences or instructions.
A task description plus one new question is zero-shot. One completed
pair before it is one-shot. In Brown et al.'s few-shot experiments,
there are usually many more than two examples: 10 to 100, as far
as the 2048-token window allows. The authors do not fine-tune GPT-3
on these tasks.

The [[en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/05 GPT-2 — zero-shot through language#gpt2-translation-prefix|GPT-2 translation experiment]]
already put completed pairs before the new sentence. In the GPT-2 paper,
“zero-shot transfer” meant no task-specific weight updates. GPT-3
counts completed examples separately: the same weights can be evaluated
with zero, one, or several demonstrations.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt3-2026-10-22/10-gpt3-fine-tuning.gif|The animation goes from a pretrained model and labeled examples to an updated model for a specific task.]]

*Jay Alammar, [How GPT3 Works — Fine-tuning](https://jalammar.github.io/how-gpt3-works-visualizations-animations/).
The animation shows additional training of pretrained parameters.
The preceding image instead places examples in the input at fixed weights.
Original unchanged,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).*

In translation, pairs can indicate the direction and answer format,
but cannot by themselves teach both languages. For an unusual word
transformation, examples may specify the rule itself. One successful
answer does not distinguish those cases (paper, Section 5).

<span id="архитектура-знакомый-блок-в-новом-масштабе"></span>

## GPT-3 architecture

GPT-3 retains GPT-2's decoder-only architecture: next-token prediction,
pre-sublayer normalization, modified initialization, and reversible
tokenization. FFN width is $4d_{\rm model}$. Attention remains causal.
Compared with GPT-2, context grows from 1024 to 2048 tokens, and full
attention layers alternate with locally banded sparse layers
([§2.1](https://arxiv.org/pdf/2005.14165v4#page=8)).

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt3-2026-10-22/07-gpt3-processing-transformer-blocks.gif|The vertical arrow traces one position through a stack of decoder blocks ending at block 96.]]

*Jay Alammar, [How GPT3 Works — stack of 96 decoder layers](https://jalammar.github.io/how-gpt3-works-visualizations-animations/).
One token passes through all 96 blocks of the largest model. Dots
represent omitted blocks between 4 and 96. Internal attention and FFNs
are not drawn; the animation does not specify local-layer masks.
Original animation,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).*

The 175B model has hidden width 12,288, 96 heads, head dimension 128,
and FFN width 49,152. For one length-$T$ request, block input has
shape $[1,T,12288]$. Projected and head-split Q/K/V have shape
$[1,96,T,128]$. Head outputs concatenate and project back to 12,288;
the FFN then applies its two dense projections at each position.
Sparse attention connections do not mean MoE: this GPT-3 has no router
or selection of several experts.

<a id="gpt3-full-local-attention"></a>

### Full and local attention

In GPT-2, the query at position $i$ could read keys at every $j\le i$
in every layer. GPT-3 keeps full layers and alternates them with layers
that restrict each query to its own position and a band immediately to
its left.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/long-context-review-2026-09/mistral-sliding-window.png|Two masks for The cat sat on the; in the on row, the full mask allows The and the local mask excludes it]]

*Albert Q. Jiang et al., [Mistral 7B, Figure 1](https://arxiv.org/html/2310.06825v1#S2.F1).
[Unmodified original](https://arxiv.org/html/2310.06825v1/swa.png),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The right panel shows a stack of local layers in Mistral, not GPT-3's
alternating pattern.*

In the `on` row, each column is a key. The full mask allows `The`,
`cat`, `sat`, and `on`. The middle panel's window holds three positions
including the query itself, so `The` drops out. The final `the` is to
the right of the query and stays masked in both panels. A one admits
the score to softmax; it does not specify its weight. The GPT-3 paper
does not give the exact band width in [Section 2.1](https://arxiv.org/html/2005.14165v4#S2.SS1).

Take the query at `sleeps` in the [[00 Учебник/05 Attention и Transformer/02 Self-Attention — Q, K, V|three-position attention example]].
It gives scaled scores $(1,1,2)/\sqrt2$ for `a`, `cat` and `sleeps`.
Full causal attention permits all three, with weights
$(0.2483,0.2483,0.5035)$. A two-position window masks `a`, so
softmax now normalizes only across `cat` and `sleeps`, giving
$(0,0.3302,0.6698)$. The projection weights and the remaining scores
stay the same. The difference comes from the mask.

A local band restricts direct reading in one layer, not all input
positions capable of affecting the final output. Suppose the first
layer is full and the second local with width 3. Position 7 in layer
two reads states 5, 6, and 7. State 5 already depends on inputs 0–5,
state 6 on 0–6, and state 7 on 0–7. A path from input position 0 to
final position 7 therefore remains through the preceding layer.
This permits information transfer but does not guarantee that the
intermediate vector retains everything needed. Two width-3 local
layers without a full layer reach only positions 3–7: each read
extends the region two positions leftward.

For eight positions, a full causal mask has 36 allowed pairs; a local
mask has 21. Two full layers have 72 pairs, while one full plus one
local has 57. These count connections per head; Q/K/V projections,
FFNs, and residual additions remain. They describe the teaching example,
not measured savings in a GPT-3 run.

Alternation retains direct access to distant tokens in full layers
while reducing allowed pairs in local layers. Savings require an
implementation that avoids computing discarded elements. Masking a
dense $T\times T$ matrix after computing it is insufficient.
Fully materializing scores for one 175B full-attention layer at
$T=2048$ in FP16 would require
$96\cdot2048^2\cdot2=805306368$ bytes, or 768 MiB. This is one tensor's
size, not measured peak training memory.

### Space for demonstrations and the answer

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt3-2026-10-22/context-window-frame-229.png|Prompt tokens and the generated continuation on the right occupy positions in one sequence.]]

*Jay Alammar, [How GPT3 Works — context window](https://jalammar.github.io/how-gpt3-works-visualizations-animations/).
Complete frame 229 of the [original animation](https://jalammar.github.io/images/gpt3/05-gpt3-generate-output-context-window.gif),
without cropping or redrawing,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Input and continuation occupy one sequence. Words are drawn as tokens
for clarity; actual BPE can split a word into several pieces.*

Suppose an instruction takes 80 tokens, each demonstration plus separator
takes 36, and the new question takes 50. Reserve 128 for the answer.
The 2048-token window then fits

$$
K_{\max}=\left\lfloor
\frac{2048-80-50-128}{36}\right\rfloor=49
$$

demonstrations. The complete sequence uses 2022 tokens; a fiftieth
demonstration would make 2058. These are assumed lengths, not a
measurement of the `Relation:` prompt. Long documents and answers
leave less room for examples.

Demonstrations also increase inference cost. With ordinary MHA, a
full 175B KV cache for 2048 positions in FP16 would require
$2\cdot96\cdot2048\cdot12288\cdot2$ bytes, or 9 GiB per request.
This includes all layers' keys and values, excluding weights and
temporary tensors. It assumes the entire history is retained at
every layer; local layers may retain fewer positions. Storing
175 billion parameters at two bytes each alone needs roughly
350 GB. Prompting avoids task-specific training, but every request
still executes a large model.

<a id="the-scaling-experiment"></a>

## Eight GPT-3 model sizes

The eight GPT-3 configurations span from 125 million to 175 billion parameters, growing from
12 to 96 layers in depth and from 768 to 12,288 in width. All eight models share a
2,048-token context window.

<details id="gpt3-training-configurations">
<summary>Dimensions and training settings for all eight models</summary>

| Model | Parameters | Layers | $d_{\rm model}$ | Heads | $d_{\rm head}$ | Batch size, tokens | Peak learning rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-3 Small | 125M | 12 | 768 | 12 | 64 | 0.5M | $6.0\times10^{-4}$ |
| GPT-3 Medium | 350M | 24 | 1024 | 16 | 64 | 0.5M | $3.0\times10^{-4}$ |
| GPT-3 Large | 760M | 24 | 1536 | 16 | 96 | 0.5M | $2.5\times10^{-4}$ |
| GPT-3 XL | 1.3B | 24 | 2048 | 24 | 128 | 1M | $2.0\times10^{-4}$ |
| GPT-3 2.7B | 2.7B | 32 | 2560 | 32 | 80 | 1M | $1.6\times10^{-4}$ |
| GPT-3 6.7B | 6.7B | 32 | 4096 | 32 | 128 | 2M | $1.2\times10^{-4}$ |
| GPT-3 13B | 13.0B | 40 | 5140 | 40 | 128 | 2M | $1.0\times10^{-4}$ |
| GPT-3 175B | 175.0B | 96 | 12288 | 96 | 128 | 3.2M | $0.6\times10^{-4}$ |

</details>

Data: Brown et al., [Table 2.1, page 8](https://arxiv.org/pdf/2005.14165v4#page=8).
Batches are measured in tokens; learning rates are peak values. Published entries are retained, including XL's
24 heads and 13B's width 5140; the inconsistencies are discussed below.

All eight models train on 300 billion tokens. Larger configurations
use larger batches and lower peak learning rates. For 125M, these
are 0.5 million tokens and $6\cdot10^{-4}$; for 175B, 3.2 million
and $6\cdot10^{-5}$. Depth, width, and GPU computation distribution
also change. This compares coordinated configurations at different
scales, not an isolated depth-versus-width effect at fixed budget.

Some published entries cannot be reconstructed from the usual identity
$d_{\rm model}=h d_{\rm head}$: 1.3B lists 2048, 24, and 128; 13B lists
5140, 40, and 128. They should be treated as reported values, not
silently corrected when transcribed. Full training code and GPT-3
weights are not released in the
[publication repository](https://github.com/openai/gpt-3/tree/d7a9bb505df6f630f9bab3b30c889e52f22eb9ea).
The detailed shapes above use the internally consistent 175B row.

Appendix B specifies Adam with $\beta_1=0.9$, $\beta_2=0.95$,
$\epsilon=10^{-8}$, global gradient-norm clipping at 1.0, and weight
decay 0.1. Learning rate warms up linearly over 375 million tokens,
then follows cosine decay to 10% of its maximum by 260 billion tokens;
remaining training uses that rate. Batch size grows from 32,000 tokens
to its final size over the first 4–12 billion tokens depending on
configuration. Converting the entire schedule into steps by dividing
by the final batch is therefore inaccurate.

Training uses V100s with matrix operations split across GPUs and
layers split across GPUs. In current terminology, these are widthwise
and depthwise forms of model parallelism. The paper does not publish
a concrete TP/PP topology for every configuration.

<a id="data-and-sampling"></a>

## The pre-training corpus mixture

Raw Common Crawl contains copies, boilerplate, and documents unlike
the desired training text. The authors filter it, remove near duplicates,
and mix it with selected corpora. Table 2.2 distinguishes available
source size, mixture weight, and actual epochs.

| Source | Tokens, billions | Weight | Epochs |
|---|---:|---:|---:|
| filtered Common Crawl | 410 | 60% | 0.44 |
| WebText2 | 19 | 22% | 2.9 |
| Books1 | 12 | 8% | 1.9 |
| Books2 | 55 | 8% | 0.43 |
| English Wikipedia | 3 | 3% | 3.4 |

The caption defines weight as the fraction of sampled examples.
Rounded percentages sum to 101%; they are not an exact sampler
configuration. Epoch counts are reported from the table, not
recomputed from rounded weights. WebText2, Books1, and Wikipedia
repeat; Common Crawl and Books2 receive less than one complete pass.
Uniformly shuffling all source text would produce a different mixture.

### Quality filtering and near duplicates

Appendix A takes positive classifier examples from curated WebText,
Wikipedia, and books, and negatives from raw Common Crawl.
Logistic regression uses HashingTF features. Its score measures
similarity to curated corpora, not the truth of each document's claims.

A document with score $s$ is retained if a draw from
`np.random.pareto(9)` exceeds $1-s$. Retention probability is
$(2-s)^{-9}$: 1 at $s=1$, approximately 0.424 at $s=0.9$, and
$1/512$ at $s=0$. Stochastic selection keeps some low-scoring documents
rather than imposing one hard threshold, retaining some diversity
outside the positive-example distribution.

MinHashLSH with ten hashes then finds near duplicates within and
across corpora; WebText is additionally removed from Common Crawl.
Appendix A reports an average dataset-size reduction of 10%.
Corpus deduplication and test-overlap removal solve different problems:
one reduces repeated text, the other prevents training on test answers.

### Document packing

Training uses length-2048 sequences. Short documents are packed together
with an end-of-text token between them. In `a b EOT c d`, token
`c` can still attend to `a`, `b`, and `EOT`: the authors do not
apply document-boundary block-diagonal masks. EOT signals a boundary
but does not itself block attention across it. Within each source,
examples are drawn without replacement until the end of a pass;
the source may then be reused
([Appendix B](https://arxiv.org/pdf/2005.14165v4#page=43)).

<a id="mechanics-of-a-few-shot-prompt"></a>

## Which positions can read the demonstrations

In the two-shot prefix, both demonstrations are to the left of the
cat example. The positions in each layer can be computed in parallel. A causal mask lets the last position read accessible
states to its left, but an earlier example cannot read the new
question on its right. The vocabulary readout at position 71 scores
the first answer token. After appending 39793, position 72 computes
its own Q, K, and V, attends to the permitted keys and values in the
prefix, and produces the scores used for `ment`.

The same procedure can label a review. The instruction below names two
allowed labels, and the completed pairs illustrate their format.
This is a teaching prompt, not a recorded GPT-3 generation.

~~~text
Classify the review. Answer only: positive sentiment or negative sentiment.
Review: The acting was wonderful and I enjoyed every minute.
Label: positive sentiment
Review: The story was dull and the dialogue was painful.
Label: negative sentiment
Review: The beautiful scenery could not rescue the boring plot.
Label:
~~~

The final line ends at `Label:`. Below, both full labels are scored
from vocabulary logits, as in the `Relation:` example. This needs no
separate classifier.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt3-2026-10-22/tokens-through-stack-frame-385.png|Input positions go vertically through the stack. Okay becomes input for the next step, which produces human.]]

*Jay Alammar, [How GPT3 Works — input and response through the layer stack](https://jalammar.github.io/how-gpt3-works-visualizations-animations/).
Complete frame 385 of the [original animation](https://jalammar.github.io/images/gpt3/08-gpt3-tokens-transformer-blocks.gif),
without cropping or relabeling,
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Columns show positions processed through every block. The output after
the last input token specifies `Okay`; reading `Okay` produces
`human`. Each word is schematically treated as one token. This is
an explanatory figure, not a recorded experiment with GPT-3 weights.*

### Reusing demonstrations

Suppose instruction and demonstrations occupy positions 0–79, and
the new question occupies 80–99. Position 35's first-layer state
depends only on inputs 0–35. At the next layer, it again reads only
positions through 35, now processed by the previous layer. No layer
therefore receives information from the new question at this position.
The answer may depend on demonstrations, but demonstration states
are not recomputed in light of the answer.

If several questions begin with the same 80 tokens, their K/V can be
computed once and reused as a shared prefix. Each question then gets
its own states at positions 80 onward. Memory for question A cannot
be substituted for question B: after the common prefix, inputs differ.
Changing a label, separator, demonstration order, or position indices
also changes the corresponding states. What is reused is computation
of an identical prefix, not a model-training result. This follows
from GPT-2's causal mask; it is not a claim about a particular GPT-3 service.

Without reuse, 100 requests with an 80-token common prefix and 20-token
questions process 10,000 input positions. A common cache reduces new
positions to 80 + 100 × 20 = 2080. Speedup is not automatically the
ratio of these counts: every question still reads allowed K/V, and
runtime depends on attention implementation, batching, and data transfer.
The prefix still occupies 80 of each request's 2048 context positions.

<a id="what-changes-in-attention-when-weights-stay-fixed"></a>

### How the input changes one head's output

The projection matrices $W_Q,W_K,W_V$ stay fixed. Adding examples can
change the states being projected, so queries, keys, and values can
change. Even with identical attention weights, different values give
a different output.

A small numerical example separates this input dependence from GPT-3's
sentiment-classification quality. Let one head's already projected
query and keys be $q=(1,0)$, $k_1=(\sqrt2\ln3,0)$, and $k_2=(0,2)$.
Division by $\sqrt2$ gives scores $(\ln3,0)$ and weights $(0.75,0.25)$.
With $v_1=1$, $v_2=-1$, the output is $0.5$. Swapping values in response
to new input would change it to $-0.5$.

<details id="gpt3-attention-code">
<summary>PyTorch calculation of weights and outputs</summary>

~~~python
import math
import torch

q = torch.tensor([1., 0.], dtype=torch.float64)
keys = torch.tensor([[2**0.5 * math.log(3), 0.],
                     [0., 2.]], dtype=torch.float64)
scores = keys @ q / 2**0.5
weights = scores.softmax(dim=0)
values_a = torch.tensor([1., -1.], dtype=torch.float64)
values_b = values_a.flip(0)
print(weights.tolist())
print((weights @ values_a).item(), (weights @ values_b).item())
# approximately [0.75, 0.25], then 0.5 and -0.5
~~~

</details>

This checks the attention formula, not a trained in-context-learning
model. Keys and values are set by hand. It shows where input can change
a result without a gradient step. Useful representations of reviews
and labels must already have been learned; their quality is tested
on new task examples.

<a id="generating-a-label-versus-scoring-supplied-candidates"></a>

### Extracting scores for a complete label

With few permitted answers, one can score each complete label instead
of generating arbitrary text. Its tokens are forced in sequence and
their conditional log-probabilities summed. This uses teacher forcing
without weight updates.

Suppose a toy tokenizer splits labels into `[positive, sentiment]`
and `[negative, sentiment]`. First-token probabilities are $0.6$
and $0.4$; probabilities of `sentiment` after them are $0.3$ and
$0.8$. The first token favors positive. Complete probabilities are
$0.6\cdot0.3=0.18$ and $0.4\cdot0.8=0.32$, favoring negative.
Their logs are $-1.7148$ and $-1.1394$.

The code reconstructs that calculation from artificial vocabulary
logits. The logits at position $i$ predict position $i+1$.
Candidates have equal length and no padding; the four-ID vocabulary
is not GPT-3's actual vocabulary.

<details id="gpt3-label-code">
<summary>Code for extracting answer probabilities</summary>

~~~python
import torch

# ID: 0 = end of prompt, 1 = positive, 2 = negative, 3 = sentiment
ids = torch.tensor([[0, 1, 3], [0, 2, 3]])
probs = torch.tensor([
    [[0., .6, .4, 0.], [.7, 0., 0., .3], [1., 0., 0., 0.]],
    [[0., .6, .4, 0.], [.2, 0., 0., .8], [1., 0., 0., 0.]],
], dtype=torch.float64)
logits = probs.log()

def completion_logprob(logits, ids, prompt_length):
    # The first answer token uses the final prompt position.
    logp = logits[:, :-1].log_softmax(dim=-1)
    target = ids[:, 1:]
    token_logp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    answer_logp = token_logp[:, prompt_length - 1:]
    return answer_logp.sum(dim=-1), answer_logp.mean(dim=-1)

total, mean = completion_logprob(logits, ids, prompt_length=1)
print(total.tolist())                 # [-1.714798..., -1.139434...]
print(total.exp().tolist())           # [0.18, 0.32]
print(total.softmax(dim=0).tolist())  # [0.36, 0.64]
~~~

</details>

The last line renormalizes only the two selected candidates.
$0.64$ is neither the original probability among all possible texts
nor measured classifier reliability on data. A real model requires
checking tokenization, leading spaces, answer start, and padding.
If scoring includes a terminating newline, its probability also counts.
The same terminator may have different conditional probabilities
after different labels.

<a id="gpt3-candidate-scores"></a>

### How the paper compares different answer lengths

The sum $s_{\rm sum}=\sum_t\log P(y_t\mid D,q,y_{<t})$ scores the
whole string. For most multiple-choice tasks, GPT-3 normalizes by
token count: $s_{\rm mean}=s_{\rm sum}/|y|$. Maximizing mean log-probability
is equivalent to maximizing the geometric mean of conditional
probabilities. Dividing the string probability itself by length is
a different criterion.

For example, a one-token answer with probability $0.4$ beats a two-token
answer with probability $0.3$ under full-string scoring. Length
normalization instead compares $0.4$ with $\sqrt{0.3}\approx0.548$,
reversing the ranking. The scoring choice changes results even when
model and prompt are identical.

For ARC, OpenBookQA, and RACE, the authors apply another correction:

$$
s_{\rm ratio}(y)=\log P(y\mid D,q)-\log P(y\mid a_0),
$$

Here $a_0$ is a generic answer prefix such as `Answer: `.
This reduces the advantage of strings frequently continued even
without the question. If conditional answer probabilities are $0.4$
and $0.3$, and their background probabilities are $0.5$ and $0.05$,
ratios are $0.8$ and $6$, favoring the second answer. Ratios need not
sum to one; this is a ranking rule, not a new probability of the
correct class. Application conditions are given in
[§2.4](https://arxiv.org/pdf/2005.14165v4#page=10).

<a id="gpt3-surface-form-competition"></a>

### When wording changes the winning answer

In [Holtzman et al.'s CommonsenseQA example](https://arxiv.org/pdf/2104.08315v9#page=1),
a person chooses `Whirlpool bath` from four options. A language model
can also continue with `Bathtub`, which is missing from the list.
Probability assigned to that string does not count toward
`Whirlpool bath`. The authors call this *surface form competition*.
Dividing by token count changes the penalty for length; it does
not pool different phrasings of the same answer.

In the COPA example about a bar, the full prefix $x$ ends in
`because`. For the background prefix $a_0$, the authors keep only
`because`. The model still has to produce a cause, but it no longer
knows that the bar closed. They score each answer twice, with the
full and background prefixes. The difference of logs above is
the log of the ratio, which Holtzman et al. call *domain-conditional
PMI*. With the illustrative probabilities above, adding the event
makes the first answer less likely ($0.8$ times its background
probability) and the second six times as likely. A tiny denominator
can also boost a rare answer, so choose the background for the task
and test the rule on held-out examples.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt3-surface-form-2026-11-13/holtzman-figure3.png|Left: the same prefix about the bar and two different endings. Right: the prefixes change but the scored ending about the bar closing is the same.]]

*Ari Holtzman, Peter West, Vered Shwartz, Yejin Choi, and Luke Zettlemoyer,
[Surface Form Competition, Figure 3, §5](https://arxiv.org/pdf/2104.08315v9#page=8),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Complete original figure, not redrawn.*

On the left, the model scores two different endings after one prefix:
`it was crowded.` and `it was 3 AM.` On the right, the authors put
the cause first and replace `because` with `so`. The model scores
the same ending, `the bar closed.`, after two prefixes:
`It was crowded so` and `It was 3 AM so`. The wording and length
of the scored string on the right are now fixed. Both evaluations
are ordinary forward passes of the causal decoder. The event moves
to the end; the model never reads from right to left.

The row below the dotted line tests another wording. In the original
setup, changing the time from 3:00 to 3:30 lowers the answer's log
probability from about $-16$ to $-20$. With the order reversed, both
causes give the same effect a log probability of about $-12$.
These are scores for one example in §5.2, not accuracy figures.
Reversing the clauses can change how natural the sentence sounds,
so the authors do not present it as a general transformation for every task.

In [Table 1](https://arxiv.org/pdf/2104.08315v9#page=6), the authors
compare scoring rules on the same GPT‑3 175B weights with no demonstrations.
On COPA, full-string probability scores 85.2%, the mean per token
scores 82.8%, and the background correction scores 89.2%. On HellaSwag,
the mean scores 77.2% and the correction drops to 53.5%. These are
Holtzman et al.'s results, not Brown et al.'s.
[[05 Источники/Papers/Holtzman et al. — Surface Form Competition.md|Experimental setup and sources]].

<span id="ключевые-результаты-без-упрощения"></span>

<a id="results-task-format-and-metric"></a>

## Results on NLP tasks

For each test example, demonstrations are randomly sampled from the
task's training split. Exceptions are specified: LAMBADA and StoryCloze
use development examples; original Winograd uses its single available
set. When separate dev and test splits exist, $K$ is tuned on dev and
then fixed for test. Test labels must not guide that choice.

Prompt format can change what the scored continuation means.
[Stanford CS324, Capabilities](https://stanford-cs324.github.io/winter2022/lectures/capabilities/)
separates task definition, reduction to language modeling, and results.
LAMBADA asks for a missing word; Story Cloze and HellaSwag supply
candidate endings. For free-form answers, Section 2.4 describes
beam search of width 4 with length penalty 0.6; metrics depend on
the task: F1, BLEU, or exact match.

<a id="lambada-gpt3-fill-blank"></a>

### LAMBADA: specifying exactly one answer

LAMBADA asks for a paragraph's final word. Simply truncating before
that word also assigns probability to continuations that leave the
sentence open. In the [[en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/05 GPT-2 — zero-shot through language#gpt2-gpt3-lambada|GPT-2 experiment]],
a stop-word filter excluded some such continuations. In the GPT-3
few-shot format, the prompt first gives passages with blanks and
completed answers, then a passage whose blank remains unanswered.

This short example illustrates the format; its words are not from
the test set.

~~~text
Fill in blank:
Mira took a pear from the bowl. The fruit in her hand was a ___. -> pear
Anton left his bicycle outside. In the morning he rode away on his ___. ->
~~~

The intended answer is `bicycle`, not a repetition of the paragraph.
Appendix G.21 shows the actual format; Appendix H specifies $K=15$
for few-shot LAMBADA.

On LAMBADA test, the 175B model is evaluated at $K=0$, $1$, and $15$:

| Metric | 0 | 1 | 15 |
|---|---:|---:|---:|
| accuracy | 76.2% | 72.5% | 86.4% |
| target-word perplexity | 3.00 | 3.35 | 1.92 |

Source: [§3.1.2 and Table 3.2](https://arxiv.org/pdf/2005.14165v4#page=12).
Zero-shot uses a different format from one/few-shot. Differences cannot
therefore be attributed solely to demonstration count under fixed
wording. One example hurts here; fifteen help. The 125M model has
few-shot accuracy 22.0%, versus zero-shot 42.7%. Added text helps only
to the extent that the model can use its format. LAMBADA's pre-training
overlap is examined [[#Benchmark contamination and honest evaluation|separately]].

<a id="gpt-llama-completion-scoring"></a>

### How GPT and LLaMA rank candidate endings

In Story Cloze, a story stops after four sentences. The task is to pick
the fitting ending from two supplied options. In
[the GPT-1 experiment, §3.3](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf#page=4),
each ending is appended to the story and sent through the decoder
separately. The same trained head reads the final special token for
each sequence and gives it one score. The fine-tuned model scored
86.5% on Story Cloze
([Table 3](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf#page=6)).

In [GPT-2's Children's Book Test, §3.2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf#page=5),
the missing word is inside a sentence. The authors use the language
model's output: insert a candidate $v$ after context $x$ and score
both the word and the known suffix $s$:
$P(v,s\mid x)=P(v\mid x)P(s\mid x,v)$. A word with the highest
probability at the blank can lose if it makes the rest of the sentence
less likely. This experiment uses a different dataset; it is not a
GPT-2 result on Story Cloze. The
[[en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/05 GPT-2 — zero-shot through language#Selecting a candidate by text probability|GPT-2 worked example]]
shows how the suffix can reverse the ranking.

GPT-3 returns to Story Cloze with the same kind of language-model
output as GPT-2. It scores the tokens of each ending in context.
Few-shot adds labeled examples before the story, keeping the weights
fixed. [Appendix Figure G.17](https://arxiv.org/html/2005.14165v4#A7.F17)
shows the formatted task. HellaSwag supplies four endings. In
[Zellers et al., Figure 1](https://aclanthology.org/P19-1472.pdf#page=1),
a dog runs away from a woman with a bucket. The correct ending
continues the attempt to bathe it. Distractors keep words about
water and bathing, but describe less plausible next actions.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt-continuation-scoring-2026-11-11/zellers19-figure2-adversarial-filtering.png|Above, a classifier learns to distinguish real and generated endings. Below, arrows replace easily detected generated endings with other candidates.]]

*Rowan Zellers et al., [HellaSwag, Figure 2, p. 4792](https://aclanthology.org/P19-1472.pdf#page=2).
The complete diagram is cropped from the PDF with its labels unchanged,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

The authors first generate a pool of wrong endings for each context.
At each iteration they split the examples into two temporary sets.
The classifier learns to separate real and generated endings on the
upper set. In the lower set, easily recognized fakes are replaced
by harder unused candidates for the same context. The authors repeat
the split and selection, then use human checks to screen out distractors
that are actually plausible. This is how HellaSwag is built, not how
GPT-3 is trained during evaluation
([Zellers et al., §§2 and 4.3](https://aclanthology.org/P19-1472.pdf#page=2)).

Accuracy for GPT-3 175B under three prompt conditions:

| Test | 0 | 1 | Few-shot |
| --- | ---: | ---: | ---: |
| StoryCloze, test | 83.2% | 84.7% | 87.7% ($K=70$) |
| HellaSwag, dev | 78.9% | 78.1% | 79.3% ($K=20$) |

Source: [Brown et al., §§3.1.3–3.1.4, Table 3.2 and Appendix H](https://arxiv.org/html/2005.14165v4#S3.T2).
Going from zero-shot to few-shot gains 4.5 percentage points on
StoryCloze and 0.4 on HellaSwag. On HellaSwag, one demonstration
scores lower than none.

The [first LLaMA, §3 and Table 3](https://arxiv.org/html/2302.13971v1#S3)
also scores the supplied endings. LLaMA's HellaSwag protocol normalizes
by character count; GPT-3's uses token count. Suppose candidates A and B
have total log-probabilities of $-3.6$ and $-4.8$. If they contain two
and four tokens, B wins on mean log-probability per token:
$-1.2>-1.8$. If those same strings contain 12 and 14 characters, A
wins per character: $-0.30>-0.343$. These numbers are illustrative:
the divisor alone can change the choice at fixed log-probabilities.

LLaMA's zero-shot table gives 79.2% for LLaMA-13B, 84.2% for LLaMA-65B, and
78.9% for GPT-3 175B. The last number comes from Brown et al.; Meta
did not rerun GPT-3 under its own settings. Isolating the effect of
[[en/00 Textbook/07 Anatomy of a modern LLM/01 LLaMA as a baseline architecture#gpt-llama-comparison|the architectural changes]]
would require controlling pre-training, the HellaSwag split, the
prompt template, and the scoring rule.

### Question answering without retrieval

In closed-book QA, the model receives a question and answer examples,
but no factual source documents or search tool. Answering a new
question requires pre-training knowledge. `Q: … A: …` pairs establish
answer form without supplying each new question's fact.

A short teaching one-shot example is:

~~~text
Q: What is the capital of Japan?
A: Tokyo
Q: What is the capital of Canada?
A:
~~~

The intended `Ottawa` cannot be extracted from the single Japan
demonstration. That example asks for a short city-name answer; the
model must already have learned the Canadian fact. This is neither
a test-set example nor a measured GPT-3 response.

| Dataset | 0 | 1 | 64 |
|---|---:|---:|---:|
| Natural Questions | 14.6 | 23.0 | 29.9 |
| WebQuestions | 14.4 | 25.3 | 41.5 |
| TriviaQA | 64.3 | 68.0 | 71.2 |

Columns give the number of completed pairs in the prompt. Percentages are from [Table 3.3](https://arxiv.org/pdf/2005.14165v4#page=13).
Appendix H identifies NQs and WebQs as test and TriviaQA as dev;
175B's few-shot 71.2 is also confirmed on the TriviaQA wiki-split test
server. These should not become one “GPT-3 accuracy”: questions and
answer requirements differ.

On TriviaQA, few-shot GPT-3 exceeds the paper's closed-book T5-11B+SSM
comparison of 60.5. On Natural Questions, that T5 reaches 36.6, above
GPT-3's 29.9. Success on one question format does not guarantee transfer
to another. Retrieval-based systems need a separate comparison:
they receive extra information when answering, and their index and
retriever also consume resources.

### Translation: direction and parallel examples

Translation demonstrations pair source sentences with translations;
a new pair stops immediately after the separator. Unlike closed-book
QA, the answer must preserve the input sentence's content rather than
retrieve one fact from parameters.
[CS324, Translation](https://stanford-cs324.github.io/winter2022/lectures/capabilities/#translation)
shows this reduction to text continuation. GPT-3 one-shot uses one
pair; few-shot uses 64.

Keep `The bird sings.` from the
[[en/00 Textbook/06 Encoder Decoder and Encoder-Decoder/05 GPT-2 — zero-shot through language#Translation and answers through prefixes|GPT-2 example]]
and ask for English-to-French translation. With no completed pairs,
the instruction and new sentence make a zero-shot prompt. Put the first
completed pair below before the new sentence for one-shot; include both
for two-shot:

~~~text
Translate from English to French.
The cat sleeps. = Le chat dort.
The dog runs. = Le chien court.
The bird sings. =
~~~

The prefix ends at the last equals sign in all three cases. `L'oiseau chante.`
is the expected continuation, not part of the input or a recorded GPT-3
output. [Brown et al., Figure 2.1](https://arxiv.org/pdf/2005.14165v4#page=7)
shows the same distinction with the paper's own example.

| Direction | 0 | 1 | 64 |
|---|---:|---:|---:|
| En→Fr | 25.2 | 28.3 | 32.6 |
| Fr→En | 21.2 | 33.7 | 39.2 |
| En→De | 24.6 | 26.2 | 29.7 |
| De→En | 27.2 | 30.4 | 40.6 |
| En→Ro | 14.1 | 20.6 | 21.0 |
| Ro→En | 19.9 | 38.6 | 39.5 |

These are BLEU scores from [Table 3.4](https://arxiv.org/pdf/2005.14165v4#page=15):
WMT'14 for French–English, WMT'16 for the other pairs, and
`multi-bleu.perl` with XLM tokenization. Appendix H separately gives
SacreBLEU, so these variants must not be mixed. For example, De→En
40.6 in Table 3.4 and 43.0 in contamination Table C.1 use different
BLEU variants and demonstration seeds.

Into-English few-shot results exceed the listed unsupervised NMT
systems. GPT-3 nevertheless receives parallel pairs at evaluation,
so available supervision differs. From-English results are weaker:
French scores 32.6 versus 39.2 in reverse. The pre-training corpus
is 93% English words, an asymmetry in data. Without a separate
experiment, the difference cannot be assigned solely to BPE.
A reproduction must fix language, dataset, examples, and metric
implementation, not compare an unlabeled “translation quality” number.

### Arithmetic and limits of generalization

Synthetic tasks ask numerical questions and use exact answers,
without partial credit for closeness. The authors generate 2000
examples for each of ten operation types, drawing operands uniformly
from specified ranges. “Two-digit” addition, for example, uses
integers 0–99, not only 10–99.

| GPT-3 175B, accuracy | Zero-shot | One-shot | Few-shot |
|---|---:|---:|---:|
| addition of two numbers in $[0,100)$ | 76.9 | 99.6 | 100.0 |
| addition in $[0,1000)$ | 34.2 | 65.5 | 80.4 |
| addition in $[0,10000)$ | 4.0 | 14.0 | 25.5 |
| multiplication in $[0,100)$ | 19.8 | 27.4 | 29.2 |

Source: [Table 3.9](https://arxiv.org/pdf/2005.14165v4#page=23).
Section 3.9.1's prose gives 80.2 for three-digit addition, while the
table gives 80.4; the table value is retained here. Perfect accuracy
on these short additions does not establish a general error-free
addition algorithm: accuracy falls rapidly with digit count. The
authors observe errors such as missed carries.

For $83+59$, the ordinary algorithm computes $3+9=12$, writes 2 in
the units place, carries 1, then computes $8+5+1=14$, producing 142.
Missing the carry gives 132. A language model generates answer tokens;
its architecture does not define a call to that algorithm. Returning
142 on one input does not establish how the result was obtained.

Searching two textual formats, the authors find 17 of 2000 three-digit
additions and 2 of 2000 subtractions in training data. This limits an
explanation based on verbatim memorization of those found strings,
but does not exclude other formats or related training examples.

### Word transformations and new meanings

Section 3.9.2 reconstructs words after letter permutations or insertion
of irrelevant characters. Removing insertions preserves letter order;
unscrambling an anagram additionally requires choosing a word, which
may not be uniquely specified. Demonstrations place the corrupted word
left of `=` and its reconstruction right of it. The new input stops
after `=`. Demonstrations specify transformation type; word knowledge
helps choose a result.

In teaching example `h.e!a/r t`, removing insertions gives `heart`;
all five letters are already ordered. Permutation `htrae` permits
both `heart` and `earth`, so recovering the original needs another
criterion. These strings illustrate operations, not measured GPT-3 answers.

A cyclic shift preserves circular letter order but changes the start.
Two anagram tasks preserve different clues: A1 keeps first and last
letters; A2 keeps the first two and last two. Other letters shuffle.
Higher A2 accuracy thus concerns a task with more preserved information.

For 10,000 words in each of five tasks,
[Table 3.10](https://arxiv.org/pdf/2005.14165v4#page=23) gives few-shot
accuracies: cyclic shift 37.9%; anagrams A1/A2 15.1%/39.7%; insertion
removal 67.2%; reversed letters 0.44%. Prose and Table C.1 contain
slightly different values for some tasks; they must not silently be
combined into one row. Table C.1 uses a different demonstration seed.
Success at removing insertions does not imply mastery of all
letter operations: reversal is almost unsolved.

There is also a representation mismatch: the model reads BPE tokens,
while the operation concerns letters. A token can contain several
letters, so reversing token order is not reversing the word.
[CS324, Novel tasks](https://stanford-cs324.github.io/winter2022/lectures/capabilities/#novel-tasks)
also discusses defining an invented word and requesting a sentence
using it. This checks use of a meaning in current context, without
separate vocabulary or weight updates.

In Section 3.9.5, a human writes definitions and an example sentence
for the first word; GPT-3 continues subsequent sentences. Thus the
general task already has a demonstration, while each particular new
word is defined once. A few successful continuations show feasibility
but do not provide accuracy on a large independent novel-word sample.

One example defines `screeg` as waving a sword at something. The model
uses `screeghed at each other`, applying the definition in a new
sentence and forming a past tense. The authors call the phrase
plausible but slightly unnatural. This is an observation about one
continuation, not proof of durable word learning.

Grammar correction ([§3.9.6](https://arxiv.org/pdf/2005.14165v4#page=30))
likewise uses input–corrected-string pairs. One example changes
`eated` to `ate`. A house-rental example exposes a limitation:
the model may remove a statement about cheapness while repairing
word order. Grammatical acceptability and preservation of meaning
are different criteria; editing evaluation must check both.

### News generation and human evaluation

News prompts supply a title and subtitle after three completed articles.
These examples encourage a news article instead of, for example,
a discussion of the topic. Section 3.9.4 then evaluates people's
ability to distinguish generated text from human text, not news
factual accuracy.

For short texts, the study uses 25 newser.com titles and subtitles.
Original articles average 215 words; generated articles average 200.
Participants indicate confidence in human or machine authorship,
including a neutral “don't know.” Accuracy is computed for each
participant over non-neutral answers and then averaged. It is not
the fraction of all articles universally accepted as human-written.

The 175B mean is 52%, with a 95% confidence interval of 49–54%
([Table 3.11](https://arxiv.org/pdf/2005.14165v4#page=26)); an intentionally
degraded control generator gives 86%. A separate experiment with
12 longer Reuters articles and continuations averaging 498 words
also gives 52%, but with interval 48–57%
([Table 3.12](https://arxiv.org/pdf/2005.14165v4#page=27)).
These are two samples, not one measurement over all text genres.
The result concerns those participants, lengths, genre, and procedure.
It establishes neither truth of generated news, a universal authorship
test, nor the quality of a modern detector.

<a id="where-scale-did-not-solve-the-task"></a>

### Textual entailment on ANLI

ANLI asks for entailment, contradiction, or neutrality between statements.
[Table C.1](https://arxiv.org/pdf/2005.14165v4#page=45) gives 175B few-shot
test accuracies of 36.8%, 34.0%, and 40.2% for three rounds. This is
a contamination-analysis reevaluation with a different demonstration
seed; Round 3 in Figure 3.9 uses dev and does not replace those rows.
Uniform random choice among three classes gives 33.3%. Smaller models
often remain near that level. LAMBADA success cannot be generalized
to all sentence-comparison and understanding tasks.

The scaling series shows lower language-model error alongside
improvements on several tasks, particularly few-shot. Tasks improve
unevenly. Figure 1.2 shows demonstration-count effects on insertion
removal; Figure 1.3 aggregates 42 accuracy measurements. The aggregate
does not replace separate protocols or tell whether a particular
instruction will work and how many examples it needs.

<a id="gpt3-few-shot-pet"></a>

### 32 examples in the prompt or 32 examples for fine-tuning

In the [[#gpt3-relation-shots|example about the cat]], the completed
labels go into the prompt before the new pair. The same
annotation can be used another way: show the model one pair, compare
its prediction with the label, and update the weights. Schick and
Schütze tested this approach on SuperGLUE with ALBERT and
Pattern-Exploiting Training (PET).

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt3-pet-2026-11-13/schick21-entailment-figure2.png|The premise about falling oil prices is to the right of the blank. The hypothesis about rising prices is to the left. Labels map to Yes and No.]]

*Timo Schick and Hinrich Schütze, [Small Language Models Are Also Few-Shot Learners, Figure 2, p. 2340](https://aclanthology.org/2021.naacl-main.185.pdf#page=2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original diagram.*

In the figure, the hypothesis `Oil prices rise?` is to the left of
the blank and the premise `Oil prices fall back.` is to the right.
ALBERT's bidirectional attention lets the masked position use both
sentences. In GPT‑3's causal decoder, the premise on the right could
not affect the score at the blank; it would have to come before the
answer.

PET assigns a word to each class in advance. In the figure,
`entailment` maps to `Yes` and `not_entailment` to `No`.
Suppose the model assigns `No` probability 0.75 after normalizing
over those two words. On a pair labeled `not_entailment`, the loss
is $-\ln 0.75\approx 0.288$, and the gradient updates the model.
These numbers are illustrative. As in GPT‑2, the pretrained
vocabulary head scores words. Unlike GPT‑3's evaluation, the labeled
pair supplies the target for a gradient step instead of being
prepended to a test item.

The authors train multiple models on different templates. The
models score unlabeled texts; those soft labels are then used to
train a single classifier. iPET also adds pseudo-labeled examples
for later rounds. FewGLUE provides 32 originally labeled examples
and up to 20,000 unlabeled examples per task. For most tasks, GPT‑3
draws 32 demonstrations anew for each test input. The labeled counts
match, but the examples and the available data differ
([Sections 3–4](https://aclanthology.org/2021.naacl-main.185.pdf#page=3)).

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/gpt3-pet-2026-11-13/schick21-superglue-figure1.png|Eight blue GPT-3 points span a logarithmic parameter axis. PET and iPET at 223 million parameters score higher than GPT-3 175B on the SuperGLUE dev average.]]

*Timo Schick and Hinrich Schütze, [Small Language Models Are Also Few-Shot Learners, Figure 1, p. 2339](https://aclanthology.org/2021.naacl-main.185.pdf#page=1),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original plot with both axes and labels.*

The blue line compares eight GPT‑3 sizes in the few-shot setting.
The score dips from 64.3 to 63.6 between 2.7B and 6.7B,
despite rising across the series.
The two separate points at left are ALBERT after fine-tuning, with
223 million parameters. [Table 1](https://aclanthology.org/2021.naacl-main.185.pdf#page=6)
gives SuperGLUE dev averages of 73.2 for GPT‑3 175B, 74.1 for PET,
and 76.8 for iPET. The average ranking holds on test, but on ReCoRD,
GPT‑3 scores 91.1 F1 against 85.9 for both PET variants. The result
compares adaptation methods on these tasks; it does not show that
small models generally perform better. To measure what demonstrations
contribute, compare prompts with the same model.
[Figure 5](https://aclanthology.org/2021.naacl-main.185.pdf#page=8) does this for one and 32 demonstrations:
adding examples lowers performance on some tasks.

<a id="benchmark-contamination-and-honest-evaluation"></a>

## Benchmark overlap with pre-training data

At web scale, test questions, answers, or near copies may already
appear in training. Frozen weights exclude test-time fine-tuning,
not test exposure during pre-training.

Before training, the authors attempt removal of matches of 13
consecutive words, lowercased with punctuation ignored. Matches
and their surrounding 200-character windows are removed; short
remaining fragments are discarded. Very common 13-grams found in
more than ten training documents are ignored as probable boilerplate.
An implementation error leaves some overlaps, particularly in long
documents. Retraining is too expensive.

After training, each benchmark is filtered to a subset without found
matches and reevaluated. This uses $N$ chosen by example length, with
a maximum of 13 and minimum of 8 words for nonsynthetic tasks, not
one fixed 13-gram rule for all datasets. Matching covers the full
available corpus, including text the model might never have sampled.
Methods and limitations appear in
[§4 and Appendix C](https://arxiv.org/pdf/2005.14165v4#page=31).

For LAMBADA, 2944 of 5153 examples remain without found overlap.
Accuracy is 86.0% there and 86.4% on the full set (Table C.1).
The other 2209 overlapping examples have 86.9% accuracy.
The caption specifies a different demonstration seed from the main
results. Similar scores do not prove no memorization effect: filtering
may change difficulty distribution. Winograd has 132 schemas found
in pre-training and is marked with an asterisk; nearly fully overlapping
language-model benchmarks are omitted from reported results.

Text overlap also needs semantic inspection. A reading-comprehension
corpus may contain the source article without its test question and
answer, unlike a complete question–answer pair. Conversely, a paraphrased
test may evade exact $N$-gram matching.

In our own comparisons, prompts should be selected on dev, with test
used only after fixing template, example count, and scoring.
Several prespecified demonstration sets and orders measure prompt
sensitivity separately. Replacing unsuccessful examples after inspecting
test answers already adapts the experiment to test, even without
gradients. This is a requirement for our protocol, not a claim that
the paper evaluated every possible demonstration order.

## Limitations of base GPT-3

Pre-training optimizes corpus-token probability. It does not define
a separate objective to answer truthfully, verify arithmetic, or
follow every user request. A model may continue a discussion of a
question instead of answering briefly. Section 5 notes repetition,
contradiction, and loss of coherence in long text; Section 6 examines
stereotypes and other generative biases.

Few-shot examples can clarify format and change answers but provide
no built-in access to fresh facts. If a fact is absent from learned
regularities and current context, replacing `Q:` with another label
does not create its source. External documents require a retrieval
mechanism; arithmetic may be checked with an executable tool.

Context limits demonstration count and task length. Large parameter
counts increase every experiment's cost. The reported results concern
base GPT-3 from 2020, not automatically a later chat service,
instruction-tuned model, or tool-using system.

<span id="наследие-и-следующий-переход"></span>
<a id="transition-to-t5"></a>
<a id="gpt3-next-models"></a>

<a id="two-paths-after-gpt-3"></a>

## From GPT-3 to the first LLaMA

[[en/00 Textbook/07 Anatomy of a modern LLM/01 LLaMA as a baseline architecture#gpt-llama-comparison|The first LLaMA]]
keeps the same prefix task format and 2,048-position context window, while changing the
forward pass: every layer uses full causal attention, pre-norm uses RMSNorm, RoPE is applied
to queries and keys, and the FFN uses SwiGLU. At roughly 13B parameters, LLaMA trained on 1
trillion tokens compared with 300 billion for GPT-3 and uses a different tokenizer, so
comparing the finished models does not isolate the effect of any single change.

[[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/07 T5 — text-to-text Transformer|T5]]
[first appeared as a preprint in 2019](https://arxiv.org/abs/1910.10683v1), before GPT-3. Its encoder reads the input in both directions, and a separate decoder attends to the encoder states when generating.

Instruction tuning and preference learning are covered later in
post-training. They update weights and can coexist with demonstrations
in the current context.

## Sources and further reading

- [Brown et al., Language Models are Few-Shot Learners, v4](https://arxiv.org/abs/2005.14165v4): §2 architecture and evaluation; §3.1.2 LAMBADA; §§3.2–3.3 closed-book QA and translation; §§3.8–3.9 ANLI, synthetic tasks, qualitative experiments; §§4–5 overlap and limitations. Appendices A–C and G–H give recipe details, formats, and full results.
- [OpenAI publication repository, pinned revision](https://github.com/openai/gpt-3/tree/d7a9bb505df6f630f9bab3b30c889e52f22eb9ea): synthetic tasks, statistics, generation examples, and model card, not GPT-3 training code.
- [Stanford CS324 — Capabilities](https://stanford-cs324.github.io/winter2022/lectures/capabilities/): NLP task definitions and reductions to scoring or generation. This chapter's formulas and numbers follow the primary paper.
- [Min et al., Rethinking the Role of Demonstrations](https://aclanthology.org/2022.emnlp-main.759/), §§2–4 and Figure 2: few-shot inputs and predictions, and tests of the role of labeled examples in GPT-2, GPT-3, and other models.
- [[05 Источники/Papers/Schick and Schütze 2021 — Small Language Models Are Also Few-Shot Learners.md|Schick and Schütze, Small Language Models Are Also Few-Shot Learners]]: PET, iPET, and their comparison with GPT‑3 on SuperGLUE.
- [Jay Alammar — How GPT3 Works](https://jalammar.github.io/how-gpt3-works-visualizations-animations/): original parameter, context, layer, and fine-tuning illustrations, CC BY-NC-SA 4.0. Figures explain mechanisms rather than reproduce measured GPT-3 answers.
- [[02 Areas/ML & DL/Papers/GPT 3.0|Earlier GPT-3 note]]: additional comparisons with each row's protocol identified separately.

**Previous:** [[02 Areas/ML & DL/00 Учебник/06 Encoder, Decoder и Encoder-Decoder/05 GPT-2 — zero-shot через язык|GPT-2]].
**Next:** [[02 Areas/ML & DL/00 Учебник/07 Анатомия современной LLM/01 LLaMA как базовая архитектура|The first LLaMA]].
