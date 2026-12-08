---
title: "Connecting a vision encoder to an LLM"
type: textbook-chapter
status: canonical
locale: en
translation_status: current
canonical_revision: "9ea48ff72d391921a22e4b1927029cc5936b8d974ceb710f85576b4c51beca27"
translation_reviewed: "2026-12-08"
translation_of: "00 Учебник/16 Multimodal Models/64a Connectors и fusion.md"
last_updated: 2026-12-08
last_verified: 2026-12-08
previous: "[[en/00 Textbook/16 Multimodal Models/64 Multimodal models]]"
next:
  - "[[en/00 Textbook/16 Multimodal Models/64b Resolution, tiling, and spatial positions]]"
primary_sources:
  - https://arxiv.org/abs/2304.08485
  - https://arxiv.org/abs/2408.03326
  - https://arxiv.org/abs/2301.12597
  - https://arxiv.org/abs/2204.14198
  - https://arxiv.org/abs/2405.02246v1
  - https://arxiv.org/abs/2511.21631
  - https://cs336.stanford.edu/
  - https://cs231n.stanford.edu/slides/2025/lecture_16.pdf
---

# Connecting a vision encoder to an LLM

In the [[en/00 Textbook/16 Multimodal Models/64 Multimodal models#vlm-crop-evidence|previous chapter]],
the answer cell fell outside the crop. This scan includes it. A
$24\times24$ grid supplies 576 patch vectors. To answer “When are the
backups cleared?”, the decoder needs to connect those text tokens to
the features of the answer cell.

LLaVA puts all 576 vectors in the same sequence as the text.
BLIP-2 first combines the grid into 32 vectors. Flamingo produces
64 and stores them separately for the text to read with cross-attention.
We hold the grid fixed to compare the interfaces. Released models use
different encoders and grid sizes.

## Feature width and sequence length

A vision encoder returns $Z_v\in\mathbb R^{N_v\times d_v}$.
For $d_v=1024$ and language-model width $d_l=4096$, the
image rows cannot go in the same matrix as the text embeddings.
A projection from $[576,1024]$ to $[576,4096]$ changes the
row width and keeps 576 positions. An output of $[32,4096]$
also reduces the number of positions, by combining rows or
dropping some of them.
When the features stay in separate memory, cross-attention can
project its own keys and values without first converting the
memory to input embeddings.

<span id="2-llava-линейная-проекция-и-единая-последовательность"></span>

<span id="llava-projection-into-one-token-stream"></span>

## Visual positions in the LLaVA input

The original LLaVA takes CLIP ViT patch features and learns

$$
\begin{gathered}
H_v=Z_vW,\\
W\in\mathbb R^{d_v\times d_l},
\\
H_v\in\mathbb R^{N_v\times d_l}.
\end{gathered}
$$

The projected vectors have the LLM embedding width and are inserted next to the language instruction. The decoder architecture remains unchanged; visual and text positions interact through causal self-attention.

![[00 Учебник/Assets/Figures/curated/connectors-2026-11-09/llava-figure1-projector.png|Projection W maps image features to visual embeddings H_v. The LLM takes these alongside instruction embeddings H_q.]]

*Haotian Liu et al., [Visual Instruction Tuning v2, Figure 1, PDF p. 4](https://arxiv.org/pdf/2304.08485v2#page=4),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Projection $W$
changes the width of $Z_v$ without removing positions. The light $H_v$
and gray $H_q$ enter the same decoder; green $X_a$ denotes the text response.
The schematic does not give actual token counts.*

The decoder uses the same causal attention and cache as it does for
text, now with additional positions to process during prefill.
The projected vectors are continuous; the LLM learns to use them
when it predicts text tokens.

<span id="a-projector-changes-width-not-sequence-length"></span>

### From a linear projection to an MLP

For a LLaVA-1.5-style example, CLIP ViT-L/14 at $336\times336$
supplies 576 patch vectors of width 1024. A two-layer MLP maps
$[576,1024]$ to $[576,4096]$ for a language backbone of width 4096.
It acts on each row independently, so it does not combine
neighboring patches of the table.

The original LLaVA uses a linear projector. LLaVA-1.5's `mlp2x_gelu`, in the [pinned implementation](https://github.com/haotian-liu/LLaVA/tree/c121f0432da27facab705978f83c4ada465e46fd), computes

$$
H_v=\operatorname{GELU}(Z_vW_1+b_1)W_2+b_2.
$$

For widths 1024 and 4096, the linear layer has 4,198,400 parameters including its bias; the two-layer MLP has 20,979,712. Both return 576 positions. Width conversion and sequence compression are separate operations. Cross-attention is another possibility: its own key/value projections can accept visual features without first making every visual vector an LLM input embedding.

<a id="vlm-projector-prefix"></a>

### Where the image placeholder goes

The input processor replaces the image placeholder with a sequence of visual embeddings. It does not turn the entire image into one vector. Text positions after the placeholder shift accordingly. In this miniature example, two prefix positions, three visual positions, two question positions, and two answer positions form a nine-position sequence:

<details id="connectors-code-projection">
<summary>Projection, positions, and targets</summary>

```python
import numpy as np

visual = np.array([[1., 0.], [0., 1.], [1., 1.]])
W = np.array([[1., 0., 1.], [0., 2., 1.]])
projected = visual @ W
assert np.array_equal(projected, [[1, 0, 1], [0, 2, 1], [1, 2, 2]])

before = np.zeros((2, 3))
question = np.ones((2, 3))
answer = np.full((2, 3), 2.)
sequence = np.concatenate([before, projected, question, answer])
IGNORE = -100
labels = np.array([IGNORE] * 7 + [7, 8])
assert sequence.shape == (9, 3)

predictor_positions = np.flatnonzero(labels[1:] != IGNORE)
assert predictor_positions.tolist() == [6, 7]
causal = np.tril(np.ones((9, 9), dtype=bool))
assert causal[6, 2:5].all()
assert not causal[2, 3]
```

</details>

With zero-based indices, positions 2–4 hold the visual features and
positions 5–6 hold the question. Position 6 can attend to all three
visual positions; its logits predict the first answer token at position 7.
The logits at 7 predict the token at 8. `-100` removes the target at a
visual position without masking its key and value, so the answer loss
can send gradients back to the projector.

Bidirectional ViT attention has already let patches exchange
information. The language decoder uses a different mask: position
2 cannot read position 3, and text before the image cannot read it.
The question comes after the image and can attend to all of it.

With 576 visual positions and 40 text positions including template
tokens, the 616-position prefill produces the distribution for the
first answer token. The cache still has 616 positions when that token
is selected. The next forward pass processes it, grows the cache to
617 positions and predicts the second token. A sequence of 676
positions with all 60 answer tokens describes teacher forcing.

For a hypothetical decoder with 32 layers, 32 KV heads, head dimension 128, and two-byte cache elements, each cached position uses $2\times32\times32\times128\times2=524{,}288$ bytes, or 0.5 MiB. Thus 576, 64, and 32 additional positions use 288, 32, and 16 MiB respectively. These are comparisons under one specified MHA configuration, not measured cache sizes for BLIP-2 or Flamingo. GQA, cache precision, and separate cross-attention memory change the calculation.

<span id="от-llava-к-llava-onevision-что-изменилось-кроме-projector"></span>

### From LLaVA to OneVision

[LLaVA-OneVision](https://arxiv.org/abs/2408.03326) retains the vision-encoder → projector → LLM structure but changes the surrounding system: SigLIP supplies visual features, a two-layer MLP connects them to Qwen2, and the data and visual budgets cover images, multiple images, and video.

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/stanford-cs336-2026/multimodal/llava-onevision.png|Images and video frames pass through SigLIP and a shared two-layer projector. Qwen2 receives the resulting visual features alongside text.]]

*Bo Li et al., [LLaVA-OneVision, Figure 1](https://arxiv.org/abs/2408.03326v1), as used in Stanford CS336. SigLIP encodes the images or frames, the two-layer MLP changes the feature width, and Qwen2 processes the visual and text sequence.*

An improvement over early LLaVA cannot be assigned to the connector alone: resolution, vision features, language backbone, and training data also change. Nor are two projectors interchangeable merely because their matrix shapes agree. A trained connector targets the geometry of particular vision and language checkpoints.

<span id="blip-2-q-former-as-a-learned-bottleneck"></span>

## How Q-Former reads visual features

BLIP-2 freezes the image encoder and the LLM. Its Querying
Transformer, or Q-Former, uses a fixed number of learned queries to
read the image features.

The 32 query embeddings are learned parameters, not a user's question and not 32 selected image patches. Every image starts with the same query parameters; cross-attention makes their outputs image-dependent. Q-Former uses width 768, a shared self-attention module for queries and text, BERT-base initialization, and newly initialized cross-attention inserted every other block.

On the 576-position scan grid, one cross-attention head would
compute a score matrix of shape $[32,576]$. Each query can
include the cell's feature in its weighted sum. After all of
its layers, Q-Former returns 32 query states, not a selection
of 32 patches. The shape does not tell us whether the digit
remains distinguishable in those states.

![[00 Учебник/Assets/Figures/curated/connectors-review-2026-10/blip2-qformer.png|Learned queries read the frozen image encoder's features. Query and text states share attention layers with a mask for each objective.]]

*Li et al., [BLIP-2, Figure 2, left panel](https://proceedings.mlr.press/v202/li23q.html), CC BY 4.0. Learned queries read the frozen image encoder's features; the large LLM is not involved in this first training stage.*

<a id="vlm-qformer-masks"></a>

<span id="three-objectives-three-attention-masks"></span>

### Masks for comparison, matching, and generation

![[00 Учебник/Assets/Figures/curated/connectors-review-2026-10/blip2-attention-masks.png|Three Q-Former masks: separate query and text attention, bidirectional attention for matching, and causal text attention with access to all queries.]]

*BLIP-2, Figure 2, right panel, CC BY 4.0. Rows are querying positions and columns are keys. White cells permit attention; gray cells prohibit it.*

| Link | ITC | ITM | ITG |
|---|---|---|---|
| Query → query | All | All | All |
| Query → text | None | All | None |
| Text → query | None | All | All |
| Text → text | All | All | Causal |

**ITC** encodes queries and text independently. If queries could read the paired caption before contrastive comparison, they could copy the information they were meant to retrieve from the image. The image–text similarity is the maximum similarity between the text's CLS representation and any of the 32 query outputs. It is not similarity with their mean: for queries $(1,0),(0,1)$ and text $(1,0)$, the maximum dot product is 1, whereas the mean query gives 0.5.

**ITM** asks whether image and text match after allowing both directions of interaction. A classifier produces two-class logits for each query; the logits are averaged before softmax. Averaging already normalized probabilities is a different operation. For query logits $(-1,2)$ and $(0,1)$, the mean logits are $(-0.5,1.5)$ and the positive probability is approximately 0.880797; averaging the two positive probabilities instead gives about 0.842.

**ITG** predicts a caption. Queries can see each other and image features but not the caption. Text can attend to all queries and preceding text. This lets caption prediction use the image without letting query outputs leak future answer tokens.

<details id="connectors-code-qformer">
<summary>The three Q-Former masks</summary>

```python
import numpy as np

def qformer_mask(mode, queries=2, texts=3):
    size = queries + texts
    allowed = np.zeros((size, size), dtype=bool)
    allowed[:queries, :queries] = True
    if mode == "ITC":
        allowed[queries:, queries:] = True
    elif mode == "ITM":
        allowed[:] = True
    elif mode == "ITG":
        allowed[queries:, :queries] = True
        allowed[queries:, queries:] = np.tril(np.ones((texts, texts), dtype=bool))
    else:
        raise ValueError("unknown objective")
    return allowed

itg = qformer_mask("ITG")
assert itg.astype(int).tolist() == [
    [1, 1, 0, 0, 0],
    [1, 1, 0, 0, 0],
    [1, 1, 1, 0, 0],
    [1, 1, 1, 1, 0],
    [1, 1, 1, 1, 1],
]
assert not qformer_mask("ITC")[:2, 2:].any()
assert not qformer_mask("ITC")[2:, :2].any()
assert qformer_mask("ITM").all()
queries = np.eye(2)
text_cls = np.array([1., 0.])
assert (queries @ text_cls).max() == 1
matching_logits = np.array([[-1., 2.], [0., 1.]])
mean_logits = matching_logits.mean(axis=0)
matching_prob = np.exp(mean_logits - mean_logits.max())
matching_prob /= matching_prob.sum()
assert np.allclose(mean_logits, [-.5, 1.5])
assert np.isclose(matching_prob[1], .8807970779)
```

</details>

In a batch, padding masks further restrict these links. ITM permits
bidirectional attention to the caption, but padding positions are
still masked.

<a id="vlm-qformer-positives"></a>

### Several captions for one image

In the [[00 Учебник/16 Multimodal Models/64 Мультимодальные модели#vlm-multi-positive|CLIP example]],
two valid captions were known in advance. During BLIP-2's COCO retrieval
fine-tuning, rows with the same `image_id` count as positives.
This is the `forward` branch in [LAVIS, lines 159–187](https://github.com/salesforce/LAVIS/blob/05cb670f47296522e24e7727e366b4a997d28582/lavis/models/blip2_models/blip2_qformer.py#L159-L187),
not the default rule in BLIP-2 pretraining.

Suppose the softmax over three candidates again gives $p=(0.8,0.1,0.1)$.
The first two IDs match, giving the positive weights $(1/2,1/2,0)$.
LAVIS assigns 90% of the target weight to that distribution and
spreads the remaining 10% evenly across the three candidates:

$$
\begin{aligned}
q &= 0.9(1/2,1/2,0)+0.1(1/3,1/3,1/3) \\
  &= (29/60,29/60,1/30).
\end{aligned}
$$

The row loss is $-\sum_j q_j\log p_j$. Its gradient on the second
score is $0.1-29/60\approx-0.3833$. Without IDs, the first caption alone
would be positive and smoothing would give the second a target weight
of $1/30$. The gradient would then be $0.1-1/30\approx+0.0667$.
The same scores give opposite directions for a one-row update.
This loss averages log probabilities using the target weights;
it does not take the log of their sum.

The matching ID also excludes both captions from ITM hard-negative
sampling. The third caption gets a small contrastive target weight
through smoothing but remains negative for ITM.

### Where the 32 vectors enter OPT and Flan-T5

In the second BLIP-2 stage, the training loss comes from the frozen
LLM's predictions. The projection and Q-Former learn from that
loss. The image encoder and language model stay frozen.

![[00 Учебник/Assets/Figures/curated/connectors-review-2026-10/blip2-llm-connection.png|Top: projected queries precede text in OPT. Bottom: projected queries and a text prefix enter Flan-T5's encoder, and the decoder generates the suffix.]]

*BLIP-2, [Figure 3](https://proceedings.mlr.press/v202/li23q.html), CC BY 4.0. OPT receives projected queries as a decoder prefix; Flan-T5 receives them on the encoder side.*

For an LLM of width 4096, projection maps $[32,768]$ to $[32,4096]$. With OPT, these positions precede text in causal decoding. With Flan-T5, visual positions and a caption prefix enter the encoder; the decoder predicts the remaining caption. The latter is not a 32-position visual prefix in the decoder's self-attention cache. Q-Former and its projection train while the image encoder and LLM remain frozen. A fixed 32-position output does not make the vision encoder free: its work and Q-Former's cross-attention still depend on the input grid. Nor does it guarantee preservation of small characters. In the original design, the image queries are not conditioned on the eventual user's instruction.

## Flamingo: a separate visual memory

Flamingo targets interleaved image, video, and text sequences. A Perceiver Resampler maps a variable spatiotemporal grid to a fixed set of latents. Newly inserted gated cross-attention layers let text states query that memory between frozen LM blocks.

In [Flamingo, Figure 3, p. 4](https://arxiv.org/pdf/2204.14198v2#page=4),
the image goes through the vision encoder and Perceiver Resampler.
The text goes through the original language-model layers. The two paths
meet in the new `GATED XATTN-DENSE` blocks. Snowflakes mark the frozen
vision encoder and language layers; the resampler and the new blocks
train from scratch.

A frozen NFNet-F6 supplies spatial features, with temporal
information added for video. The Perceiver Resampler produces
64 latents for the scan. The text prefix can still have 40
positions, counting the image marker and other control tokens.
The latents are held separately. With 100 text positions and 64
latents, one text-to-image attention head scores $100\times64$
pairs. The separate text self-attention still runs on 100 positions.

<span id="resampling-early-fusion-and-deep-fusion"></span>

### How the Perceiver Resampler reduces the grid

The resampler forms 64 output vectors even when the input grid
is longer. Each learned latent reads the grid through attention.

<span id="trace-a-learned-resampler"></span>

#### Keys and values from the grid and the latents

Suppose the encoder returns $Z_v\in\mathbb R^{576\times1024}$ and the interface has a budget of 64 latents. A simplified learned-query attention block computes

$$
\begin{gathered}
A=\operatorname{softmax}\left(\frac{QK(Z_v)^\top}{\sqrt{d_k}}\right),
\\
H=AV(Z_v).
\end{gathered}
$$

$A$ has shape $[64,576]$. Each row of $H$ is a weighted sum of
patch features; it need not correspond to one patch. Flamingo
keeps the resulting states in separate memory. The language
blocks project keys and values from that memory when they read it.

This simplified formula is not the full Flamingo resampler. [Appendix A.1.1 and Figure 5](https://arxiv.org/abs/2204.14198v2) also include the current latents in keys and values:

$$
\begin{gathered}
K_{\rm all}=[K(Z_v);K(R)],\\
V_{\rm all}=[V(Z_v);V(R)].
\end{gathered}
$$

The attention matrix is then $[M,N_v+M]$, but the output still has $M$ positions. Residual connections and a feed-forward block update the latents; the next block reads the visual grid again. This small example uses identity projections and omits normalization and the MLP:

<details id="connectors-code-resampler">
<summary>Resampler keys and values</summary>

```python
import numpy as np

def attention(q, k, v):
    scores = q @ k.T / np.sqrt(q.shape[-1])
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    return weights @ v, weights

visual = np.array([[1., 0.], [0., 1.], [1., 1.], [-1., 0.]])
latents = np.array([[1., 0.], [0., 1.]])
plain, a_plain = attention(latents, visual, visual)
memory = np.concatenate([visual, latents])
update, a_full = attention(latents, memory, memory)
result = latents + update
assert a_plain.shape == (2, 4)
assert a_full.shape == (2, 6)
assert result.shape == (2, 2)
assert np.allclose(a_full.sum(axis=1), 1)
assert not np.allclose(plain, update)
assert np.all(a_full[:, 4:] > 0)
```

</details>

For the first query, unscaled similarities to the four visual vectors are $(1,0,1,-1)$; the two added latents contribute $(1,0)$. All six participate in one softmax. Their weights are approximately $(0.2364,0.1166,0.2364,0.0575,0.2364,0.1166)$, giving $(1.6519,0.4696)$ after the residual addition. This is a calculation for specified vectors, not an output measured on a photograph. After nonlinear blocks, a latent cannot be interpreted as a linear average of pixels. Q-Former shares the use of learned queries but adds a text branch and three pre-LLM training objectives; Flamingo trains its resampler and added cross-attention as part of a generative system.

A single-object photo and a page with a hundred lines can receive
the same 64 output positions. Whether the table digits survive has
to be tested separately from whether the model can describe a photo.

### How visual memory changes text states

The inserted GATED XATTN-DENSE block has two gated branches:

$$
\begin{gathered}
U=Y+\tanh(\alpha_a)\operatorname{CrossAttn}(Y,R),
\\
Y'=U+\tanh(\alpha_f)\operatorname{FFW}(U).
\end{gathered}
$$

Both gates start at exactly zero. The inserted branches initially act as the identity before the frozen LM block. This does not prevent learning: in $Y+\tanh(\alpha)F_\theta(Y,R)$, the initial gradient to $\theta$ is zero, but the gradient to $\alpha$ includes $F_\theta$ because $\tanh'(0)=1$. After the gate changes, gradients reach the branch parameters.

<a id="vlm-pheye-cross-attention"></a>

Pheye, a later architecture, also lets text query a separate set of
visual features. In the right-hand panel, the blue path supplies queries
to `Cross-Attention`; the red path supplies keys and values. The model
adds the attention output to the text state, then adds the FFW output
before passing the result into the frozen `LM Layer`.

![[00 Учебник/Assets/Figures/curated/vlm-connectors-2026-11-13/pheye-dense-cross-attention.png|Pheye derives keys and values from vision and queries from text. Cross-attention and FFW outputs are added to the text state before the frozen language-model layer.]]

*Miguel Carvalho and Bruno Martins, [Efficient Architectures for High Resolution Vision-Language Models, Figure 2](https://arxiv.org/html/2501.02584v1#S2.F2),
[original PNG](https://arxiv.org/html/2501.02584v1/Images/cross-dense.png), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Unmodified figure.*

Pheye has no $\tanh(\alpha)$ multiplier in these branches. Its authors
[initialize both output matrices with small weights](https://arxiv.org/html/2501.02584v1#S2.SS1),
so the initial change to the text state is small. Flamingo's change is
exactly zero at initialization, even if the branch itself produces a
nonzero output.

### Which image can a text token see?

Original Flamingo directly exposes only the most recent preceding image or video, not every preceding image. In “image A — description A — image B — question about B,” the question's cross-attention reads B. Information about A can still reach it through causal text states, because the earlier description already attended to A.

<details id="connectors-code-mask">
<summary>The image mask and gate gradient</summary>

```python
import numpy as np

latest = np.array([-1, 0, 0, 1, 1])
latent_image = np.array([0, 0, 1, 1])
allowed = latest[:, None] == latent_image[None, :]
assert allowed.astype(int).tolist() == [
    [0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0],
    [0, 0, 1, 1], [0, 0, 1, 1],
]
weights = np.zeros((5, 4))
for row in range(5):
    columns = allowed[row]
    if columns.any():
        weights[row, columns] = 1 / columns.sum()
assert np.allclose(weights.sum(axis=1), [0, 1, 1, 1, 1])
assert np.allclose(weights[3], [0, 0, .5, .5])
theta, alpha, target = 2., 0., 1.
value = np.tanh(alpha) * theta
grad_theta = (value - target) * np.tanh(alpha)
grad_alpha = (value - target) * theta * (1 - np.tanh(alpha)**2)
assert grad_theta == 0
assert grad_alpha == -2
```

</details>

Here −1 means that no image precedes the text position. Equal allowed logits are used only to illustrate the mask. Real logits depend on text and image content. An all-masked row needs explicit handling: softmax over only $-\infty$ is not a valid distribution.

Visual latents do not occupy 64 positions in the text self-attention cache, but they still consume memory. Each inserted cross-attention layer may cache projected visual K/V once and reuse them during decoding. That cache has its own layer count, heads, and widths. A decoder-only runtime therefore needs support for the added layers, image masks, and visual memory, even if the attention operations themselves use standard efficient kernels.

<a id="vlm-visual-kv"></a>

### Cache size for the same request

Take 40 text positions, including control tokens, and one image.
In all three cases the text decoder has 32 layers, 32 KV heads,
128 coordinates per head and two bytes per element. One position
uses $2\cdot32\cdot128\cdot2=16\,384$ bytes per layer, with
the first factor of two accounting for keys and values. For separate
visual memory, assume the same widths but only eight cross-attention
layers. These are hypothetical configurations, not released model specs.

| Connector | Self-KV | Cross-KV |
| --- | ---: | ---: |
| 576 input positions | 308 MiB | — |
| 32 Q-Former positions, as with OPT | 36 MiB | — |
| 64 latents in separate memory | 20 MiB | 8 MiB |

The first decoder caches $40+576=616$ positions in each of its 32 layers;
the second caches $40+32=72$. In the third, only the 40 text positions
go through self-attention. Its separate visual K/V takes
$64\cdot8\cdot16\,384$ bytes. Processing the first answer token adds
0.5 MiB to self-KV in all three cases. The separate visual memory does
not grow. The table excludes weights, activations, original vision
features and allocator overhead.

On one decoding step, the visual contribution is 576 attention scores
per head in each of the 32 layers of the first variant, versus 64 in
each of the eight cross-attention layers of the third. This does not
predict a latency ratio: the latter adds projections and layers, and
compression happens before decoding and can discard visual detail.

<a id="vlm-idefics2-prefix"></a>

### Idefics2 puts the 64 vectors in the decoder input

The [Idefics2 architecture](https://arxiv.org/html/2405.02246v1#S2)
also uses a Perceiver Resampler with 64 outputs per image in its
standard configuration. After projection and pooling, those vectors
are inserted into the text sequence. The decoder reads them through
its regular causal self-attention.

![[00 Учебник/Assets/Figures/curated/idefics2-2026-12-08/idefics2-decoder-input.png|Idefics2: projected and pooled visual states are inserted among text embeddings at the LLM input]]

*Hugo Laurençon, Léo Tronchon, Matthieu Cord, Victor Sanh,
[What matters when building vision-language models?, Figure 2](https://arxiv.org/html/2405.02246v1#S2.F2),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Original PNG, unchanged. Green positions come from the image encoder;
red positions carry text. The LLM predicts text on the right.*

Use the [[#vlm-visual-kv|same cache assumptions]]: 40 text positions,
32 layers, and 0.5 MiB for a position across all layers. With 64
visual positions in the input, self-KV uses $104\cdot0.5=52$ MiB.
Separate memory uses 20 MiB of self-KV plus 8 MiB of cross-KV, or
28 MiB in total. This is a calculation with matched widths, not a
memory measurement of Idefics2 or Flamingo.

The Idefics2 authors compared the two arrangements in
[Table 3](https://arxiv.org/html/2405.02246v1#S3.T3).
With both backbones frozen, cross-attention scored 66.7 and the
64-vector input scored 60.3. Adding LoRA to the backbones reversed
the order: 67.3 versus 69.5. These are averages over four tasks;
the cross-attention model had more trainable parameters in that
experiment. The connector comparison depends on how the model is trained.

<a id="vlm-deepstack"></a>

<span id="6-early-fusion-и-deep-fusion"></span>

<span id="deepstack-adds-features-inside-the-decoder"></span>

## DeepStack adds features inside the Qwen3-VL decoder

![[02 Areas/ML & DL/00 Учебник/Assets/Figures/curated/stanford-cs336-2026/multimodal/qwen3-vl.png|The main merger supplies the visual input, while three dedicated mergers send intermediate vision features into the first three language blocks.]]

*Stanford CS336, Lecture 17, illustration based on the [Qwen3-VL Technical Report](https://arxiv.org/abs/2511.21631). The main merger supplies a visual prefix; DeepStack additionally injects intermediate vision features into early LLM layers.*

Qwen3-VL's main merger groups neighboring $2\times2$ patches before
its MLP. Our $24\times24$ grid would give $12\times12=144$ input
positions. Three separate mergers make three feature sets aligned
with the same 144 positions. In the [Transformers v4.57.1 implementation](https://github.com/huggingface/transformers/blob/8cb5963cc22174954e7dca2c0a3320b7dc2f4edc/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L862),
one set is added after each of the first three decoder blocks, at
visual positions only. The prefix stays the same length.

<details id="connectors-code-deepstack">
<summary>Adding DeepStack features</summary>

```python
import numpy as np

hidden = np.arange(15, dtype=float).reshape(5, 3)
visual_mask = np.array([False, True, True, False, False])
features = [
    np.array([[1., 0., 0.], [0., 1., 0.]]),
    np.array([[0., 0., 1.], [1., 0., 0.]]),
    np.array([[0., 1., 0.], [0., 0., 1.]]),
]
before = hidden.copy()
for level in features:
    assert level.shape == hidden[visual_mask].shape
    hidden[visual_mask] += level
assert hidden.shape == (5, 3)
assert np.array_equal(hidden[~visual_mask], before[~visual_mask])
assert np.array_equal(hidden[visual_mask] - before[visual_mask], np.ones((2, 3)))
```

</details>

The addition leaves the text rows unchanged at that point. The next
block can use the updated visual states when it builds its keys and
values. Suppose a text position attends equally to a visual value of
10 and a text value of 1. Its attention update is 5.5. With a visual
value of 12 after an injection, the next block's update is 6.5 at
the same weights. The block that already finished before that injection
cannot see this change. Moving all additions to the input would therefore
change the computation.

“Early fusion” describes where modalities meet, not whether they share a discrete vocabulary. LLaVA supplies continuous vectors that its output head cannot emit as image IDs. Chameleon instead uses discrete image codes in the autoregressive stream. Both can fuse early, but their generation contracts differ.

<span id="which-parameters-should-move"></span>

## Gradients through a frozen LLM

Original LLaVA first trains only the projector with CLIP and Vicuna frozen, then trains the projector and LLM while keeping the vision encoder frozen. BLIP-2 keeps both large backbones frozen during its second stage. Flamingo trains the resampler and inserted GATED XATTN-DENSE blocks. These are distinct training choices, not a universal prescription for all VLMs.

Freezing the LLM removes weight gradients. If the frozen parameters
are left out of the optimizer, they need no optimizer state either.
Training the connector still needs derivatives through the LLM's
downstream computation.

If $h=P_\theta(z)$ and $y=F(h)$, training the projector requires

$$
\frac{\partial\mathcal L}{\partial\theta}
=\frac{\partial h}{\partial\theta}^{\!\top}
\frac{\partial y}{\partial h}^{\!\top}
\frac{\partial\mathcal L}{\partial y}.
$$

The parameters of $F$ need not change, but its derivative with respect to $h$ is still needed. In PyTorch, freezing parameters is therefore different from wrapping the forward pass in `no_grad()`:

<details id="connectors-code-gradient">
<summary>Gradients through a frozen layer</summary>

```python
import torch

projector = torch.nn.Linear(2, 2, bias=False).double()
frozen = torch.nn.Linear(2, 2, bias=False).double()
with torch.no_grad():
    projector.weight.copy_(torch.eye(2, dtype=torch.float64))
    frozen.weight.copy_(torch.diag(torch.tensor([2., 3.], dtype=torch.float64)))
frozen.requires_grad_(False)
x = torch.tensor([[1., 2.]], dtype=torch.float64)
y = frozen(projector(x))
loss = .5 * y.square().sum()
loss.backward()
assert loss.item() == 20
assert frozen.weight.grad is None
assert torch.equal(projector.weight.grad, torch.tensor([[4., 8.], [18., 36.]], dtype=torch.float64))
with torch.no_grad():
    detached = frozen(projector(x))
assert not detached.requires_grad
```

</details>

Putting the frozen module's entire forward inside `no_grad()` would sever the projector's gradient path. Input derivatives and activation storage can remain necessary even when weight gradients and optimizer state are absent.

[VILA, §3.1 and Table 1](https://arxiv.org/abs/2312.07533v2) compares
freezing and updating the LLM during multimodal pretraining in rows (b)
and (c). Both update the LLM during SFT. The zero-shot average across
four tasks is 66.8 for both rows. With four examples in context, the
average is 57.6 when the LLM was frozen during pretraining and 68.8 when
it was updated. These are averages of different metrics (answer
accuracy and caption CIDEr) under that ablation's conditions.
Sections 3.2–3.3 separately examine interleaved data and text-only
instructions. [[en/00 Textbook/16 Multimodal Models/64c Training VLMs — alignment, instruction tuning, and data|The training chapter]]
follows those data choices.

<span id="choosing-a-connector"></span>

## Diagnosing an error on the scan

If the model reports the wrong deadline, look at the input to ViT
first: is the cell still present, and can we distinguish the digits
after resizing? Take two scans that differ only in the digit and
trace the difference from the input to the answer. If their visual
vectors are identical and the text and other inputs are fixed,
the decoder gives both scans the same next-token distribution.

To measure the effect of the connector, keep the vision encoder,
LLM, data, and resolution the same. Then compare digit recognition,
latency, and memory, reporting the visual-token budget for each result.

| Model | Path from a 576-position grid |
| --- | --- |
| LLaVA | 576 positions at the decoder input; the decoder blocks stay unchanged. |
| BLIP-2 | 32 Q-Former outputs at the OPT input or the Flan-T5 encoder input. |
| Flamingo | 64 vectors in separate memory read by the added attention layers. |
| Qwen3-VL | 144 input positions, with aligned features added in the first three blocks. |

Twenty frames at 576 vectors each create 11,520 visual positions before text if no compression is used. Under that workload, a resampler is a substantial cost-control decision, not merely an architectural embellishment. Compare OCR, grounding, spatial relations, TTFT, and KV memory alongside aggregate VQA.

When replacing components, preserve preprocessing, feature-layer selection, grid order, CLS handling, positional representations, and checkpoint versions. Neither a resampler nor an unfrozen LLM can recover an answer removed by the image crop. Comparisons with different token budgets should report those budgets alongside quality, latency, and memory; the count of trainable parameters does not describe all computation through a frozen backbone.

## Sources and next chapter

- Stanford CS231n, [Multimodal Foundation Models](https://cs231n.stanford.edu/slides/2025/lecture_16.pdf), PDF pp. 57–80.
- [LLaVA](https://arxiv.org/abs/2304.08485), [BLIP-2](https://arxiv.org/abs/2301.12597), and [Flamingo](https://arxiv.org/abs/2204.14198).
- [LLaVA-1.5, §3.3](https://arxiv.org/abs/2310.03744v2), [LLaVA-OneVision, §3.1](https://arxiv.org/abs/2408.03326v1), and [Stanford CS336 Lecture 17](https://github.com/stanford-cs336/lectures/blob/8b59b50730766695c2ffedd1a79c50cd09b9eb91/lecture_17.py).
- [BLIP-2, §3.1–3.3](https://proceedings.mlr.press/v202/li23q.html) and its [LAVIS stage-one implementation](https://github.com/salesforce/LAVIS/blob/05cb670f47296522e24e7727e366b4a997d28582/lavis/models/blip2_models/blip2_qformer.py).
- [Flamingo, §2.1–2.3 and Appendix A.1.1–A.1.3](https://arxiv.org/abs/2204.14198v2), [Qwen3-VL, §2–2.2](https://arxiv.org/abs/2511.21631v1), and [VILA, §3.1–3.3](https://arxiv.org/abs/2312.07533v2).
- Laurençon et al., [Idefics2, §2, §3.2–3.3](https://arxiv.org/html/2405.02246v1#S2): a resampler feeding a causal decoder, and comparisons with separate cross-attention.
- Previous: [[en/00 Textbook/16 Multimodal Models/64 Multimodal models|ViT, CLIP, and SigLIP]]. Next: [[en/00 Textbook/16 Multimodal Models/64b Resolution, tiling, and spatial positions|Resolution and spatial positions]].
