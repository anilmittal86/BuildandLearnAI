BUILD AND LEARN AI · PART 5

# Article 5: Attention: How Words Read Each Other for Context

*Build and Learn AI, Part 5. You can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

At the end of [Part 4](../04_positional_encodings/article_4_v1.md), every token carried its meaning vector `E` and its seat tag `PE` inside `X = E + PE`. Yet each word (row) still sat alone in its own seat.

Look at two everyday sentences containing `bank`:

* **Sentence A:** *"Riya paid 500 rupees at bank."* (a bank branch)
* **Sentence B:** *"Riya sat by muddy river bank."* (a riverbank)

Look up `E['bank']` and you get exactly the same vector for `bank` in both sentences (cosine similarity `1.00`). `PE` only says *where* `bank` sits, and here it is the sixth word both times. To tell the two apart, tokens need to read each other. That is what **attention** does.

---

## The WhatsApp Group Chat: Why Context Needs Selective Focus

Imagine opening a busy office WhatsApp group and seeing one short message at the bottom: *"Meet me at the bank."*

On its own, that line is ambiguous. Does your colleague mean the HDFC branch downstairs or the lakefront promenade? To find out, you scroll up and scan the earlier messages.

You don't give every message equal weight. An earlier *"I need to deposit a cheque before 4"* grabs most of it, and tells you that this "bank" is the HDFC branch, not the lakefront.

If the earlier message had been *"Let's walk along the muddy river,"* your focus would swing to the water, and "bank" would mean the riverside.

Attention gives a neural network the same habit. Every token looks at all the tokens, decides which matter right now, and updates its own vector with a weighted mix of them. (It is called self-attention because all these tokens come from the same sentence, not because a word only looks at itself.)

---

## Two Simple Ideas That Fail

* **Average every word equally.** We tried this in Part 3B. Filler like `at` counts as much as a real clue like `rupees`, and every token ends up with the same blurry vector.
* **Look only at immediate neighbours.** In *"Riya took 500 rupees from her bag, crossed the road, and reached the bank,"* the clue sits ten words before `bank`, far outside a narrow window.

So each token must look at **every** token, however far away, and decide how much each one matters.

---

## Four Features, So You Can Check the Math

Think of each word as one row of a small table, like a pandas DataFrame with four columns: `[Money, Water, Action, Person]`. Each number says how strongly the word has that feature.

In a real model these columns are the embedding dimensions: hundreds or thousands of them, learned during training. We use 4 readable ones so you can check every step. We also drop "the" and "a" to keep each sentence at six words, and leave `PE` out of the arithmetic.

**A warning:** these column names are labels we invented to make the arithmetic checkable. In a real model the columns are numbers learned during training. None is labelled Money or Water, and no single column means anything on its own. The meaning lives in the pattern across all of them.

Here is Sentence A:

```text
Token   | [ Money, Water, Action, Person ]
riya    | [  0.1,   0.0,   0.2,    2.0  ]
paid    | [  1.6,   0.0,   1.8,    0.1  ]
500     | [  1.8,   0.0,   0.1,    0.0  ]
rupees  | [  2.0,   0.0,   0.1,    0.0  ]
at      | [  0.1,   0.1,   0.1,    0.1  ]
bank    | [  1.0,   1.0,   0.0,    0.0  ]   <-- identical in Sentence B
```

Sentence B adds these rows:

```text
sat     | [  0.0,   0.2,   1.8,    0.1  ]
by      | [  0.1,   0.1,   0.1,    0.1  ]
muddy   | [  0.0,   1.7,   0.1,    0.0  ]
river   | [  0.0,   2.0,   0.1,    0.0  ]
```

**Shape:** 6 tokens × 4 features. Each row is one token and each column is one feature, so rows and columns are different things. In a real model this table is tokens × `d_model`, for example 6 × 768, and its columns come mostly from the learned embeddings.

Read the table like this: `rupees` has a big Money number and no Water. `river` is the opposite. `bank` has `1.0` in both, half money and half water, so on its own it cannot say which meaning is meant. That is the whole problem, in numbers. Here is where attention takes us:

![One word vector in, two different meanings out](assets/01_one_in_two_out.png)
*Figure 1. The bars are feature values from the table, not similarities. The same `bank` row goes in, and after one attention step it leans Money in Sentence A and Water in Sentence B.*

---

## Step by Step: How `bank` Reads Sentence A

### 1. Score relevance (scaled dot product)

Take the dot product of `bank` with every word, then divide by `√d` (here `√4 = 2`):

```text
score(i, j) = (X[i] · X[j]) / √d

rupees : (1.0×2.0 + 1.0×0.0) / 2 = 1.00
500    : (1.0×1.8 + 1.0×0.0) / 2 = 0.90
paid   : (1.0×1.6 + 1.0×0.0) / 2 = 0.80
at     : (1.0×0.1 + 1.0×0.1) / 2 = 0.10
riya   : (1.0×0.1 + 1.0×0.0) / 2 = 0.05
bank   : (1.0×1.0 + 1.0×1.0) / 2 = 1.00
```

**What `i` and `j` mean:** `i` is the token doing the looking, and `j` is each token it looks at. In this walkthrough `i` is `bank`, and `j` goes through all six tokens in the sentence, including `bank` itself. Repeat this with every token as `i` and you get the full 6 × 6 table.

A dot product multiplies matching columns and adds them up, so it asks: how much do these two words have in common? `bank` and `rupees` both have Money, so the score is high. `bank` and `riya` share almost nothing, so it is low.

Dividing by `√d` stops scores from growing too large in wide models, where training would otherwise stall.

### 2. Turn scores into percentages (`softmax`)

```text
weight(i, j) = exp(score(i, j)) / Σ_k exp(score(i, k))
```

`exp` makes every value positive, and dividing by the total makes the row add up to `100%`. `paid` (`18.1%`), `500` (`20.0%`), and `rupees` (`22.1%`) take `60.2%` of `bank`'s attention. `riya` (`8.6%`) and `at` (`9.0%`) get little. (More on `softmax` in Part 7.)

### 3. Blend the vectors (weighted sum)

```text
new_X[i] = Σ_j weight(i, j) × X[j]
```

**Notation:** `X[j]` is the whole row for token `j`, with all its features. It is not a single feature. One feature of that token is `X[j, k]`, where `k` is the column (for example Money). So `new_X[i]` is the complete new row for token `i`.

Multiply each row by its percentage and add them up. `bank`'s Money rises from `1.00` to `1.33`, and its Water falls from `1.00` to `0.23`.

**The full calculation for `bank`.** The six weights are `0.086`, `0.181`, `0.200`, `0.221`, `0.090`, and `0.221`, in the order `riya, paid, 500, rupees, at, bank`. Each feature of the new `bank` is those six weights multiplied by that feature's column and added up:

```text
Money  = 0.086×0.1 + 0.181×1.6 + 0.200×1.8 + 0.221×2.0 + 0.090×0.1 + 0.221×1.0
       = 0.009 + 0.290 + 0.360 + 0.442 + 0.009 + 0.221 = 1.33
Water  = 0.086×0.0 + 0.181×0.0 + 0.200×0.0 + 0.221×0.0 + 0.090×0.1 + 0.221×1.0
       = 0.000 + 0.000 + 0.000 + 0.000 + 0.009 + 0.221 = 0.23
Action = 0.086×0.2 + 0.181×1.8 + 0.200×0.1 + 0.221×0.1 + 0.090×0.1 + 0.221×0.0
       = 0.017 + 0.326 + 0.020 + 0.022 + 0.009 + 0.000 = 0.39
Person = 0.086×2.0 + 0.181×0.1 + 0.200×0.0 + 0.221×0.0 + 0.090×0.1 + 0.221×0.0
       = 0.172 + 0.018 + 0.000 + 0.000 + 0.009 + 0.000 = 0.20
```

**The same thing for all six words.** Each row of `W` is one word's attention weights (steps 1 and 2), and each row of the result is that word's new vector (`W @ X`):

```text
Weights W (rows add up to 1.0)
         riya   paid   500   rupees   at     bank
riya    0.565  0.107  0.082  0.083  0.084  0.078
paid    0.043  0.551  0.139  0.163  0.036  0.067
500     0.054  0.226  0.248  0.297  0.054  0.120
rupees  0.047  0.227  0.255  0.311  0.047  0.114
at      0.169  0.179  0.165  0.167  0.153  0.166
bank    0.086  0.181  0.200  0.221  0.090  0.221

New X = W @ X   [ Money, Water, Action, Person ]
riya            [  0.63,  0.09,   0.33,   1.15 ]
paid            [  1.53,  0.07,   1.03,   0.15 ]
500             [  1.53,  0.13,   0.48,   0.14 ]
rupees          [  1.57,  0.12,   0.48,   0.12 ]
at              [  1.12,  0.18,   0.40,   0.37 ]
bank            [  1.33,  0.23,   0.39,   0.20 ]
```

Every row is calculated the way `bank` was above: that row of `W` against the columns of `X`. For example, the new `riya` Money value is `0.565×0.1 + 0.107×1.6 + 0.082×1.8 + 0.083×2.0 + 0.084×0.1 + 0.078×1.0 = 0.63`.

![How bank reads riya paid 500 rupees at bank](assets/02_bank_reads_sentence_a.png)
*Figure 2. Left: each word's share of `bank`'s attention (shares add up to `100%`). Right: the blend changes `bank`'s feature values, the same kind of numbers as in the table.*

---

## Every Word Reads Every Word at Once

A Transformer runs those three steps for all six words together, in one matrix formula:

```text
Attention(X) = softmax((X @ X.T) / √d) @ X
```

This one line is all three steps together. Read it from the inside out: `(X @ X.T) / √d` is step 1 (scores), `softmax(...)` is step 2 (percentages), and the final `@ X` is step 3 (blend).

It is the formula from the papers, and it is what the code at the end of this article computes.

The shapes: `X` is (6 tokens × 4 features) and `X.T` is (4 features × 6 tokens). Multiplying them gives a (6 tokens × 6 tokens) table. This is the only place where rows and columns are both tokens: row *i*, column *j* says how much token *i* looks at token *j*.

If you know pandas: this is a weighted average, like `np.average(values, weights=w)`. The only difference is that the weights `w` are computed from similarity instead of being fixed.

Each row of that table is one word asking for context, and each row adds up to `100%`. The `bank` row is the one we traced. Here it is for both sentences.

![Same word, different neighbours: where bank looks](assets/03_where_bank_looks.png)
*Figure 3. The same word looks at different neighbours in each sentence. Coloured bars mark the clue words.*

The Colab notebook draws every row of the full 6 × 6 table as a heatmap, so you can see all six words doing this at once.

---

## Core Self-Attention in NumPy

```python
import numpy as np  # Load NumPy for matrix multiplies and math

def softmax(x, axis=-1):  # Turn raw scores into percentages summing to 100%
    shifted = x - np.max(x, axis=axis, keepdims=True)  # keeps exp() safe
    exps = np.exp(shifted)  # bigger score -> bigger positive value
    return exps / np.sum(exps, axis=axis, keepdims=True)  # rows sum to 1

def self_attention(X):  # Update every word by reading its neighbours
    d = X.shape[1]  # 4 features in our demo
    scores = (X @ X.T) / np.sqrt(d)  # step 1: score every pair
    weights = softmax(scores, axis=-1)  # step 2: percentages
    out = weights @ X  # step 3: blend
    return scores, weights, out  # return scores, weights, updated vectors
```

Subtracting each row's maximum does not change the percentages. It only stops `np.exp` from overflowing.

---

## Build and Learn: Run Attention in Colab (15 Minutes or Less)

No GPU is needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/05_attention/05_attention.ipynb)**

Run the cells from top to bottom with Shift + Enter:

1. **Setup (collapsed):** hides the plotting code.
2. **Four features:** confirm `bank` starts identical in both sentences.
3. **Run `self_attention(X)`:** watch the similarity between the two `bank` vectors drop from `1.000` to `0.441`.
4. **Inspect:** print the scores and weights, then draw the figures (including the full 6 × 6 heatmap).
5. **Try it yourself:** run *"riya paid 500 near river bank"* and watch the tug-of-war (Money `0.89`, Water `0.67`).

---

## The Simple Takeaway

* **Static vectors miss context.** `E['bank']` is identical for a branch and a riverbank.
* **Attention is three steps.** Score every pair, turn each row into percentages, and take a weighted blend.
* **It happens in parallel.** One matrix pass updates every token.

## What's Still Broken?

Our version works, but it has three weaknesses:

* **One row does every job.** The same row of `X` is used to ask for clues, to describe what the word contains, and to be blended into other words. A word can't search for one thing while offering another.
* **Words favour themselves.** In Sentence A, `bank` gives `22%` of its attention to itself, because a word always matches itself well. In Sentence B it is `25%`.
* **Nothing can be learned.** There are no trainable weights, so training can't improve the scores.

In **Part 6**, we split each token into three learned roles, **Query, Key, and Value**, so a word can search for one thing while advertising another.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 6):** Q, K, and V — How splitting every token into Query, Key, and Value lets words ask sharper questions and share cleaner answers.
