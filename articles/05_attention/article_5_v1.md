BUILD AND LEARN AI · PART 5

# Article 5: Attention: How Words Read Each Other for Context

*Build and Learn AI, Part 5. You can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

At the end of [Part 4](../04_positional_encodings/article_4_v1.md), every token carried its meaning vector `E` and its seat tag `PE` inside `X = E + PE`. Yet each row still sat alone in its own seat.

Look at two everyday sentences containing `bank`:

* **Sentence A:** *"Riya paid 500 rupees at bank."* (a bank branch)
* **Sentence B:** *"Riya sat by muddy river bank."* (a riverbank)

Look up `E['bank']` and you get exactly the same vector for both (the two `bank` vectors have cosine similarity `1.00`). `PE` only says *where* `bank` sits, and here it is the sixth word both times. To tell the two apart, tokens need to read each other. That is what **attention** does.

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

Real models use hundreds or thousands of columns that they learn on their own. We use 4 readable ones so you can check every step. We also drop "the" and "a" to keep each sentence at six words, and leave `PE` out of the arithmetic.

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

![Same static bank row goes in, leaning Money in Sentence A and Water in Sentence B after attention](assets/01_same_bank_problem.png)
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

Multiply each row by its percentage and add them up. `bank`'s Money rises from `1.00` to `1.33`, and its Water falls from `1.00` to `0.23`.

![Left: bank's share of attention across Sentence A. Right: bank's feature values before and after blending](assets/02_bank_weights_and_blend.png)
*Figure 2. Left: each word's share of `bank`'s attention (shares add up to `100%`). Right: the blend changes `bank`'s feature values, the same kind of numbers as in the table.*

---

## Every Word Reads Every Word at Once

A Transformer runs those three steps for all six words together, in one matrix formula:

```text
Attention(X) = softmax((X @ X.T) / √d) @ X
```

The shapes: `X` is (6 tokens × 4 features) and `X.T` is (4 features × 6 tokens). Multiplying them gives a (6 tokens × 6 tokens) table. This is the only place where rows and columns are both tokens: row *i*, column *j* says how much token *i* looks at token *j*.

If you know pandas or sklearn: this is a weighted average, like `np.average(values, weights=w)`. The only difference is that the weights `w` are computed from similarity instead of being fixed.

Each row of that table is one word asking for context, and each row adds up to `100%`. The `bank` row is the one we traced. Here it is for both sentences.

![Two bar charts of where bank looks in Sentence A versus Sentence B](assets/03_bank_attention_bars.png)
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

> **What's Still Broken?**
> Every word uses the same vector `X` to ask for clues, to advertise what it holds, and to pass on its meaning. So `bank` spends `22%` to `25%` of its attention on itself, raw scores stay symmetric, and nothing here can be trained. In **Part 6**, we split each token into three learned roles (**Query, Key, and Value**) so a word can search for one thing while advertising another.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 6):** Q, K, and V — How splitting every token into Query, Key, and Value lets words ask sharper questions and share cleaner answers.
