BUILD AND LEARN AI · PART 5

# Article 5: Attention (How Words Read Each Other for Context)

*Part 5 of Build and Learn AI: you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

At the end of [Part 4](../04_positional_encodings/article_4_v1.md), every token carried its meaning vector `E` and its seat tag `PE` inside `X = E + PE`. Yet each row still sat alone in its own seat.

Look at two everyday sentences containing `bank`:

* **Sentence A:** `"Riya paid 500 rupees at bank."` *(a bank branch)*
* **Sentence B:** `"Riya sat by muddy river bank."` *(a riverbank)*

Look up `E['bank']` and you get the exact same row of numbers in both sentences. `PE` only says where `bank` sits, and here it is the sixth word both times. To tell the two apart, tokens need to read each other. That is what attention does.

![Same Static Vector for "bank" In — Two Different Meanings Out](assets/01_same_bank_problem.png)
*Caption: The same static `bank` goes in (`Money 1.00`, `Water 1.00`). After one attention step, Sentence A tilts to Money (`1.33`) and Sentence B to Water (`1.13`).*

---

## The WhatsApp Group Chat: Why Context Needs Selective Focus

Imagine opening a busy office WhatsApp group and seeing one short message at the bottom: `"Meet me at the bank."`

On its own, that line is ambiguous. Does your colleague mean the HDFC branch downstairs or the lakefront promenade? To find out, you scroll up and scan the earlier messages.

You don't give every message equal weight. An earlier `"I need to deposit a cheque before 4"` grabs most of it, and tells you that this `"bank"` is the HDFC branch, not the lakefront.

If the earlier message had been `"Let's walk along the muddy river"`, your focus would swing to the water, and `"bank"` would mean the riverside.

Attention gives a neural network the same habit. Every token looks at all the tokens, decides which matter right now, and updates its own vector with a weighted mix of them.

---

## Two Simple Ideas That Fail

* **Average every word equally.** We tried this in Part 3B. Filler like `at` counts as much as a real clue like `rupees`, and every token ends up with the same blurry vector.
* **Look only at immediate neighbours.** In `"Riya took 500 rupees from her bag, crossed the road, and reached the bank"`, the clue sits ten words before `bank`, far outside a narrow window.

So each token must look at every token, however far away, and decide how much each one matters.

---

## Four Features, So You Can Check the Math

Real models use hundreds or thousands of columns per word. We use 4 readable ones: `[Money, Water, Action, Person]`. We also drop `"the"` and `"a"` to keep each sentence at six words, and leave `PE` out of the arithmetic.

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

Sentence B keeps `riya` and `bank`, and uses these four rows instead:

```text
sat     | [  0.0,   0.2,   1.8,    0.1  ]
by      | [  0.1,   0.1,   0.1,    0.1  ]
muddy   | [  0.0,   1.7,   0.1,    0.0  ]
river   | [  0.0,   2.0,   0.1,    0.0  ]
```

---

## Step by Step: How `bank` Reads Sentence A

### 1. Score Relevance (Scaled Dot Product)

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

Shared strong features push the score up. Dividing by `√d` stops scores from growing too large in wide models, where training would otherwise stall.

### 2. Turn Scores Into Percentages (`softmax`)

```text
weight(i, j) = exp(score(i, j)) / Σ_k exp(score(i, k))
```

`exp` makes every value positive, and dividing by the total makes the row add up to `100%`. `paid` (`18.1%`), `500` (`20.0%`), and `rupees` (`22.1%`) take `60.2%` of `bank`'s attention. `riya` (`8.6%`) and `at` (`9.0%`) get little. (More on `softmax` in Part 7.)

### 3. Blend the Vectors (Weighted Sum)

```text
new_X[i] = Σ_j weight(i, j) × X[j]
```

Multiply each row by its percentage and add them up. `bank`'s `Money` rises from `1.00` to `1.33`, and its `Water` falls from `1.00` to `0.23`.

![Inside Attention for "bank" in "riya paid 500 rupees at bank"](assets/02_attention_3_steps.png)
*Caption: The three steps for `bank`: raw scores, percentages, then the blended vector (teal) against the static one (grey).*

---

## Every Word Reads Every Word at Once

A Transformer runs those three steps for all six words together, in one matrix formula:

```text
Attention(X) = softmax((X @ X.T) / √d) @ X
```

In the grids below, each row is a word asking for context and adds up to `100%`. Look at the red-boxed `bank` row in each.

![Every Word Reads Every Other Word in Parallel (Each Row Sums to 100%)](assets/03_full_attention_matrix.png)
*Caption: Sentence A's `bank` leans on `paid`, `500`, and `rupees`; Sentence B's on `muddy` and `river`. Filler words (`at`, `by`) spread their attention almost evenly.*

Same starting row, two results. Cosine similarity between Sentence A's `bank` and Sentence B's `bank` falls from `1.00` to `0.44`.

![One Attention Step Turns One Static Row Into Two Distinct Meanings](assets/04_before_vs_after_similarity.png)
*Caption: `bank` before (grey) and after, in Sentence A (teal) and Sentence B (blue). Real LLMs stack many such layers.*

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

Run the cells from top to bottom with **Shift + Enter**:

* **Setup (collapsed):** hides the plotting code.
* **Four features:** confirm `bank` starts identical in both sentences.
* **Run `self_attention(X)`:** watch the similarity between the two `bank` vectors drop from `1.000` to `0.441`.
* **Inspect:** print the scores and weights, then draw the four figures.
* **Try it yourself:** run `"riya paid 500 near river bank"` and watch the tug-of-war (`Money 0.89`, `Water 0.67`).

---

## The Simple Takeaway

* **Static vectors miss context.** `E['bank']` is identical for a branch and a riverbank.
* **Attention is three steps.** Score every pair, turn each row into percentages, and take a weighted blend.
* **It happens in parallel.** One matrix pass updates every token.

> **What's Still Broken?**
> Every word uses the same vector `X` to ask for clues, to advertise what it holds, and to pass on its meaning. So `bank` spends `22%` to `25%` of its attention on itself, raw scores stay symmetric, and nothing here can be trained. In **Part 6**, we split each token into three learned roles (`Query`, `Key`, and `Value`) so a word can search for one thing while advertising another.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 6):** Q, K, and V — How splitting every token into Query, Key, and Value lets words ask sharper questions and share cleaner answers.
