BUILD AND LEARN AI · PART 7

# Article 7: Multi-Head Attention: Reading One Sentence From Several Angles

*Build and Learn AI, Part 7. You can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

At the end of [Part 6](../06_qkv/article_6_v1.md), splitting `X` into `Q`, `K`, and `V` fixed the single-vector trap. `paid` stopped staring at itself and finally found **`riya` (`77%`)**.

Yet a single attention head hit a new bottleneck: **one `100%` budget forces a trade-off.**

When `paid` spent **`77%`** of its budget on `riya` (*who paid?*), only **`6%`** remained for `500` and **`7%`** for `rupees` (*how much?*). As a result, `paid`'s `Money` value collapsed from **`1.60` down to `0.45`**.

To capture *who*, *how much*, and *where* at the same time, Transformers run **Multi-Head Attention**.

---

## Two Teammates Checking One Receipt

Imagine forwarding a messy expense message to two teammates on your finance team: *"Riya paid 500 rupees at bank."*

* **Teammate 1** checks only one question: *"WHO paid?"* They underline **`riya`** and note `Person = 1.94`.
* **Teammate 2** checks a different question: *"HOW MUCH money?"* They underline **`500`** and **`rupees`** and note `Money = 1.61`.

Neither teammate steals attention budget from the other. At the end, you paste both short notes side by side and turn them into one neat `4`-column summary line.

That is Multi-Head Attention: several small `Q, K, V` heads running in parallel, each with its own **`100%`** attention budget.

---

## Two Simple Shortcuts That Fail

* **Make one bigger head (`d_k = 4`).** Even with `48` weights (`3 × 4 × 4`), one head still has only one `softmax` row adding up to `100%`. Focusing hard on `riya` still starves `500` and `rupees`.
* **Duplicate the full `4`-column head twice.** That gives two budgets, but doubles Q/K/V weights to `96` (`2 × 3 × 4 × 4`) and doubles compute.

The clever fix is to **split the width across heads**. Two heads of width `d_k = 2` use `2 × 3 × (4 × 2) = 48` Q/K/V weights, the **exact same count** as one `4 × 4` head.

*(Real LLMs do this exact split: GPT-2 splits `768` into `12` heads of `64`; Llama 3 8B splits `4,096` into `32` heads of `128`.)*

---

## Same Table `X`, Split Into Two Specialist Heads

We reuse the exact same Sentence A table `X` from Parts 5 and 6: `"riya paid 500 rupees at bank"` (`6 tokens × 4 features`, where the column labels are invented for readability — real models learn unlabelled dimensions):

```text
Token   | [ Money, Water, Action, Person ]
riya    | [  0.1,   0.0,   0.2,    2.0  ]
paid    | [  1.6,   0.0,   1.8,    0.1  ]
500     | [  1.8,   0.0,   0.1,    0.0  ]
rupees  | [  2.0,   0.0,   0.1,    0.0  ]
at      | [  0.1,   0.1,   0.1,    0.1  ]
bank    | [  1.0,   1.0,   0.0,    0.0  ]
```

Now we create **two tiny heads**, each projecting `4` input columns down to **`d_k = 2`**:

```text
Head 1 ("WHO paid?" -> [Action, Person])
  WQ1: Action asks for Person     ([0, 1])
  WK1: Person shouts tag 2x       ([0, 2])
  WV1: Passes [Action, Person]    (1x scale)

Head 2 ("HOW MUCH?" -> [Money, Water])
  WQ2: Money/Water search matches (1x scale)
  WK2: Money/Water tags           (1x scale)
  WV2: Passes [Money, Water]      (1x scale)
```

**A warning:** in a real Transformer, every head learns its own `W_Q`, `W_K`, `W_V` weights automatically during training (nobody labels Head 1 "WHO?" or Head 2 "HOW MUCH?"). We use simple `0`, `1`, and `2` weights here so you can check every step by hand.

Look at how `paid`'s attention budget opens up once each head gets its own `100%`:

![Where paid looks: one crowded budget vs two specialist heads](assets/01_one_budget_vs_two_heads.png)
*Figure 1. Left (Part 6): one shared budget puts `77%` on `riya`, leaving only `13%` for `500 + rupees`. Middle & Right (Part 7): Head 1 gives `97%` to `riya`, while Head 2 independently gives `60%` to `500 + rupees`.*

---

## Step by Step: Running Both Heads on `paid`

Each head runs the exact same formula from Part 6, except **`√d_k = √2 ≈ 1.414`**:

* **Head 1 (`"WHO?"`):** `Q1["paid"]` (`[0, 1.8]`) matches `K1["riya"]` (`[0, 4.0]`) for a score of **`5.09`**. After `softmax`, `riya` takes **`96.7%`**, giving `O1["paid"] = [Action = 0.21, Person = 1.94]`.
* **Head 2 (`"HOW MUCH?"`):** `Q2["paid"]` (`[1.6, 0]`) matches `rupees` (`2.26`), `500` (`2.04`), and `paid` (`1.81`). After `softmax`, `rupees` (`33.5%`) and `500` (`26.7%`) take **`60.2%`**, giving `O2["paid"] = [Money = 1.61, Water = 0.11]`.

Next, glue both `6 × 2` head outputs side by side (**`Concat`** → shape **`6 × 4`**) and multiply by **`W_O`** (`4 × 4`):

```text
MultiHead(X) = Concat(head_1, head_2) @ W_O
```

Read it from the inside out: run each head separately, stick their outputs side by side so width returns to `d_model = 4`, then let **`W_O`** mix and align the columns.

In our toy demo, `W_O` simply reorders `[Action, Person, Money, Water]` back to the original `[Money, Water, Action, Person]` layout. In real models, `W_O` is learned so heads can blend their findings freely.

Trace the exact numbers and shapes for **`paid`** from start to finish:

![How two heads combine back into one row for paid](assets/02_multi_head_flow.png)
*Figure 2. `X["paid"]` (width `4`) feeds both specialist heads (`d_k = 2` each), concatenates back to width `4`, and passes through `W_O` so the output shape matches the input `(6 × 4)`.*

Compare what **`paid`** actually remembers in Part 6 (1 head) versus Part 7 (2 heads):

![What paid actually remembers after attention](assets/03_paid_output_comparison.png)
*Figure 3. One head (Part 6, grey) kept `Person` strong (`1.55`) but starved `Money` (`0.45`). Two heads (Part 7, teal) keep both `Money` (`1.61`) and `Person` (`1.94`) strong.*

---

## Core Multi-Head Attention in NumPy

```python
import numpy as np  # Load NumPy for matrix multiplies and math

def softmax(x, axis=-1):  # Turn scores into percentages summing to 100%
    shifted = x - np.max(x, axis=axis, keepdims=True)  # keeps exp() safe
    exps = np.exp(shifted)  # bigger score -> bigger positive value
    return exps / np.sum(exps, axis=axis, keepdims=True)  # rows sum to 1

def one_head(X, W_Q, W_K, W_V):  # Exact Q, K, V attention from Part 6
    Q, K, V = X @ W_Q, X @ W_K, X @ W_V  # Project X into Q, K, V (6 x d_k)
    scores = (Q @ K.T) / np.sqrt(K.shape[1])  # Scale by sqrt(d_k), here sqrt(2)
    weights = softmax(scores, axis=-1)  # Each row sums to 100%
    return scores, weights, weights @ V  # Scores, weights, and head output

def multi_head(X, heads, W_O):  # Run all heads, glue outputs, mix with W_O
    results = [one_head(X, wq, wk, wv) for wq, wk, wv in heads]  # Parallel heads
    concat = np.concatenate([r[2] for r in results], axis=-1)  # (6, 2)+(6, 2)->(6, 4)
    return results, concat, concat @ W_O  # Return heads, concat, final (6, 4)
```

Notice `concat @ W_O` keeps the exact `(6 × 4)` shape of `X`, so Transformer layers can stack one right on top of another.

---

## Build and Learn: Run Multi-Head Attention in Colab (15 Minutes or Less)

No GPU is needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/07_multi_head_attention/07_multi_head_attention.ipynb)**

Run the cells from top to bottom with Shift + Enter:

1. **Setup (collapsed):** hides the plotting helpers.
2. **Same `X` + 2 tiny heads:** define `WQ1..WV2` (`4 × 2`) and `W_O` (`4 × 4`); confirm total Q/K/V weights equal `48`.
3. **Run `multi_head`:** compare Part 6 (`Money 0.45, Person 1.55`) vs. Part 7 (`Money 1.61, Person 1.94`).
4. **Plot Figures 1–3:** plus a bonus dual `6 × 6` heatmap for both heads side by side.
5. **Try it yourself:** switch `watch_word` to `"bank"` or `"rupees"` to see how both heads read each word (`bank` shifts Money from `1.00` to `1.40` in Head 2!).

---

## The Simple Takeaway

* **One head forces one trade-off.** A single `100%` budget lets `paid` find `riya` or `500 rupees`, not both.
* **Split the width, keep the weight count.** Two heads of width `2` use the exact same `48` Q/K/V parameters as one head of width `4`.
* **Concatenate and mix with `W_O`.** Gluing heads back together restores the exact `(tokens × d_model)` shape so layers can stack cleanly.

## What's Still Broken?

Look closely at the two attention charts for **`paid`** above:

* **`paid` is peeking into the future.** To understand itself, `paid` reads `500`, `rupees`, and `bank`, words that sit *after* it in the sentence.
* **That breaks text generation.** Reading a finished sentence (like BERT) allows peeking ahead, yet generating the next word one token at a time (like GPT or Claude) cannot see words that haven't been written yet.
* **During training, peeking lets the model cheat.** If position `2` can see position `3`, predicting the next token becomes trivial copying instead of real language learning.

In **Part 8**, we add **Causal Masking** — blocking future tokens so every word can only look at itself and what came before it.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 8):** Causal Masking — How Transformers stop future words from leaking into the past during text generation.
