BUILD AND LEARN AI · PART 5

# Article 5: Attention (How Every Word Learns From Its Neighbors)

*Part 5 of Build and Learn AI: you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

At the end of [Part 4](../04_positional_encodings/article_4_v1.md), every token finally carried both its meaning vector `E` and its seat tag `PE` inside `X = E + PE`. Yet each row still sat isolated in its own seat.

Look at two everyday sentences containing the word **`bank`**:

* **Sentence A:** `"Riya paid 500 rupees at bank."` *(a bank branch)*
* **Sentence B:** `"Riya sat by muddy river bank."` *(a riverbank)*

In both sentences, looking up **`bank`** in the embedding table `E` pulls the **exact same row of numbers**. Even after adding `PE`, the model only knows *where* `bank` sits, not whether it means a bank branch or a riverbank.

To separate a money bank from a river bank, tokens need a way to read each other. Look below at what happens when **Attention** lets `bank` scan its neighbors:

![Same Static Vector for "bank" In — Two Different Meanings Out](assets/01_same_bank_problem.png)
*Caption: Left: Both sentences start with the exact same static `E['bank']` vector (`Money = 1.00, Water = 1.00`), so `bank` in A and `bank` in B have cosine similarity `1.00`. Middle & Right: After one layer of attention, Sentence A shifts `bank` to Money (`1.33`), while Sentence B shifts it to Water (`1.13`), dropping similarity between the two `bank` vectors to `0.441`.*

---

## The Everyday Intuition: Reading One Word in a WhatsApp Group

Imagine opening a noisy family or office WhatsApp group and seeing a single reply at the bottom: **`"bank"`**. Read on its own, it tells you nothing.

So your eyes scan the messages sitting right above it. If you spot **`"paid"`**, **`"500"`**, and **`"rupees"`**, your brain gives most of its focus to those three clues and barely glances at **`"at"`**.

If instead you spot **`"muddy"`** and **`"river"`**, your focus swings straight to those water words. Then you blend the clues you focused on into your understanding of `"bank"`.

Notice why that beats the simple sentence average we tried in Part 3B. Averaging treats `"at"` and `"rupees"` equally. **Attention** gives higher weight to relevant neighbors and blends their meanings into a context-aware vector.

---

## Setup: Four Readable Features So You Can Check the Math

Real models use `384` to `4,096` columns per word. To make every multiplication easy to check in your head, let's give each word just **4 readable columns**: `[Money, Water, Action, Person]`.

*(We drop `"the"` and `"a"` just to keep both sentences a clean 6-word grid. In a real Transformer, these rows also include seat tags `PE` from Part 4 so word order shapes attention too.)*

Here are the input vectors for **Sentence A** (`"riya paid 500 rupees at bank"`):

```text
Token   | [ Money, Water, Action, Person ]
riya    | [  0.1,   0.0,   0.2,    2.0  ]
paid    | [  1.6,   0.0,   1.8,    0.1  ]
500     | [  1.8,   0.0,   0.1,    0.0  ]
rupees  | [  2.0,   0.0,   0.1,    0.0  ]
at      | [  0.1,   0.1,   0.1,    0.1  ]
bank    | [  1.0,   1.0,   0.0,    0.0  ]   <-- identical in Sentence B!
```

In Sentence B (`"riya sat by muddy river bank"`), `muddy` (`[0.0, 1.7, 0.1, 0.0]`) and `river` (`[0.0, 2.0, 0.1, 0.0]`) carry high `Water`, while **`bank`** enters as the exact same `[1.0, 1.0, 0.0, 0.0]` row.

---

## Step by Step: How `bank` Reads Sentence A

Attention repeats three simple steps for every token. Let's trace **just the `bank` row** in `"riya paid 500 rupees at bank"`.

### 1. Score Relevance (Scaled Dot Product)

First, we need a quick score telling `"bank"` how closely each word matches its current features. We take the dot product between `"bank"` and every word, then divide by `√d` (`√4 = 2` here):

```text
score(i, j) = (X[i] · X[j]) / √d
```

When two words share strong features, the dot product climbs; unrelated words stay near `0`. Dividing by `√d` stops scores from blowing up in wide models (`d = 512` or `4,096`), where huge scores would freeze learning.

Check `"bank"` (`[1.0, 1.0, 0.0, 0.0]`) against Sentence A right in your head:

* **`rupees`:** `(1.0×2.0 + 1.0×0.0) / 2 = 1.00`
* **`500`:** `(1.0×1.8 + 1.0×0.0) / 2 = 0.90`
* **`paid`:** `(1.0×1.6 + 1.0×0.0) / 2 = 0.80`
* **`at`:** `(1.0×0.1 + 1.0×0.1) / 2 = 0.10`
* **`riya`:** `(1.0×0.1 + 1.0×0.0) / 2 = 0.05`
* **`bank` (itself):** `(1.0×1.0 + 1.0×1.0) / 2 = 1.00`

### 2. Turn Scores Into Percentages (`softmax`)

Raw scores like `1.00` and `0.05` are hard to use directly as mixing weights. We pass the row through **`softmax`**, which turns every score into a positive percentage summing to **`100%`**:

```text
weight(i, j) = exp(score(i, j)) / Σ exp(score(i, k))
```

Higher scores claim a bigger share of `"bank"`'s attention budget; lower scores shrink down. On Sentence A, **`paid` (`18.1%`), `500` (`20.0%`), and `rupees` (`22.1%`)** take **`60.2%`** of `"bank"`'s focus, while `riya` (`8.6%`) and `at` (`9.0%`) barely register.

*(We'll inspect `softmax` closely, including numerical stability and temperature, in Part 7.)*

### 3. Blend Neighbor Meanings (Weighted Sum)

Finally, we build the updated vector for `"bank"` by multiplying each word's row by its attention percentage and adding them all up:

```text
new_X[i] = Σ weight(i, j) × X[j]
```

Because `rupees`, `500`, and `paid` hold high `Money` and zero `Water`, the weighted blend pushes **`bank`'s `Money` feature up (`1.00 → 1.33`)** and pulls **`Water` down (`1.00 → 0.23`)**.

Those exact three steps (score, normalize to `100%`, and blend) are plotted side by side below:

![Inside Attention for "bank" in "riya paid 500 rupees at bank"](assets/02_attention_3_steps.png)
*Caption: Panel 1 shows raw scaled dot-product scores for `"bank"`. Panel 2 converts them into percentages summing to `100%`. Panel 3 compares static `"bank"` (gray) against the updated money-leaning vector (teal).*

---

## Every Word Reads Every Other Word at Once

So far we traced only `"bank"`. Inside a real Transformer, Python runs those same three steps for **all 6 words simultaneously** with one clean matrix formula:

```text
Attention(X) = softmax((X @ X.T) / √d) @ X
```

Below are the complete `6 × 6` attention grids for both sentences, where each row is a word asking for context and adds up to **`100%`**. Look at the red-boxed **`bank`** row at the bottom of both grids:

![Every Word Reads Every Other Word in Parallel (Each Row Sums to 100%)](assets/03_full_attention_matrix.png)
*Caption: Each row shows how one word splits its `100%` attention budget across the sentence. Sentence A's `bank` focuses on `paid`, `500`, and `rupees`; Sentence B's `bank` shifts to `muddy` and `river`. Filler words (`at`, `by`) have tiny dot products with everyone, so their rows spread almost evenly.*

Now compare the **same** `bank` row before and after that single attention step across all four features, alongside how far apart the two meanings moved:

![One Attention Step Turns One Static Row Into Two Distinct Meanings](assets/04_before_vs_after_similarity.png)
*Caption: Left: Static `bank` (gray) starts balanced at `1.00` Money and `1.00` Water, then splits sharply in Sentence A (teal) versus Sentence B (blue). Right: Cosine similarity between Sentence A's `bank` and Sentence B's `bank` drops from `1.00` to `0.44` in just one layer (real LLMs stack 12 to 96 layers).*

---

## Core Self-Attention in Plain NumPy

Here is the exact NumPy code driving all four visuals above (zero frameworks hiding the math):

```python
import numpy as np  # Load NumPy for matrix multiplies and math

def softmax(x, axis=-1):  # Turn raw scores into percentages summing to 100%
    shifted = x - np.max(x, axis=axis, keepdims=True)  # Subtract row max to keep exp() safe
    exps = np.exp(shifted)  # Turn scores into positive values (bigger score -> bigger value)
    return exps / np.sum(exps, axis=axis, keepdims=True)  # Divide by row total so weights sum to 1.0

def self_attention(X):  # Update every word row by reading its neighbors
    d = X.shape[1]  # Vector width (4 features in our demo)
    scores = (X @ X.T) / np.sqrt(d)  # Step 1: score every word pair, scaled by sqrt(d)
    weights = softmax(scores, axis=-1)  # Step 2: convert each row into attention % weights
    out = weights @ X  # Step 3: blend neighbor vectors using those % weights
    return scores, weights, out  # Return scores, weights, and context-aware vectors
```

### Why Each Line Matters

* **`x - np.max(x, ...)`:** Subtracting the row maximum never changes the output percentages, yet prevents huge numbers from overflowing `np.exp()`.
* **`(X @ X.T) / np.sqrt(d)`:** Computes every word-to-word dot product in one `(N, N)` table and scales by `√d` so scores stay balanced.
* **`weights @ X`:** Replaces every row in `X` with a custom weighted blend of the words it focused on.

---

## Build & Learn (≤15 Minutes): Run Attention in Colab

Run the complete `bank` split, check every raw score by hand, and explore all 4 visuals in **Google Colab** in under 30 seconds (no GPU or downloads needed).

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/05_attention/05_attention.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1: Setup & Helpers (collapsed):** Hides all plotting code so only the core attention logic stays visible.
* **Step 2: Set Up 4 Readable Features:** Defines `[Money, Water, Action, Person]` and confirms `bank` starts identical in both sentences.
* **Step 3: Run `self_attention(X)`:** Runs the plain NumPy function and plots `bank` splitting (`1.000 → 0.441`).
* **Step 4: Inspect Every Step & `6 × 6` Grids:** Prints raw scores and attention percentages, then renders the 3-step breakdown, both heatmaps, and the similarity drop.
* **Step 5: Try It Yourself:** Mix money and water in one sentence (`"riya paid 500 near river bank"`) to watch a live tug-of-war (`Money = 0.89` vs. `Water = 0.67`).

---

## The Simple Takeaway

* **Static vectors miss context:** `E['bank']` is identical for a bank branch and a riverbank until attention reads neighboring words.
* **Attention is three simple steps:** Score every word pair (`(X @ X.T) / √d`), convert rows into percentages summing to `100%` (`softmax`), and take a weighted blend (`weights @ X`).
* **Context builds in parallel:** One matrix pass updates every token simultaneously, dropping cosine similarity between Sentence A's `bank` and Sentence B's `bank` from `1.00` to `0.44` in a single layer.

> **What's Still Broken?**
> Right now, every word uses the exact same vector `X` to ask what clues it needs, advertise what it holds, and pass along its meaning. That forces `bank` to spend `22%` to `25%` of its attention staring at itself and stops filler words like `at` from learning sharper grammar roles. Next time in **Part 6**, we split each token into three separate learned roles (**Query (`Q`), Key (`K`), and Value (`V`)**) so a word can search for one clue while advertising another.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 6):** Q, K, and V — How splitting every token into Query, Key, and Value lets words ask sharper questions and share cleaner answers.
