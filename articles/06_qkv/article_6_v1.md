BUILD AND LEARN AI · PART 6

# Article 6: Q, K, and V: Why Attention Splits Every Word Into Three Roles

*Build and Learn AI, Part 6. You can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

At the end of [Part 5](../05_attention/article_5_v1.md), our simple self-attention worked on `bank`, but it hit three walls:

* **One row did every job.** The same row of `X` asked for clues, advertised what it held, and got blended into other words.
* **Words favoured themselves.** In Sentence A, `paid` gave **`55%`** of its attention to itself and only **`4%`** to `riya` (the person who actually paid!).
* **Nothing could be learned.** There were zero trainable weights to improve the scores.

To fix all three, Transformers split every word row into three separate vectors: **Query (`Q`)**, **Key (`K`)**, and **Value (`V`)**.

---

## The NoBroker Analogy: Search Filter, Listing Title, and Flat Details

Think about house-hunting on **NoBroker** or **MagicBricks**. Three completely different pieces of text are involved:

* **Query (`Q`) — your search filter:** *"2 BHK under ₹30k near Metro."* This is what you are **looking for**.
* **Key (`K`) — the listing headline:** *"2 BHK, ₹28k, Indiranagar."* This is the short tag a flat **advertises** so your filter can match it.
* **Value (`V`) — the full flat details:** Floor plan, sunlight, landlord rules, photos, and gym. This is what you **actually read and use** once you click the match.

If NoBroker forced your search filter, the headline, and the full flat details to be the exact same string (`X`), search would break. You want to **match** using `Q` and `K`, then **collect** the useful content from `V`.

Attention does the exact same thing for every word in a sentence:

* **`Q` (Query):** What clue am I searching for right now?
* **`K` (Key):** What tag do I advertise so other words can find me?
* **`V` (Value):** If another word pays attention to me, what clean information do I hand over?

---

## Two Shortcuts That Fail

* **Reuse `X` for everything (Part 5).** Because `paid` matches itself best, it puts **`55%`** of its attention on `paid` and misses `riya` (**`4%`**). Also, `X @ X.T` is always symmetric, so `paid → riya` and `riya → paid` are stuck at the exact same score (`0.36`).
* **Split `Q` and `K`, but drop `V`.** Suppose a word boosts its `K` tag loudly so searchers can find it (like `riya` shouting *"I AM A PERSON!"*). If you blend `K` into the output, that inflated tag leaks into the final meaning too.

Keeping **all three** (`Q`, `K`, and `V`) lets matching stay sharp without distorting the final meaning.

---

## Same Table `X`, Plus Three Tiny Role Matrices

We reuse the exact same Sentence A table `X` from Part 5: `"riya paid 500 rupees at bank"` (`6 tokens × 4 features`, where the column labels are invented for readability — real models learn unlabelled dimensions):

```text
Token   | [ Money, Water, Action, Person ]
riya    | [  0.1,   0.0,   0.2,    2.0  ]
paid    | [  1.6,   0.0,   1.8,    0.1  ]
500     | [  1.8,   0.0,   0.1,    0.0  ]
rupees  | [  2.0,   0.0,   0.1,    0.0  ]
at      | [  0.1,   0.1,   0.1,    0.1  ]
bank    | [  1.0,   1.0,   0.0,    0.0  ]
```

To build `Q`, `K`, and `V`, we multiply `X` by three small trainable matrices: **`W_Q`**, **`W_K`**, and **`W_V`**. Each has shape **`4 × 3`**, turning 4 input features into 3 role columns (`[Money, Water, Person]`).

**A warning:** in a real model, `W_Q`, `W_K`, and `W_V` start random and are learned during training (for example, projecting `768` columns down to `d_k = 64`). Here we pick simple `0`, `1`, and `2` weights so you can trace every multiply in your head:

```text
W_Q (what to search for)     W_K (tag to advertise)       W_V (clean info to pass)
         M  W  P                      M  W  P                      M  W  P
Money  [ 1, 0, 0 ]           Money  [ 1, 0, 0 ]           Money  [ 1, 0, 0 ]
Water  [ 0, 1, 0 ]           Water  [ 0, 1, 0 ]           Water  [ 0, 1, 0 ]
Action [ 0, 0, 1 ]           Action [ 0, 0, 0 ]           Action [ 0, 0, 0 ]
Person [ 0, 0, 0 ]           Person [ 0, 0, 2 ]           Person [ 0, 0, 1 ]
```

Look at just two rows to see the whole idea:

* **`Action` row in `W_Q` is `[0, 0, 1]`:** verbs like `paid` now **ask for a Person** (*"who paid?"*).
* **`Person` row is `2` in `W_K`, but `1` in `W_V`:** `riya` advertises a **loud Person tag** so `paid` can spot her, yet hands over her **normal-scale** Person value (`2.0`, not `4.0`).

Multiply `X` (`6 × 4`) by each matrix (`4 × 3`) to get `Q`, `K`, and `V` (all `6 × 3`):

```text
Q = X @ W_Q                  K = X @ W_K                  V = X @ W_V
         [ M,   W,   P ]              [ M,   W,   P ]              [ M,   W,   P ]
riya     [ 0.1, 0.0, 0.2 ]   riya     [ 0.1, 0.0, 4.0 ]   riya     [ 0.1, 0.0, 2.0 ]
paid     [ 1.6, 0.0, 1.8 ]   paid     [ 1.6, 0.0, 0.2 ]   paid     [ 1.6, 0.0, 0.1 ]
500      [ 1.8, 0.0, 0.1 ]   500      [ 1.8, 0.0, 0.0 ]   500      [ 1.8, 0.0, 0.0 ]
rupees   [ 2.0, 0.0, 0.1 ]   rupees   [ 2.0, 0.0, 0.0 ]   rupees   [ 2.0, 0.0, 0.0 ]
at       [ 0.1, 0.1, 0.1 ]   at       [ 0.1, 0.1, 0.2 ]   at       [ 0.1, 0.1, 0.1 ]
bank     [ 1.0, 1.0, 0.0 ]   bank     [ 1.0, 1.0, 0.0 ]   bank     [ 1.0, 1.0, 0.0 ]
```

Watch the single row for **`paid`** split into three distinct jobs below:

![One word row paid splits into three separate roles: Q, K, and V](assets/01_one_word_three_roles.png)
*Figure 1. Same input row `X["paid"]`, multiplied by `W_Q`, `W_K`, and `W_V`. Its Query searches for Money and Person, its Key barely advertises Person, and its Value passes clean Money content.*

---

## Step by Step: How `paid` Finds Who Paid (`riya`)

Now run the exact same three attention steps from Part 5, except **`Q` asks**, **`K` answers**, and **`V` gets blended**. Notice the width of `Q` and `K` is **`d_k = 3`**, so we divide by **`√3 ≈ 1.732`** (not `√4`).

### 1. Score every Query against every Key

Take the dot product of `Q["paid"]` (`[1.6, 0.0, 1.8]`) with every row of `K`, then divide by `√3`:

```text
score(i, j) = (Q[i] · K[j]) / √d_k

riya   : (1.6×0.1 + 0.0×0.0 + 1.8×4.0) / √3 = 4.25
rupees : (1.6×2.0 + 0.0×0.0 + 1.8×0.0) / √3 = 1.85
paid   : (1.6×1.6 + 0.0×0.0 + 1.8×0.2) / √3 = 1.69
500    : (1.6×1.8 + 0.0×0.0 + 1.8×0.0) / √3 = 1.66
bank   : (1.6×1.0 + 0.0×1.0 + 1.8×0.0) / √3 = 0.92
at     : (1.6×0.1 + 0.0×0.1 + 1.8×0.2) / √3 = 0.30
```

Look at **`riya`**: her strong Key (`4.0`) matches `paid`'s Query (`1.8`) to produce **`4.25`**, easily beating `paid`'s match with itself (`1.69`).

### 2. Turn scores into percentages (`softmax`)

Passing that row through `softmax` turns those scores into percentages summing to `100%`:

* **`riya`:** **`77.0%`** *(up from `4.3%` in Part 5!)*
* **`paid`:** **`5.9%`** *(down from `55.1%` in Part 5!)*
* **`rupees`:** `7.0%`, **`500`:** `5.8%`, **`bank`:** `2.8%`, **`at`:** `1.5%`

Compare `paid` in Part 5 versus Part 6 directly below:

![Where paid looks in Part 5 versus Part 6 with Q, K, and V](assets/02_paid_before_after_qkv.png)
*Figure 2. Left (Part 5): using one row `X` made `paid` stare at itself (`55%`). Right (Part 6): `Q` and `K` let `paid` ask "who paid?" and put `77%` on `riya`.*

### 3. Blend `V` (NOT `K`!)

Multiply those percentages by **`V`** (`out[1] = Σ_j weight[1, j] × V[j]`):

* **Using `V` (correct):** `new_paid = [0.45, 0.03, 1.55]` (`Money, Water, Person`). `paid` now knows **who paid** (`Person` jumped from `0.10` to `1.55`)!
* **If we had reused `K` instead:** `new_paid = [0.45, 0.03, 3.10]`. `riya`'s amplified search tag (`4.0`) would have doubled the Person value into the output.

---

## Why `Q @ K.T` Breaks the Symmetry Trap

Check the score in both directions between `paid` and `riya`. In Part 5, `X @ X.T` forced both directions to tie at **`0.36`**. With `Q @ K.T`, direction now matters:

![Q and K break the symmetry trap between paid and riya](assets/03_asymmetric_scores.png)
*Figure 3. Left (Part 5): `X @ X.T` is always symmetric, forcing `paid → riya` and `riya → paid` to tie at `0.36`. Right (Part 6): `paid` strongly needs `riya` (`4.25`), while `riya` barely checks `paid` (`0.12`).*

That gives us the famous **Scaled Dot-Product Attention** formula from the 2017 Transformer paper:

```text
Attention(Q, K, V) = softmax((Q @ K.T) / √d_k) @ V
```

Read it from the inside out:

* **Project:** `Q = X @ W_Q`, `K = X @ W_K`, `V = X @ W_V` (all `6 × 3`).
* **Score:** `(Q @ K.T) / √d_k` produces a `(6 × 6)` directional score table (`Q` rows asking, `K` columns answering).
* **Blend:** `softmax(...)` converts each row to `100%`, and `@ V` produces the `(6 × 3)` output.

---

## Core Q, K, and V Attention in NumPy

```python
import numpy as np  # Load NumPy for matrix multiplies and math

def softmax(x, axis=-1):  # Turn scores into percentages summing to 100%
    shifted = x - np.max(x, axis=axis, keepdims=True)  # keeps exp() safe
    exps = np.exp(shifted)  # bigger score -> bigger positive value
    return exps / np.sum(exps, axis=axis, keepdims=True)  # rows sum to 1

def qkv_attention(X, W_Q, W_K, W_V):  # Scaled dot-product attention with Q, K, V
    Q = X @ W_Q  # (6 x 3) what each token searches for
    K = X @ W_K  # (6 x 3) what tag each token advertises
    V = X @ W_V  # (6 x 3) clean info each token passes along
    d_k = K.shape[1]  # Role width (3 here, NOT 4)
    scores = (Q @ K.T) / np.sqrt(d_k)  # Step 1: score every Query vs. Key
    weights = softmax(scores, axis=-1)  # Step 2: percentages summing to 100%
    out = weights @ V  # Step 3: blend Values (not Keys)
    return Q, K, V, scores, weights, out  # Return roles, weights, and output
```

Notice `d_k = K.shape[1]`, which is `3` here (the width of `Q` and `K`), not `X.shape[1]` (`4`).

---

## Build and Learn: Run Q, K, and V in Colab (15 Minutes or Less)

No GPU is needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/06_qkv/06_qkv.ipynb)**

Run the cells from top to bottom with Shift + Enter:

1. **Setup (collapsed):** hides the plotting helpers.
2. **Same `X` + `W_Q`, `W_K`, `W_V`:** define the three tiny `4 × 3` matrices.
3. **Run `qkv_attention`:** see `paid → riya` jump from `4.3%` to `77.0%`, and `paid`'s score become asymmetric (`4.25` vs. `0.12`).
4. **Plot Figures 1–3:** plus a bonus full `6 × 6` heatmap for all six words.
5. **Try it yourself:** change `person_key_boost` from `0` to `4` (`0` collapses `paid → riya` down to `5.3%`, and restores symmetric `0.09` vs. `0.09` scores!).

---

## The Simple Takeaway

* **Three roles beat one vector.** `Q` searches, `K` advertises a matching tag, and `V` carries the clean meaning that gets blended.
* **Direction now matters.** `Q @ K.T` is asymmetric, so `paid` can search for `riya` (`4.25`) without forcing `riya` to stare back (`0.12`).
* **Training learns what to look for.** By adjusting `W_Q`, `W_K`, and `W_V`, the model decides its own matching rules instead of relying on raw word overlap.

## What's Still Broken?

We fixed the single-vector bottleneck, yet **one single attention head** can only chase one question at a time:

* **One `100%` budget forces a trade-off.** In Sentence A, `paid` spent **`77%`** of its budget on `riya` (*who paid?*), leaving only **`6%`** for `500` and **`7%`** for `rupees` (*how much was paid?*).
* **One output vector mixes conflicting clues.** After `paid` pulled in `riya`, its `Money` value collapsed from **`1.60` down to `0.45`**.
* **Real sentences hold several links at once.** A verb often needs its subject (*who?*), its amount (*how much?*), and its place (*where?*) simultaneously.

In **Part 7**, we build **Multi-Head Attention** — running multiple Q, K, and V heads in parallel so `paid` tracks **who paid** (`riya`) and **how much** (`500 rupees`) at the exact same time.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 7):** Multi-Head Attention — How running parallel Q, K, and V heads lets one word track *who*, *how much*, and *where* at the same time.
