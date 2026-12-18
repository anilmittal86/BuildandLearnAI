BUILD AND LEARN AI · PART 3B

# Article 3B: How Embedding Models Learn Coordinates From Scratch

*Part 3B of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

In [Part 3A](../03a_using_embeddings/article_3a.md), we saw a ready-made embedding model (`MiniLM`) rank *"Riya paid 500 rupees at the bank."* cleanly above a tricky sentence about a river bank. Once you see that work in practice, an obvious engineering question comes up: where do all those word coordinates actually come from?

Nobody types numbers for hundreds of thousands of words into an office spreadsheet by hand. Even if you tried, manual lists wouldn't survive new slang, domain jargon, or subtle phrasing. Instead, the model learns its own lookup table by playing millions of rounds of tug-of-war on real text pairs.

---

## The Big Idea: A Tug-of-War on Random Numbers

Imagine starting with a blank table where every word gets random coordinates. At Step 0, the layout is pure noise: `money` might sit right next to `banana`, while `river` sits beside `rupees`.

Now apply two simple rules over and over across millions of examples:

* **Pull matches closer:** Words that belong in the same context (`paid`, `rupees`, and `money`) get nudged closer together.
* **Push mismatches apart:** Unrelated words (`paid` and `banana`) get nudged farther away from each other.

Watch 8 words move from random starting spots into distinct clusters in 35 steps:

![How Embedding Models Learn: The Tug-of-War](assets/01_embedding_training_live_v1.gif)
*Caption: All 8 words start at random coordinates (Step 0). Over 35 steps, matching words pull together while unrelated ones drift apart, leaving `bank` anchored between `money` and `river`.*

Nobody ever wrote a rule saying `"rupees are a form of money."` Those neighborhoods emerged purely from repeated pull and push updates.

---

## Step 1: Preparing the Training Examples

Before training starts, we need examples that tell the model which texts belong together and which don't. We don't feed it grammar rules or dictionaries; we organize real text into three standard training formats:

![Preparing the Data: Three Training Formats](assets/02_training_data_formats_v1.png)
*Caption: The three standard formats used to train embedding models: matching pairs `(q, d+)`, triplets with a hard negative `(q, d+, d-)`, and scored pairs `(s1, s2, y)`.*

* **Pairs `(q, d+)`:** A query `q` and its matching document `d+`. This is the standard format used at web scale.
* **Triplets `(q, d+, d-)`:** A query `q`, its true match `d+`, and a tricky lookalike trap `d-`.
* **Scored Pairs `(s1, s2, y)`:** Two sentences paired with a target similarity score `y` between `0.0` and `1.0` to teach finer degrees of closeness.

In practice, triplets are where retrieval quality jumps most. Teaching a model to separate Riya's bank payment from *"Hot masala chai"* is too easy; even an untrained model separates completely unrelated words quickly.

To force the model to pay attention to context, we feed it a **hard negative** (`d-`), such as *"Muddy river bank"*. Because `d-` shares the keyword `bank` with the query, simple keyword overlap fails, and the model has to adjust its weights based on the surrounding words.

---

## Step 2: From Token Table `E` to Sentence Vectors

A question that confuses many engineers at first is: if the model only stores one row of numbers per token (word or subword), how do we train it on full sentences?

A model can never store a lookup table of sentences because there are infinite possible sentences. Instead, it stores a single trainable lookup table `E` for tokens. Whenever a sentence arrives during training, the model builds a vector for that sentence on the fly from its tokens, checks the error, and sends the update straight back into the rows of `E`.

Here is that four-step loop on a small example.

### 1. Turn Tokens Into One Sentence Vector (Lookup and Mean Pooling)

Since sentences aren't stored in memory, we build a sentence vector temporarily by looking up each token's row in table `E` and averaging the columns. Suppose `E` currently holds these 2-number rows:

```text
Row 0 ("riya"):   [ 0.2,  0.8]
Row 1 ("paid"):   [ 0.4, -0.2]
Row 2 ("rupees"): [ 0.6,  0.0]
```

For the 3-token phrase *"Riya paid rupees"*, **Mean Pooling** computes:

```text
v_sentence = (1 / T) * (v_token_1 + v_token_2 + ... + v_token_T)

Column 1: (0.2 + 0.4 + 0.6) / 3 = 0.4
Column 2: (0.8 - 0.2 + 0.0) / 3 = 0.2
Sentence vector = [0.4, 0.2]
```

Dividing by `T` (the token count) keeps short and long sentences on the same numeric scale, rather than letting a 20-word sentence grow larger than a 3-word sentence just from summing more rows. Notice that `[0.4, 0.2]` isn't stored anywhere; it only exists for this forward pass.

*(Production note: Full Transformer embedding models like BGE or OpenAI's pass token vectors through self-attention layers before averaging, so `bank` absorbs context from `rupees` or `river` before the final pooling step.)*

### 2. Score Closeness Between Sentences (Dot Product)

Next, we run that exact lookup-and-average on all three parts of our triplet:

* **Query `q`:** `"riya spending"`
* **True match `p` (`d+`):** `"riya paid rupees bank"`
* **Hard negative trap `n` (`d-`):** `"muddy river bank"`

To measure whether `q` aligns better with `p` or `n`, we multiply matching coordinates and sum them up (dot product, or cosine similarity when vectors are scaled to length `1`):

```text
sim(q, p) = q · p        sim(q, n) = q · n
```

When two sentence vectors point in the same direction, their matching coordinates share signs and `sim` becomes positive and large. When they point in opposite directions, `sim` turns negative, and values near `0` mean unrelated.

### 3. Measure How Fooled the Model Is (Contrastive Loss)

Raw similarity scores can range across any positive or negative numbers, so we need a single penalty score telling us how badly the river-bank trap fooled the model. We convert both scores into probabilities using Softmax (scaled by a temperature knob `τ`, usually `0.05` to `0.2`) and take the negative log:

```text
L = -log( exp(sim(q, p) / τ) / [ exp(sim(q, p) / τ) + exp(sim(q, n) / τ) ] )
```

Here `τ` controls how harshly close traps get punished: smaller `τ` sharpens small differences between `sim(q, p)` and `sim(q, n)`. When `p` scores much higher than `n`, the fraction inside `log` approaches `1.0` and loss `L` drops near `0`; when the trap `n` scores higher, the fraction shrinks and `L` spikes.

*(In real training batches, say 32 `(q, p)` pairs at once, the other 31 documents in the batch also serve as free negative traps in the denominator.)*

### 4. Send Updates Back Into Token Table `E` (Gradient Descent)

Because sentence vectors `q`, `p`, and `n` are temporary averages, we don't update them directly. Calculus pushes the error backward through the average and nudges the underlying token rows inside table `E`.

Let `P_trap` be the probability the model wrongly assigns to the trap `n`. Each token in a sentence receives `1 / T` of that sentence's update:

```text
tug = (lr * P_trap) / τ
For each token in Query q:    E[token] += (tug / len(q)) * (p - n)  # Move toward p, away from n
For each token in Positive p: E[token] += (tug / len(p)) * q        # Pull toward q
For each token in Negative n: E[token] -= (tug / len(n)) * q        # Push away from q
```

Here `lr` (learning rate) caps the step size, while `P_trap` automatically scales the pull strength. When the trap still fools the model (`P_trap` near `1`), `tug` is large; once `p` separates cleanly from `n` (`P_trap` near `0`), updates fade naturally. Dividing by `len(...)` distributes each nudge evenly across the tokens in that sentence.

Watch what happens to `bank`: it appears in both `p` (pulled toward Riya's spending) and `n` (pushed away from Riya's spending). Those opposing updates keep `bank` sitting right between money words and river words.

---

### The Complete Loop in 25 Lines of Pure NumPy

Here is that exact token-to-sentence training loop written in plain NumPy, with zero deep learning frameworks hiding the math:

```python
import numpy as np  # Load NumPy for vector math

vocab = {"riya": 0, "spending": 1, "paid": 2, "rupees": 3, "bank": 4, "muddy": 5, "river": 6}  # Give each token a row number
np.random.seed(12)  # Fix random numbers so you see the exact same start
E = np.random.randn(len(vocab), 4) * 0.5  # Lookup table E: 7 tokens, 4 random numbers each

q_ids = [vocab["riya"], vocab["spending"]]  # Row IDs for Query
p_ids = [vocab["riya"], vocab["paid"], vocab["rupees"], vocab["bank"]]  # Row IDs for Match (d+)
n_ids = [vocab["muddy"], vocab["river"], vocab["bank"]]  # Row IDs for Trap (d-)

def sentence_vec(token_ids, table):  # Look up token rows and average them into 1 sentence vector
    return table[token_ids].mean(axis=0)  # Mean pooling across rows

lr, tau = 0.1, 0.2  # lr = nudge size; tau = how harshly we punish close traps

for step in range(35):  # Run 35 tug-of-war updates on token table E
    q, p, n = sentence_vec(q_ids, E), sentence_vec(p_ids, E), sentence_vec(n_ids, E)  # Build sentence vectors from E
    sim_pos, sim_neg = float(np.dot(q, p)), float(np.dot(q, n))  # Score closeness to match vs. trap
    exp_pos, exp_neg = np.exp(sim_pos / tau), np.exp(sim_neg / tau)  # Turn raw scores into positive weights
    prob_trap = exp_neg / (exp_pos + exp_neg)  # How fooled (0 to 1) the model is by the trap
    loss = -np.log(exp_pos / (exp_pos + exp_neg))  # Compute InfoNCE penalty (lower is better)
    tug = (lr * prob_trap) / tau  # Tug harder when confused; soften once separated
    E[q_ids] += (tug / len(q_ids)) * (p - n)  # Send nudge back into "riya" and "spending"
    E[p_ids] += (tug / len(p_ids)) * q  # Pull "riya", "paid", "rupees", "bank" closer to query
    E[n_ids] -= (tug / len(n_ids)) * q  # Push "muddy", "river", "bank" away from query
```

### Why Each Part of the Loop Matters

* **Trainable lookup table (`E`):** Creates a `7 × 4` matrix of random numbers, one row per token in `vocab`. Every update modifies `E` directly.
* **Dynamic sentence assembly (`sentence_vec`):** Grabs the rows matching a sentence's token IDs and averages them (`mean(axis=0)`), avoiding any need to store sentence-level parameters.
* **Self-adjusting tug (`prob_trap` and `tug`):** Computes how confused the model is via Softmax (`0` to `1`). Early on, high confusion drives large updates; once the true match separates from the trap, the updates shrink on their own.
* **Distributed row updates (`E[...] += ...`):** Splits the gradient by token count (`len(...)`) and pushes it directly into the rows of `E`, rather than modifying `q`, `p`, or `n` themselves.

Running those 35 iterations on Riya's query produces this training curve:

![Inside the Contrastive Training Loop (Updating Token Table E)](assets/03_contrastive_training_curve_v1.png)
*Caption: Left: Contrastive loss drops from `1.33` to `0.01` over 35 loops. Right: The river-bank trap starts ahead (`+0.28` vs. `+0.07`), then updates to token table `E` pull the true payment up to `+0.51` and push the trap down to `-0.36`.*

### Inside Matrix `E`: Step 0 vs. Step 35

We can inspect every number in the `7 × 4` matrix `E` before training (`Step 0`) and after 35 updates (`Step 35`), just like comparing two sheets in Excel:

![Inside Matrix E: Every Cell Before vs. After 35 Loops (Excel View)](assets/04_matrix_e_updates_v1.png)
*Caption: Every cell of matrix `E` before training (`Step 0`), after 35 loops (`Step 35`), and the net change (`Δ = E35 − E0`).*

Three clear patterns show up in that table:

* **`paid` and `rupees` moved in lockstep (`+0.19, -0.19, +0.10, -0.24`):** Because both appear only inside the true match `p`, gradient descent gave them identical updates (`+q/4`).
* **`muddy` and `river` shifted the opposite way (`-0.25, +0.25, -0.13, +0.31`):** Because both appear only inside the trap `n`, gradient descent pushed them away from `q` (`-q/3`).
* **`bank` barely moved (`0.12` total shift):** Since `bank` appears in both `p` and `n`, the pull (`+q/4`) and push (`-q/3`) nearly cancelled out, leaving `bank` anchored between both contexts.

If you want to trace the formulas cell by cell, you can **[download the 35-loop Excel workbook (`matrix_e_35_loops.xlsx`)](https://github.com/anilmittal86/BuildandLearnAI/raw/main/articles/03b_building_embeddings/matrix_e_35_loops.xlsx)**. Tab 1 has live Excel formulas for `Step 35 − Step 0`, and Tab 2 logs all 35 iterations (`252` rows).

---

## Step 3: What the Finished Model Looks Like on Disk

Once training finishes, we stop updating `E` (along with any Transformer layers above it) and freeze the weights. On disk, a finished embedding model is simply a saved weight file (typically `.safetensors`, `.bin`, or `.pt`) paired with a `tokenizer.json` file that maps tokens to row numbers.

When you pass a brand-new sentence to that frozen model, it splits the text into tokens, looks up their rows, blends them together, and returns one fixed-length list of decimal numbers:

```text
"Riya paid 500 rupees at the bank."  ──►  [0.124, -0.451, 0.892, 0.031, ...]
```

### Checking File Size and Memory

Estimating how much disk or RAM an embedding model needs comes down to basic multiplication:

```text
File Size = Total Parameters × Bytes per Number
```

Standard 32-bit floats (`FP32`) take `4 bytes` per parameter, while half-precision floats (`FP16` or `BF16`) take `2 bytes`. Most production embedding models have `30M` to `500M` parameters, so the saved file lands between **`100 MB` and `2 GB`**, small enough to run locally on a laptop. Each document's output vector typically holds `384` to `1,536` numbers (`1.5 KB` to `6 KB` per stored chunk), and all the training triplets and loss math are discarded once training ends.

---

## Build & Learn (≤15 Minutes): Train Embeddings in Colab

Watching both the 8-word tug-of-war animation and the `7 × 4` matrix `E` update live makes the math much easier to follow. Everything runs in **Google Colab** in under a minute with no GPU or API keys needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/03b_building_embeddings/03b_building_embeddings_v1.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1: Setup (collapsed):** Hides plotting and Excel-export boilerplate so only the core training code stays visible.
* **Step 2: Watch 8 Words Organize (GIF):** Runs 35 pull-and-push steps on 8 words and plays the animation right below the cell.
* **Step 3: Inspect the Three Data Formats:** Plots the pair, triplet (with the river-bank hard negative), and scored-pair training examples for *"Riya paid 500 rupees at the bank."*
* **Step 4: Run the 25-Line NumPy Loop:** Executes the `E`-table loop above (`seed=12`, `35` loops) and charts how the true match pulls ahead of the trap.
* **Step 5: Inspect Matrix `E` and Export to Excel:** Draws the Step 0 vs. Step 35 comparison table, plays the animated update GIF, and saves `matrix_e_35_loops.xlsx` for download.
* **Step 6: Try It Yourself:** Edit `my_words`, `my_pulls`, and `my_pushes` (preloaded with medical and cricket terms) to watch custom word clusters organize themselves.

---

## The Simple Takeaway

* **Training examples teach context, not just keywords:** Models learn from matching pairs `(q, d+)` and lookalike traps `(d-)` called **hard negatives**.
* **Sentences build on the fly, token rows get updated:** A sentence vector comes from averaging its token rows (`table[token_ids].mean(axis=0)`), and gradient descent sends updates straight back into token table `E`.
* **Production output is compact:** Once trained, you discard the training triplets and keep a frozen `100 MB`–`2 GB` model that converts sentences into vectors in milliseconds.

> **What's Still Broken?**
> Look back at the line `table[token_ids].mean(axis=0)`. Because simple averaging ignores position, *"Riya paid 500 rupees at the bank."* and *"The bank paid Riya 500 rupees."* produce the exact same output vector, even though the meaning flipped completely. In Part 4, we fix that with **Positional Encodings**, attaching order information like train seat numbers to every token so the model knows *who paid whom*.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 4):** Positional Encodings — How models track word order like train seat numbers so "Riya paid the bank" doesn't look identical to "The bank paid Riya."
