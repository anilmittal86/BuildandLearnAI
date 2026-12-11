BUILD AND LEARN AI · PART 3B

# How Embedding Models Are Built (From Random Pins to a City Map)

*Part 3B of Build and Learn AI — a companion to [Part 3A (Embeddings)](../03a_using_embeddings/article_3a.md), or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

<!-- AUTHOR ANECDOTE: Add a 2–3 line personal ML reflection here before publishing!
Prompts to pick from:
1. A time an off-the-shelf embedding model failed on your domain data until you collected 200 hard negatives and fine-tuned it in 20 minutes.
2. Why seeing contrastive loss pull matching documents together for the first time feels way simpler than people expect from the papers.
-->

In [Part 3A](../03a_using_embeddings/article_3a.md), we saw a city map of words in action. When we asked about Riya's spending, the map picked *"Riya paid 500 rupees at the bank."* right above a tricky sentence about a river bank.

That brings up the big question: **who actually drew that map?**

Nobody pins millions of words on a map by hand. Instead, the computer draws the map itself by playing a simple game of tug-of-war—backed by three clean pieces of math.

---

## The Big Idea: A Game of Tug-of-War

Imagine throwing word stickers onto a giant blank board with your eyes closed. At the start, the board is a total mess—`money` might land next to `banana`, and `river` might sit beside `rupees`.

Now we teach the computer two tiny rules and repeat them over and over:

* **Pull friends closer:** Words that belong together (`paid`, `rupees`, and `money`) get nudged a little closer.
* **Push strangers apart:** Words with nothing in common (`paid` and `banana`) get nudged a little farther away.

Watch 8 words go from a random mess to neat neighborhoods in 35 moves:

![How Embedding Models Learn: The Tug-of-War](assets/01_embedding_training_live.gif)
*Caption: All 8 words start in random spots (Step 0). In 35 quick steps, matching words pull together while unrelated ones drift apart—leaving `bank` right between `money` and `river`.*

Nobody told the computer, *"Hey, rupees are a kind of money."* The neighborhood formed all by itself just from playing pull-and-push.

---

## Step 1: Preparing the Data (Making Flashcards)

Before the computer can play, we prepare its study material.

We don't hand it a dictionary or grammar textbook. Instead, we turn real text into millions of flashcards in three standard ML formats:

![Preparing the Data: Three Flashcard Formats](assets/02_training_data_formats.png)
*Caption: The three flashcard shapes used to train embedding models—simple matching pairs, tricky lookalike traps, and scored pairs.*

* **Best Friends — Pairs `(q, d+)`:** A query `q` and its true matching document `d+`.
* **The Tricky Twin — Triplets `(q, d+, d-)`:** A query `q`, its true match `d+`, and a sneaky lookalike trap `d-`.
* **The Similarity Meter — Scored Pairs `(s1, s2, y)`:** Two sentences with a target similarity score `y` from `0.0` to `1.0`.

The secret sauce is **Flashcard #2 (The Tricky Twin)**.

Teaching the model that Riya's bank payment differs from *"Hot masala chai"* is too easy. Even an untrained model figures that out fast.

To make a model sharp, we feed it a **lookalike trap** (called a **hard negative**, `d-`): a sentence like *"Muddy river bank."* Because it shares the exact word `bank`, the model is forced to read the whole sentence and push that trap away.

---

## Step 2: Building and Training the Model (The Math & Code)

Think of an embedding model as a reading machine connected to a giant Address Book. Every token has a row of numbers holding its coordinates on the map.

Under the hood, an ML engineer trains it in four clean steps:

### 1. Turn a Sentence Into One Vector (Lookup + Mean Pooling)

The model stores an embedding table `E` of shape `(Vocab_Size, Dimensions)`. Given a sentence of `T` tokens, it looks up each token's row (often passing them through Transformer layers first) and averages them into one sentence vector:

```text
v_sentence = (1 / T) * (v_token_1 + v_token_2 + ... + v_token_T)
```

### 2. Measure Distance on the Map (Cosine Similarity)

To check how close a query `q` is to a sentence `d`, we measure the angle between their vectors:

```text
sim(q, d) = (q · d) / (||q|| * ||d||)
```

**ML shortcut:** If we scale every vector to length `1` (**L2 normalization**), the denominator becomes `1`. That turns cosine similarity into a fast dot product: `sim(q, d) = q · d`.

### 3. Score the Mistake (Contrastive / InfoNCE Loss)

In real training, we grab a batch of, say, 32 matching `(q, d+)` pairs at once. Each query pulls its own `d+` closer while using the other 31 answers (plus any hard negatives `d-`) as traps to push away.

Shown here for 1 match (`d+`) and 1 trap (`d-`) to keep the math clear: we pass similarities through Softmax (divided by a sharpness knob called temperature `τ`, usually `0.05`–`0.25`) and take the negative log:

```text
L = -log( exp(sim(q, d+) / τ) / [ exp(sim(q, d+) / τ) + Σ exp(sim(q, d-) / τ) ] )
```

* If `d+` sits close to `q` and `d-` sits far away, the probability approaches `1.0` and loss drops near `0`.
* If the model falls for the trap `d-`, the probability drops and loss spikes.

### 4. Nudge the Coordinates (Gradient Descent = Tug-of-War)

Take the derivative of that loss with respect to `q`, `d+`, and `d-`, and the calculus boils down to something surprisingly simple. Let `P_trap` be how strongly the model wrongly picked the trap `d-`:

```text
q_new  = q  + (lr * P_trap / τ) * (d+ - d-)   # Pull q toward d+, push away from d-
d+_new = d+ + (lr * P_trap / τ) * q           # Pull d+ toward q
d-_new = d- - (lr * P_trap / τ) * q           # Push d- away from q
```

Look at that math: gradient descent literally **adds the friend** (`+ d+`) and **subtracts the trap** (`- d-`), scaled by how badly the model got fooled (`P_trap`).

---

### The Whole Training Loop in 20 Lines of Pure NumPy

Here is that exact math in plain NumPy—no black-box libraries hiding what happens:

```python
import numpy as np

def normalize(v):  # Shrink or stretch a vector so its length is exactly 1.0
    return v / np.linalg.norm(v)  # Divide by its length

np.random.seed(2)  # Fix random numbers so you see the exact same start
q = normalize(np.random.randn(4))  # Random 4D pin for Query: "How much did Riya spend at the bank?"
p = normalize(np.random.randn(4))  # Random 4D pin for Match (d+): "Riya paid 500 rupees at the bank."
n = normalize(np.random.randn(4))  # Random 4D pin for Trap  (d-): "Muddy river bank"

lr, tau = 0.03, 0.25  # lr = nudge size; tau = how harshly we punish close traps

for step in range(35):  # Run 35 tug-of-war updates
    sim_pos = float(np.dot(q, p))  # Measure closeness between query and true match (-1 to +1)
    sim_neg = float(np.dot(q, n))  # Measure closeness between query and river-bank trap (-1 to +1)
    exp_pos = np.exp(sim_pos / tau)  # Turn match score into a positive weight
    exp_neg = np.exp(sim_neg / tau)  # Turn trap score into a positive weight
    prob_trap = exp_neg / (exp_pos + exp_neg)  # Probability (0 to 1) that the trap fooled us
    loss = -np.log(exp_pos / (exp_pos + exp_neg))  # Compute InfoNCE penalty (lower is better)

    tug = (lr * prob_trap) / tau  # Tug harder when confused; soften once separated
    q_new = normalize(q + tug * (p - n))  # Move query toward match (+p) and away from trap (-n)
    p_new = normalize(p + tug * q)  # Pull true match closer to query
    n_new = normalize(n - tug * q)  # Push river-bank trap away from query
    q, p, n = q_new, p_new, n_new  # Save the updated coordinates for the next step
```

### What Each Line Actually Does

* **`def normalize(v)`:** Scales any vector to length `1.0`. Every pin stays on the same map scale, and cosine similarity becomes a single dot product.
* **`q, p, n = normalize(np.random.randn(4))`:** Drops our three sentences onto random 4D coordinates—like tossing stickers onto a board blindfolded.
* **`lr, tau = 0.03, 0.25`:** Sets two knobs: `lr` controls how big each nudge is, and `tau` (temperature) controls how harshly we punish close traps.
* **`sim_pos` & `sim_neg`:** Measures how close the query is to the true payment sentence and to the river-bank trap, from `-1.0` to `+1.0`.
* **`exp_pos`, `exp_neg`, `prob_trap`:** Converts those raw scores into probabilities via Softmax. `prob_trap` tells us how fooled the model currently is by `"Muddy river bank"`.
* **`loss = -np.log(...)`:** Computes the InfoNCE referee score—lower means fewer mistakes.
* **`tug = (lr * prob_trap) / tau`:** Sets the pull strength. When `prob_trap` is high, it tugs hard; once the model separates them, `prob_trap` drops near `0` and the tug softens automatically.
* **`q_new`, `p_new`, `n_new`:** Pulls `q` and `p` closer together while pushing `n` away, then re-normalizes back to length `1.0`.

Watch that exact 35-step loop run on Riya's question:

![Inside the Contrastive Training Loop (20 Lines of Pure NumPy)](assets/03_contrastive_training_curve.png)
*Caption: Left: Contrastive loss plunges from `3.12` to `0.02` over 35 steps. Right: The river-bank trap actually starts ahead (`+0.41` vs. `-0.36`), then the tug-of-war flips them—pulling the true payment up to `+0.50` and pushing the trap down to `-0.45`.*

In seconds, the model stops getting fooled and carves out a clear mathematical gap between the real payment sentence and the river-bank trap.

---

## Step 3: What Does the Output Actually Look Like?

Once training finishes, we stop updating the weights and freeze the model.

What is the final file sitting on your disk? You get a saved weight file—typically `.safetensors`, `.bin`, or `.pt`—alongside a small `tokenizer.json` file that maps words to IDs.

When you feed this finished model a new sentence, it doesn't generate text. It returns one fixed-length float vector (its map address):

```text
"Riya paid 500 rupees at the bank."  ──►  [0.124, -0.451, 0.892, 0.031, ...]
```

### The Numbers Behind the File Size

For any model, disk size comes down to simple arithmetic:

```text
File Size = Total Parameters × Bytes per Number
```

Standard 32-bit floats (`FP32`) take `4 bytes` per number; half-precision (`FP16`/`BF16`) takes `2 bytes`.

* **Output vector size:** Usually `384` to `1,536` numbers per sentence—just `1.5 KB` to `6 KB` in memory per document.
* **Saved model file size:** Most production embedding models have `30M` to `500M` parameters, so the final file is roughly **`100 MB` to `2 GB`**—lightweight enough to run on a laptop.

You throw away all the flashcards and loss math. All you keep is this compact, frozen map-maker, ready to turn any new sentence into coordinates in milliseconds.

---

## Build & Learn (≤15 Minutes): Train Embeddings in Colab

Time to watch both the tug-of-war animation and the 20-line pure NumPy loop run live. Everything works in **Google Colab** in under a minute with no GPU or downloads needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/03b_building_embeddings/03b_building_embeddings.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1 — Setup (collapsed):** Hides all chart-drawing code so you only see the clean training steps.
* **Step 2 — Watch Random Pins Organize (GIF):** Runs 35 pull-and-push steps on 8 words and plays the live animation right below the cell.
* **Step 3 — See the 3 Flashcard Formats:** Draws the pair, lookalike trap, and scored-pair cards for *"Riya paid 500 rupees at the bank."*
* **Step 4 — Run the 20-Line NumPy Loop:** Executes the exact code above (`seed=2`, `35` steps) and plots how the true match flips ahead of the river-bank trap.
* **Step 5 — Try It Yourself!:** Swap in your own words, pulls, and pushes to watch a custom map organize itself.

---

## The Simple Takeaway

* **Data is flashcards:** Models learn from matching pairs `(q, d+)` and tricky lookalike traps `(d-)` called **hard negatives**.
* **Training is contrastive tug-of-war:** Cosine similarity measures closeness, InfoNCE loss scores mistakes, and gradient descent literally adds `d+` while subtracting `d-`.
* **The output is a frozen Address Book:** Once training ends, you keep a compact `100 MB`–`2 GB` file that turns any sentence into a fixed-length vector in milliseconds.

> **What's Still Broken?**
> Even after training a custom map, a sentence is still just a loose bag of pins with no word order. Drop the exact same pins onto the board for *"Riya paid 500 rupees at the bank."* and *"The bank paid Riya 500 rupees."*, and the average of those vectors looks identical—even though who lost the money completely flipped! Next time, we fix that with **Positional Encodings**—clipping numbered seat tags onto every word so the model always knows *who paid whom*.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 4): Positional Encodings —** *Numbered seat tags so "Riya paid the bank" never gets mixed up with "The bank paid Riya."*
