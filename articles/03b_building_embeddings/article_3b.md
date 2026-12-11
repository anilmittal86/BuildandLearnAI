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

## Step 2: From Tokens to Sentences (How the Model Actually Works)

Here is the part that trips up almost everyone at first:

*"Wait—if the model stores an address for every token (word), how do we train it on full sentences?"*

A model can never store a lookup table of sentences. There are infinite possible sentences!

Instead, it only stores a table `E` of tokens (words or word-pieces). Every time a sentence arrives, the model builds that sentence's map pin on the fly from its tokens. Then it compares sentences and sends the correction right back into table `E`.

Let's walk through all four steps using a tiny example.

### 1. Turn Tokens Into One Sentence Vector (Lookup + Mean Pooling)

Suppose our model's Address Book (table `E`) holds these 2-number coordinates for three tokens:

```text
Row 0 ("riya"):   [ 0.2,  0.8]
Row 1 ("paid"):   [ 0.4, -0.2]
Row 2 ("rupees"): [ 0.6,  0.0]
```

To get one pin for *"Riya paid rupees"*, the model looks up each token's row and averages them column by column (**Mean Pooling**):

```text
v_sentence = (1 / T) * (v_token_1 + v_token_2 + ... + v_token_T)

Column 1: (0.2 + 0.4 + 0.6) / 3 = 0.4
Column 2: (0.8 - 0.2 + 0.0) / 3 = 0.2
Sentence vector = [0.4, 0.2]
```

*(ML note: In full Transformer embedding models like BGE or OpenAI's, token vectors pass through Transformer layers before averaging. That lets `bank` absorb context from `rupees` vs. `river`. The final pooling step is still the same: blending token vectors into one sentence vector.)*

### 2. Measure Distance on the Map (Dot Product / Cosine Similarity)

Now we run that exact lookup-and-average on all three sentences in our flashcard:

* **Query `q`:** `"riya spending"`
* **True match `p` (`d+`):** `"riya paid rupees bank"`
* **Hard negative trap `n` (`d-`):** `"muddy river bank"`

To check how close two sentence pins sit, we compute their dot product (or cosine similarity when vectors are scaled to length `1`):

```text
sim(q, p) = q · p        sim(q, n) = q · n
```

Higher score means closer together on the map.

### 3. Score the Mistake (Contrastive / InfoNCE Loss)

Next, we ask: *"How fooled is the model by the river-bank trap?"*

We pass both scores through Softmax (divided by a sharpness knob called temperature `τ`, usually `0.05`–`0.2`) to get the probability of picking the right answer. Then we take the negative log:

```text
L = -log( exp(sim(q, p) / τ) / [ exp(sim(q, p) / τ) + exp(sim(q, n) / τ) ] )
```

*(In real training, we grab a batch of, say, 32 matching `(q, p)` pairs at once. The other 31 answers in the batch automatically become free extra traps in the denominator.)*

* If `p` sits much closer to `q` than `n` does, the probability approaches `1.0` and loss drops near `0`.
* If the model falls for the trap `n`, the probability drops and loss spikes.

### 4. Send the Nudge Back to the Token Table (Gradient Descent)

Here is the real magic. We do not store or train permanent vectors for sentences `q`, `p`, or `n`.

Instead, calculus pushes the tug-of-war update backward through the average into the individual token rows inside `E`.

Let `P_trap` be the probability the model wrongly gives the trap `n`. Since each sentence vector was the average of `T` tokens, every token in that sentence gets `1 / T` of the nudge:

```text
tug = (lr * P_trap) / τ
For each token in Query q:    E[token] += (tug / len(q)) * (p - n)  # Move toward p, away from n
For each token in Positive p: E[token] += (tug / len(p)) * q        # Pull toward q
For each token in Negative n: E[token] -= (tug / len(n)) * q        # Push away from q
```

Look closely at what happens to the word `bank`. It appears in both `p` (pulled toward Riya's spending) and `n` (pushed away from Riya's spending).

Those two opposing tugs naturally leave `bank` sitting right between the money words and the river words—just like in the GIF above.

---

### The Entire Pipeline in 25 Lines of Pure NumPy

Here is that exact token-to-sentence training loop written in plain NumPy—no black-box libraries hiding what happens:

```python
import numpy as np  # Load NumPy for vector math

vocab = {"riya": 0, "spending": 1, "paid": 2, "rupees": 3, "bank": 4, "muddy": 5, "river": 6}  # Give each token a row number
np.random.seed(12)  # Fix random numbers so you see the exact same start
E = np.random.randn(len(vocab), 4) * 0.5  # Address Book: 7 tokens, 4 random numbers each

q_ids = [vocab["riya"], vocab["spending"]]  # Row IDs for Query
p_ids = [vocab["riya"], vocab["paid"], vocab["rupees"], vocab["bank"]]  # Row IDs for Match (d+)
n_ids = [vocab["muddy"], vocab["river"], vocab["bank"]]  # Row IDs for Trap (d-)

def sentence_vec(token_ids, table):  # Look up token rows and average them into 1 sentence vector
    return table[token_ids].mean(axis=0)  # Mean pooling across rows

lr, tau = 0.1, 0.2  # lr = nudge size; tau = how harshly we punish close traps

for step in range(35):  # Run 35 tug-of-war updates on token table E
    q, p, n = sentence_vec(q_ids, E), sentence_vec(p_ids, E), sentence_vec(n_ids, E)  # Build sentence pins from E
    sim_pos, sim_neg = float(np.dot(q, p)), float(np.dot(q, n))  # Score closeness to match vs. trap
    exp_pos, exp_neg = np.exp(sim_pos / tau), np.exp(sim_neg / tau)  # Turn raw scores into positive weights
    prob_trap = exp_neg / (exp_pos + exp_neg)  # How fooled (0 to 1) the model is by the trap
    loss = -np.log(exp_pos / (exp_pos + exp_neg))  # Compute InfoNCE penalty (lower is better)
    tug = (lr * prob_trap) / tau  # Tug harder when confused; soften once separated
    E[q_ids] += (tug / len(q_ids)) * (p - n)  # Send nudge back into "riya" and "spending"
    E[p_ids] += (tug / len(p_ids)) * q  # Pull "riya", "paid", "rupees", "bank" closer to query
    E[n_ids] -= (tug / len(n_ids)) * q  # Push "muddy", "river", "bank" away from query
```

### What Each Line Actually Does

* **`vocab = {...}`:** Gives every unique token a fixed row number (`0` through `6`).
* **`E = np.random.randn(len(vocab), 4) * 0.5`:** Creates the Address Book—a `7 × 4` grid of random starting numbers, one row per token.
* **`q_ids`, `p_ids`, `n_ids`:** Turns our three sentences into simple lists of row numbers so the model can look them up.
* **`sentence_vec(token_ids, table)`:** The bridge from tokens to sentences. `table[token_ids]` grabs the rows for every word in the sentence, and `.mean(axis=0)` averages them into one 4-number sentence pin.
* **`lr, tau = 0.1, 0.2`:** Sets two knobs: `lr` controls how big each nudge is, and `tau` (temperature) controls how harshly we punish close traps.
* **`sim_pos` & `sim_neg`:** Measures how close the query is to the true payment sentence (`sim_pos`) versus the river-bank trap (`sim_neg`).
* **`prob_trap`:** Turns those raw scores into a probability between `0` and `1` via Softmax. If `prob_trap` is high, the model is fooled by `"muddy river bank"`.
* **`tug = (lr * prob_trap) / tau`:** Sets the pull strength. When the model is confused, it tugs hard; once the sentences separate, `prob_trap` drops near `0` and the tug fades automatically.
* **`E[q_ids] += ...`, `E[p_ids] += ...`, `E[n_ids] -= ...`:** The actual learning step. Instead of updating `q`, `p`, or `n` permanently, it divides the tug by the word count (`len(...)`) and updates the token rows right inside table `E`.

Watch that exact 35-loop run update `E` on Riya's question:

![Inside the Contrastive Training Loop (Updating Token Table E)](assets/03_contrastive_training_curve.png)
*Caption: Left: Contrastive loss drops from `1.33` to `0.01` over 35 loops. Right: The river-bank trap starts ahead (`+0.28` vs. `+0.07`), then updates to token table `E` flip them cleanly—pulling the true payment up to `+0.51` and pushing the trap down to `-0.36`.*

### Inside Matrix `E`: Every Cell Before vs. After 35 Loops

Now look straight inside the `7 × 4` matrix `E` from **Step 0** to **Step 35**—just like comparing two tabs in Excel:

![Inside Matrix E: Every Cell Before vs. After 35 Loops (Excel View)](assets/04_matrix_e_updates.png)
*Caption: Every cell of matrix `E` before training (`Step 0`), after 35 loops (`Step 35`), and the net change (`Δ = E35 − E0`).*

Look at three clear patterns in that table:

* **`paid` & `rupees` moved in lockstep (`+0.19, -0.19, +0.10, -0.24`):** Because both live only inside the true match `p`, gradient descent gave them the exact same pull (`+q/4`).
* **`muddy` & `river` shifted the opposite way (`-0.25, +0.25, -0.13, +0.31`):** Because both appear only inside the trap `n`, gradient descent pushed them away from `q` (`-q/3`).
* **`bank` barely budged (`0.12` total move):** Since `bank` shows up in both `p` and `n`, its pull (`+q/4`) and push (`-q/3`) nearly cancelled out—leaving `bank` anchored right between both worlds.

Want to inspect every loop yourself? **[Download the 35-loop Excel workbook (`matrix_e_35_loops.xlsx`)](https://github.com/anilmittal86/BuildandLearnAI/raw/main/articles/03b_building_embeddings/matrix_e_35_loops.xlsx)**—it includes live Excel formulas on Tab 1 and all 35 iterations (`252` rows) on Tab 2.

---

## Step 3: What Does the Output Actually Look Like?

Once training finishes, we stop updating `E` (and any Transformer layers on top of it) and freeze the model.

What is the final file sitting on your computer? You get a saved weight file—typically `.safetensors`, `.bin`, or `.pt`—alongside a small `tokenizer.json` file that maps words to row numbers.

When you hand this finished model a brand-new sentence, it splits it into tokens, looks up their rows, blends them together, and returns one fixed-length list of decimal numbers (its map address):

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

Time to watch both the tug-of-war animation and the token-table `E` loop run live. Everything works in **Google Colab** in under a minute with no GPU or downloads needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/03b_building_embeddings/03b_building_embeddings.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1 — Setup (collapsed):** Hides all chart-drawing code so you only see the clean training steps.
* **Step 2 — Watch Random Pins Organize (GIF):** Runs 35 pull-and-push steps on 8 words and plays the live animation right below the cell.
* **Step 3 — See the 3 Flashcard Formats:** Draws the pair, lookalike trap, and scored-pair cards for *"Riya paid 500 rupees at the bank."*
* **Step 4 — Run the 25-Line NumPy Loop:** Executes the exact `E`-table loop above (`seed=12`, `35` loops) and plots how the true match flips ahead of the river-bank trap.
* **Step 5 — Watch Matrix `E` Update (Excel View & Live GIF):** Displays every cell of `E` before vs. after `35` loops, plays a live animated spreadsheet GIF, and saves `matrix_e_35_loops.xlsx` for Excel.
* **Step 6 — Try It Yourself!:** Swap in your own words, pulls, and pushes to watch a custom map organize itself.

---

## The Simple Takeaway

* **Data is flashcards:** Models learn from matching pairs `(q, d+)` and tricky lookalike traps `(d-)` called **hard negatives**.
* **Tokens build sentences, sentences train tokens:** A sentence vector is built on the fly by averaging its token rows (`table[token_ids].mean(axis=0)`), and gradient descent sends the tug-of-war updates straight back into token table `E`.
* **The output is a frozen Address Book:** Once training ends, you keep a compact `100 MB`–`2 GB` file that turns any sentence into a fixed-length vector in milliseconds.

> **What's Still Broken?**
> Look back at that one line of code: `table[token_ids].mean(axis=0)`. Because it simply averages the word pins, word order completely disappears—feed it *"Riya paid 500 rupees at the bank."* and *"The bank paid Riya 500 rupees."*, and both sentences produce the exact same average vector even though who lost the money flipped! Next time, we fix that with **Positional Encodings**—clipping numbered seat tags onto every token so the model always knows *who paid whom*.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 4): Positional Encodings —** *Numbered seat tags so "Riya paid the bank" never gets mixed up with "The bank paid Riya."*
