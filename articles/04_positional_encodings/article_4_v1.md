BUILD AND LEARN AI · PART 4

# Article 4: Positional Encodings (How Models Track Word Order)

*Part 4 of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

In [Part 3B](../03b_building_embeddings/article_3b_v1.md), we trained a token embedding table `E` and formed sentence vectors by averaging token rows (`table[token_ids].mean(axis=0)`). That worked well enough for clustering topics, until you swap the order of two words.

Compare these two sentences sharing the exact same six tokens:

* **Sentence A:** `"Riya paid the bank 500 rupees."` *(Riya lost money)*
* **Sentence B:** `"The bank paid Riya 500 rupees."` *(Riya received money)*

Take the average of `E` across either sentence, and both produce a cosine similarity of **`1.000`**. Even if you keep all six token rows in a matrix instead of averaging them, an unordered lookup still gives `riya` at Seat 0 and `riya` at Seat 3 the exact same vector.

Without a signal recording where each token sat, downstream layers have zero clue who paid whom.

---

## Train Seat Numbers: Why We Add Position Instead of Extra Columns

Think of an unreserved Indian railway coach. You know all 72 passengers holding valid ticket IDs are inside, yet once people start moving around, nobody knows who boarded first or sits beside whom.

Now print a reserved **seat number** (`S0`, `S1`, `S2`, ...) on every ticket. Even if passengers shuffle seats or you compare them across coaches, every passenger carries an exact tag showing where they sit in sequence.

Transformers solve word order the exact same way using **Positional Encodings (`PE`)**. For each seat index `pos`, we look up or compute a fixed-length vector `PE[pos]` and add it directly onto that token's embedding:

```text
X[pos] = E[token_id] + PE[pos]
```

Notice we **add** (`+`) the position vector instead of sticking it onto the side as extra columns. Appending extra columns widens every downstream matrix across the whole neural network. Adding keeps the width `d_model` identical while separating identical tokens across seats (`"riya"` drops from `1.00` to `0.84` between Seat 0 and Seat 3).

![Why Token Order Needs Seat Tags (Positional Encodings)](assets/01_word_order_blindspot.png)
*Caption: Left: Both sentences contain the exact same 6 words in flipped order. Right: All three comparisons equal `1.00` before `PE`. Even after adding `PE`, averaging (`mean(E + PE)`) stays tied at `1.00`. Keeping token rows separate shifts `'riya'` (`0.84` between Seat 0 and Seat 3) and `'bank'` (`0.91` between Seat 3 and Seat 1) without erasing their meaning.*

---

## Why Raw Seat Numbers Break (And Sine Waves Fix It)

The first idea most engineers try is adding raw integers `0, 1, 2, ...` straight onto each embedding row. That fails immediately: word embeddings live roughly near `-1` to `+1`, so adding seat `500` completely drowns out the token's meaning.

Scaling integers down to `pos / sentence_length` (`0.0` to `1.0`) also fails. A step from Seat `0` to Seat `1` changes by `0.20` in a 5-word note, compared to `0.002` in a 500-word article, leaving step distances inconsistent.

First, a quick reassurance: **these sine and cosine seat tags are not trained.** Unlike matrix `E` in Part 3B, the original Transformer paper (*"Attention Is All You Need"*, 2017) calculates `PE` directly from one fixed math formula.

To keep every seat unique without letting numbers blow up, think of a normal **wall clock**. A clock uses three hands moving at different speeds to mark any time uniquely: a fast seconds hand, a medium minute hand, and a slow hour hand.

Transformers do the exact same thing across the `d_model` columns of each seat row using pairs of `sin` and `cos` waves:

```text
PE(pos, 2i)     = sin( pos / 10000^(2i / d_model) )
PE(pos, 2i + 1) = cos( pos / 10000^(2i / d_model) )
```

Read that formula in three simple pieces:

* **`pos` is the seat number (`0, 1, 2, ...`):** You plug in where the token sits in the sentence.
* **Early columns (`i` near `0`):** The denominator is close to `1`, so the wave flips fast like a seconds hand and separates neighboring seats (`Seat 0` vs. `Seat 1`).
* **Later columns (larger `i`):** The denominator grows toward `10,000`, so the wave turns slowly like an hour hand and separates words far apart. Every output stays safely inside **`[-1.0, +1.0]`**.

*(Do some models train positions? Yes. BERT and GPT-2 learn a position table `P` alongside `E`, whereas modern LLMs like Llama and Qwen use **RoPE**, another fixed `sin`/`cos` formula that rotates vectors inside attention.)*

![How Sine & Cosine Act Like Clock Hands for Token Positions](assets/02_sine_cosine_waves.png)
*Caption: Dimensions `0`–`1` cycle every few tokens like a seconds hand, while dimensions `24`–`63` change gradually across paragraphs. Every wave stays strictly bounded in `[-1, +1]`.*

---

## Inside `PE` on `"Riya paid 500 rupees at the bank."`

Let's apply this directly to the 11 GPT-4 BPE tokens we extracted in Part 1 (`['R', 'iya', ' paid', ' ', '500', ' ru', 'pees', ' at', ' the', ' bank', '.']`). Each seat `0` through `10` receives a `64`-number wave pattern.

![Every Token Seat Gets a Unique Wave Signature With Smooth Distance Decay](assets/03_positional_encoding_heatmap.png)
*Caption: Left: Fast alternating wave stripes on the left settle into steady bands on the right across the 11 tokens. Right: Nearby seats share high cosine similarity (`P2` vs `P3 = 0.97`), fading smoothly as seats sit farther apart (`P0` vs `P10 = 0.66`).*

Look closely at the similarity matrix on the right panel. Neighboring seats (`P2` and `P3`) share `0.97` positional similarity, fading smoothly down to `0.66` across 10 steps (`P0` to `P10`).

Because `sin(pos + k)` and `cos(pos + k)` are exact linear rotations of `sin(pos)` and `cos(pos)`, models can track relative gaps like `"three tokens earlier"` consistently regardless of total prompt length.

Modern LLMs such as Llama, Mistral, and Qwen take that same rotation insight further with **Rotary Position Embeddings (RoPE)**, rotating query and key vectors inside attention directly by angle `pos × rate`.

Putting meaning and position together produces the `(11, 64)` matrix `X = E + PE`, which finishes our Inputs stage (`Parts 1–4`):

![Putting It Together on "Riya paid 500 rupees at the bank."](assets/04_token_plus_position.png)
*Caption: Element-wise addition (`X = E + PE`) combines each token's embedding row with its seat wave while keeping `d_model = 64` unchanged.*

---

## The Core Positional Encoding Code in 10 Lines of NumPy

Here is the exact NumPy implementation generating that `PE` matrix from scratch:

```python
import numpy as np  # Load NumPy for array and trig operations

def positional_encoding(seq_len, d_model):  # Build a (seq_len, d_model) table of seat tags
    pos = np.arange(seq_len)[:, None]  # Column vector of seat indices [0, 1, ..., seq_len - 1]
    dims = np.arange(0, d_model, 2)[None, :]  # Even dimension indices [0, 2, 4, ...]
    rates = 1.0 / (10000 ** (dims / d_model))  # Slower frequencies for higher dimensions
    angles = pos * rates  # Multiply each seat index by each dimension frequency

    pe = np.zeros((seq_len, d_model))  # Empty position matrix matching embedding dimensions
    pe[:, 0::2] = np.sin(angles)  # Fill even columns with sine waves
    pe[:, 1::2] = np.cos(angles)  # Fill odd columns with cosine waves
    return pe  # Return bounded [-1, +1] seat-tag matrix
```

### Why Each Step Matters

* **`pos * rates`:** Broadcasting a column of seats against a row of frequencies builds every `(pos, dimension)` angle cleanly in one vectorized multiply.
* **`10000 ** (dims / d_model)`:** Spreading frequencies geometrically prevents the repeating clock hands from colliding across thousands of token positions.
* **`pe[:, 0::2]` and `pe[:, 1::2]`:** Interleaving sine and cosine pairs gives every dimension pair `(sin θ, cos θ)` clean geometric rotation properties for tracking relative distances.

---

## Build & Learn (≤15 Minutes): Test Positional Encodings in Colab

Running the code on swapped sentences and real BPE tokens lets you verify how word order changes each token vector immediately. Everything runs in **Google Colab** in under a minute with no GPU or API keys needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/04_positional_encodings/04_positional_encodings.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1: Setup & Helpers (collapsed):** Installs `tiktoken` and hides chart-drawing boilerplate so only the positional encoding code stays visible.
* **Step 2: Build `positional_encoding`:** Run the 10-line NumPy function and plot how fast and slow sine/cosine waves behave like clock hands.
* **Step 3: Test Swapped Sentences:** Compare `"Riya paid the bank 500 rupees"` against `"The bank paid Riya 500 rupees"` before and after adding seat tags.
* **Step 4: Apply `PE` to Riya's 11 BPE Tokens:** Plot the `11 × 64` wave heatmap and check the smooth distance-decay similarity matrix.
* **Step 5: Build Final Matrix `X = E + PE`:** Combine token embeddings and positional encodings into the input matrix passed forward to Attention.
* **Step 6: Try It Yourself:** Swap `"rohit bowled virat out"` and `"virat bowled rohit out"` (or your own lines) to verify `mean(E)` ties at `1.000` while seat-tagged tokens diverge (`0.924`).

---

## The Simple Takeaway

* **Mean embeddings are blind to word order:** Swapping `"Riya"` and `"bank"` produces an identical average vector (`1.000`), and raw un-positioned token rows cannot tell Seat `0` from Seat `3`.
* **Positional encodings stamp seat tags without changing model width:** Adding bounded sine and cosine waves (`X = E + PE` in `[-1, +1]`) separates seats while keeping `d_model` fixed.
* **Multi-frequency waves encode both exact seats and relative distance:** Fast dimensions separate neighboring tokens (`P0` vs. `P1`), while slower pairs track longer-range distance (`P0` vs. `P10` fading smoothly from `1.00` to `0.66`).

> **What's Still Broken?**
> With `X = E + PE`, every token in `"Riya paid 500 rupees at the bank."` now carries both its meaning vector and its seat position inside one `(11, 64)` matrix. Still, each row sits isolated in its own seat: the vector for `bank` does not yet look back at `paid` or `500 rupees` to resolve whether it means a bank branch or a muddy riverbank. In Part 5, we begin the Building Blocks arc with **Attention**, letting tokens across seats read each other and share context directly.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 5):** Attention — How tokens at different seats read each other so `bank` learns its meaning from `paid` and `rupees`.
