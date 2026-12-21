BUILD AND LEARN AI · PART 4

# Article 4: Positional Encodings (How Models Track Word Order)

*Part 4 of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

In [Part 3B](../03b_building_embeddings/article_3b_v1.md), we trained a token embedding table `E` and averaged token vectors to represent a sentence (`table[token_ids].mean(axis=0)`). That worked well for grouping topics, until you swap the order of two words.

Compare these two sentences sharing the exact same six tokens:

* **Sentence A:** `"Riya paid the bank 500 rupees."` *(Riya lost money)*
* **Sentence B:** `"The bank paid Riya 500 rupees."` *(Riya received money)*

Average `E` across either sentence, and both produce a cosine similarity of **`1.000`**. Even if you keep all six token rows separate instead of averaging them, an unordered lookup still gives `riya` at Seat `0` and `riya` at Seat `3` the exact same vector.

Without a signal recording where each token sat, downstream layers have zero clue who paid whom.

---

## Step 1: Stamp Seat Numbers Onto Every Token (`X = E + PE`)

Think of an unreserved Indian railway coach. You know all 72 passengers holding valid tickets are inside, yet once everyone moves around, nothing records who boarded first or sits beside whom.

Now stamp a reserved **seat number** (`Seat 0`, `Seat 1`, `Seat 2`, ...) on every ticket. Even when we inspect tokens later in any order, every token carries its exact position in the sentence.

In a Transformer, every token's embedding row has a fixed width called **`d_model`** (columns per vector: `384` in MiniLM, `512` in the 2017 Transformer paper, `64` in our demo). We build a **positional encoding** row `PE[pos]` of that same width and add it directly:

```text
X[pos] = E[token_id] + PE[pos]
```

Adding keeps `d_model` unchanged instead of appending extra columns that would widen every matrix downstream.

Now test `X = E + PE` on our two flipped sentences (`Sentence A` vs. `Sentence B`) below:

* **Left panel (without seat tags):** Both sentences hold the exact same 6 token rows, so `mean(E)` ties at **`1.000`**.
* **Right panel (after adding `PE`):** Averaging (`mean(E + PE)`) **still** ties at **`1.00`**, because addition ignores order. Keeping each row separate shifts `'riya'` to **`0.84`** (Seat `0` vs. `3`) and `'bank'` to **`0.91`** (Seat `3` vs. `1`).

![Why Token Order Needs Seat Tags (Positional Encodings)](assets/01_word_order_blindspot.png)
*Caption: Left: Sentence A and Sentence B share the same 6 words in flipped order, tying at `mean(E) = 1.000`. Right: All 3 comparisons were `1.00` before `PE`; adding `PE` still leaves the average tied at `1.00`, but separates individual rows (`'riya' = 0.84`, `'bank' = 0.91`) by seat.*

---

## Step 2: How Would an Engineer Design `PE[pos]` From Scratch?

Before looking at any formula, write down three requirements for every seat row `PE[pos]`:

1. **Unique:** Seat `0`, Seat `1`, ..., Seat `1,000` must never share the same row.
2. **Small numbers:** Every value should stay roughly inside `[-1, +1]`, so adding `PE` doesn't drown out word meaning `E`.
3. **Consistent step size:** Moving from Seat `2` to Seat `3` should behave the same in a 6-word note as in a 600-word article.

Here is how three natural whiteboard ideas fail (and lead straight to the real solution):

* **Idea 1 — Add raw integers (`0, 1, 2, ..., 500`):** Breaks rule #2. Word embeddings sit near `-1` to `+1`, so adding `500` completely buries the word's meaning.
* **Idea 2 — Divide by sentence length (`pos / length`, from `0.0` to `1.0`):** Breaks rule #3. One word step equals `0.20` in a 5-word note, compared to `0.002` in a 500-word article.
* **Idea 3 — Binary counting (`000, 001, 010, 011, ...`):** Passes all three rules! Look at the left panel below: the rightmost bit flips **every seat**, the middle bit flips **every 2 seats**, and the leftmost bit flips **every 4 seats**.

Now you can see why some columns *must* move fast and others *must* move slow. If every column moved fast, rows would repeat after just a few tokens. If every column moved slowly, Seat `0` and Seat `1` would look almost identical.

---

## Step 3: Why Engineers Replaced Hard `0/1` Flips With `sin` and `cos`

Binary counting works conceptually, yet hard jumps from `0` to `1` aren't smooth and waste the continuous numbers sitting between `-1` and `+1`. Engineers asked: *what smooth math function oscillates forever inside `[-1, +1]`?*

That is where **`sin` and `cos`** enter. Picture a point moving around a circle of radius `1` as its angle grows: **`cos(angle)`** tracks its horizontal left/right position (`+1` to `-1`), and **`sin(angle)`** tracks its vertical height (`-1` to `+1`).

Why use **both** `sin` and `cos` instead of just `sin` alone? Knowing only a point's height (`sin = +0.84`) leaves two spots on the circle ambiguous (left half vs. right half). Pairing both `(sin, cos)` marks one exact spot on the circle and turns shifting `+k` seats forward into a clean fixed-angle rotation.

![How Engineers Designed Positional Encodings: From Binary Bits to sin & cos](assets/02a_binary_to_circle_bridge.png)
*Caption: Left: Binary counting naturally pairs fast-flipping columns (separating neighbors) with slow columns (separating distant seats). Right: Smooth `(cos, sin)` pairs on a unit circle stay inside `[-1, +1]` forever without repeating abruptly.*

---

## Step 4: Reading Every Symbol in the 2017 Formula

First, an important clarification: **these sinusoidal `PE` numbers are not trained.** Unlike matrix `E` in Part 3B, the original Transformer paper (*"Attention Is All You Need"*, 2017) computes `PE` once from one fixed formula with zero learnable weights:

```text
PE(pos, 2i)     = sin( pos / 10000^(2i / d_model) )
PE(pos, 2i + 1) = cos( pos / 10000^(2i / d_model) )
```

Here is what every single symbol means:

* **`pos` (seat index):** Where the token sits in the sentence (`0, 1, 2, ...`).
* **`d_model` (vector width):** Total number of columns in each token embedding (for example, `64` columns in our demo = `32` `(sin, cos)` pairs).
* **`i` (pair index):** Which `(sin, cos)` wave pair you are filling (`0, 1, 2, ..., d_model/2 - 1`). Pair `i = 0` fills columns **`0` and `1`** (`2×0` and `2×0 + 1`). Pair `i = 1` fills columns **`2` and `3`**. Pair `i = 31` fills the last two columns, **`62` and `63`**.
* **`10000^(2i / d_model)` (speed controller):** Dividing `pos` by a bigger number makes that pair spin slower. At `i = 0`, `10000^0 = 1`, so the pair finishes a full loop every **`2π ≈ 6.3` tokens**. At the end (`2i ≈ d_model`), `10000^1 = 10,000`, so one full loop takes **`~62,832` tokens**.
* **Why `10,000` specifically?** It is simply a practical constant chosen so the slowest pair wouldn't wrap around and repeat during typical 2017 text lengths. There is nothing sacred about `10,000`: modern long-context LLMs like Llama 3 raise that exact base to **`500,000`** for 128K-token prompts.

*(Do some models train positions? Yes. BERT and GPT-2 train a learned position table `P` alongside `E`. Modern LLMs like Llama and Qwen use **RoPE**, which keeps this same `1 / base^(2i/d)` fixed wave formula and rotates query/key vectors inside attention.)*

---

## Step 5: Worked Calculation Table (`d_model = 6`, Cell by Cell)

Let's plug real numbers into the formula using **`d_model = 6`** (`3` pairs: `i = 0`, `1`, `2`) and the first three words of our sentence: **`"Riya"`** (`pos = 0`), **`"paid"`** (`pos = 1`), and **`"the"`** (`pos = 2`).

Each pair divides `pos` by a bigger number:

* **Pair `i = 0` (`dims 0 & 1`, fast):** `10000^(0/6) = 1`
* **Pair `i = 1` (`dims 2 & 3`, medium):** `10000^(2/6) ≈ 21.5`
* **Pair `i = 2` (`dims 4 & 5`, slow):** `10000^(4/6) ≈ 464.2`

![Building the Positional Encoding Table Cell by Cell (d_model = 6)](assets/02b_pe_table_calculation.png)
*Caption: Top: All 18 cells filled in for `"Riya"`, `"paid"`, and `"the"` (teal = `sin` on even dims, red = `cos` on odd dims, rounded to 2 decimals). Bottom: Exact formula substitution for every single `(pos, i)` pair in radians.*

Read any cell straight from its matching box below the table:

* **`"paid"`, `dim 0` (`pos = 1, i = 0`):** `sin(1 / 1) = sin(1) = +0.841` (`+0.84` in the table).
* **`"the"`, `dim 3` (`pos = 2, i = 1`):** `cos(2 / 21.544) = cos(0.093) = +0.996` (`+1.00` in the table).
* **Why `pos = 0` repeats `[0, 1, 0, 1, 0, 1]`:** Every fraction has `0` on top, and `sin(0) = 0`, `cos(0) = 1` across all pairs.

Notice how fast **`dims 0 & 1`** swing (`cos` drops from `+1.00` to `+0.54` to `-0.42` in just two words), while **`dims 4 & 5`** barely budge (`+0.000`, `+0.002`, `+0.004`). Early columns separate neighbors; later columns track long distance.

Finally, adding each token's embedding `E` and seat row `PE` column by column produces the Transformer input `X` *(sample `d_model = 6` embeddings rounded to 3 decimals so every column adds up visibly)*:

```text
E['Riya']  = [+0.001, +0.149, -0.137, -0.445, -0.227, -0.496]
+ PE[0]    = [+0.000, +1.000, +0.000, +1.000, +0.000, +1.000]
= X[0]     = [+0.001, +1.149, -0.137, +0.555, -0.227, +0.504]

E['paid']  = [+0.030, +0.670, -0.246, -0.310, +0.245, +0.178]
+ PE[1]    = [+0.841, +0.540, +0.046, +0.999, +0.002, +1.000]
= X[1]     = [+0.871, +1.210, -0.200, +0.689, +0.247, +1.178]
```

---

## Step 6: Scaling Up to `d_model = 64` (And What Columns `0, 8, 24, 62` Mean)

Real models use many more than 6 columns (`d_model = 64` in our notebook below, giving `32` `(sin, cos)` pairs). Rather than squeezing 32 overlapping curves onto one figure, the chart below plots **4 sample pairs** spread across that 64-column row:

![4 Sample Column Pairs Out of 32 (d_model = 64 Columns Total)](assets/02_sine_cosine_waves.png)
*Caption: `Cols 0 & 1` (`i=0`), `Cols 8 & 9` (`i=4`), `Cols 24 & 25` (`i=12`), and `Cols 62 & 63` (`i=31`) are four snapshots from the same 64-column row, showing full cycles slow smoothly from `~6` tokens to `~47,117` tokens.*

Plotting all 64 columns across all 11 BPE tokens of *"Riya paid 500 rupees at the bank."* reveals the full seat-tag pattern and smooth distance decay:

![Every Token Seat Gets a Unique Wave Signature With Smooth Distance Decay](assets/03_positional_encoding_heatmap.png)
*Caption: Left: Fast alternating waves on the left columns settle into steady bands on the right. Right: Neighboring seats stay similar (`P2` vs. `P3 = 0.97`), fading smoothly across distance (`P0` vs. `P10 = 0.66`).*

Adding `E` and `PE` builds the `(11, 64)` matrix `X = E + PE` that flows into Self-Attention in Part 5:

![Putting It Together on "Riya paid 500 rupees at the bank."](assets/04_token_plus_position.png)
*Caption: Element-wise addition (`X = E + PE`) combines each token's embedding row with its seat wave while keeping `d_model = 64` unchanged.*

---

## The Core Positional Encoding Code in 10 Lines of NumPy

Here is the exact fixed NumPy formula generating that `PE` matrix:

```python
import numpy as np  # Load NumPy for array and trig operations

def positional_encoding(seq_len, d_model):  # Build a (seq_len, d_model) table of fixed seat tags
    pos = np.arange(seq_len)[:, None]  # Column vector of seat indices [0, 1, ..., seq_len - 1]
    dims = np.arange(0, d_model, 2)[None, :]  # Even column indices 2i = [0, 2, 4, ...]
    rates = 1.0 / (10000 ** (dims / d_model))  # Slower rotation speed for later columns
    angles = pos * rates  # Angle (in radians) for every (seat, pair) cell

    pe = np.zeros((seq_len, d_model))  # Empty position matrix matching embedding width d_model
    pe[:, 0::2] = np.sin(angles)  # Fill even columns (2i) with sin (height on circle)
    pe[:, 1::2] = np.cos(angles)  # Fill odd columns (2i+1) with cos (left/right on circle)
    return pe  # Return bounded [-1, +1] seat-tag matrix
```

### Why Each Step Matters

* **`pos * rates`:** Broadcasting seats (`seq_len × 1`) against rotation speeds (`1 × d_model/2`) computes every angle cleanly in one multiply.
* **`10000 ** (dims / d_model)`:** Spreads speeds geometrically across pairs so early columns separate neighbors and late columns cover tens of thousands of tokens.
* **`pe[:, 0::2]` and `pe[:, 1::2]`:** Pairs `sin` and `cos` side by side so each pair tracks a unique point around a circle in `[-1, +1]`.

---

## Build & Learn (≤15 Minutes): Test Positional Encodings in Colab

Run the complete design bridge, the 18-cell `d_model = 6` calculation table, and all 5 visuals in **Google Colab** in under a minute with no GPU or API keys needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/04_positional_encodings/04_positional_encodings.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1: Setup & Helpers (collapsed):** Installs `tiktoken` and hides chart-drawing boilerplate so only the core logic stays visible.
* **Step 2: Build `positional_encoding`:** Plots the binary-to-circle bridge, prints and renders the full `d_model = 6` 18-cell calculation table, and draws the 4 sample column pairs for `d_model = 64`.
* **Step 3: Test Swapped Sentences:** Shows `mean(E + PE)` staying tied at `1.00` while individual seats diverge (`0.84` for `riya`, `0.91` for `bank`).
* **Step 4: Apply `PE` to Riya's 11 BPE Tokens:** Draws the `11 × 64` wave grid and smooth distance-decay similarity matrix.
* **Step 5: Build Final Matrix `X = E + PE`:** Visualizes element-wise addition preserving `d_model = 64`.
* **Step 6: Try It Yourself:** Swap `"rohit bowled virat out"` and `"virat bowled rohit out"` (or your own lines) to verify `mean(E)` ties at `1.000` while seat-tagged tokens diverge (`0.924`).

---

## The Simple Takeaway

* **Position must be added without washing out meaning:** Adding bounded `sin`/`cos` seat tags (`X = E + PE`) separates swapped seats while keeping model width fixed at `d_model`.
* **Fast + slow pairs come from binary counting:** Early columns cycle rapidly (`~6` tokens) to separate neighbors, while late columns move slowly (`~47,000` tokens in our `d_model = 64` demo) so far-apart seats stay unique.
* **Sinusoidal `PE` is fixed math, not trained:** Every value comes directly from `pos / 10000^(2i / d_model)`, keeping values safely inside `[-1, +1]`.

> **What's Still Broken?**
> With `X = E + PE`, every token in `"Riya paid 500 rupees at the bank."` now carries both its meaning vector and its seat position inside one `(11, 64)` matrix. Still, each row sits isolated in its own seat: the vector for `bank` does not yet look back at `paid` or `500 rupees` to resolve whether it means a bank branch or a muddy riverbank. In Part 5, we begin the Building Blocks arc with **Attention**, letting tokens across seats read each other and share context directly.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 5):** Attention — How tokens at different seats read each other so `bank` learns its meaning from `paid` and `rupees`.
