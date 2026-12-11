BUILD AND LEARN AI · PART 3A

# Embeddings

*Part 3A of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

<!-- AUTHOR ANECDOTE: Add a 2–3 line personal ML reflection here before publishing!
Prompts to pick from:
1. A moment at work when keyword search failed completely on synonyms ("refund" vs "money back" or "chai" vs "tea"), and switching to embeddings immediately fixed it.
2. The first time you saw a 2D embedding plot cluster words by meaning without anyone labeling categories by hand.
-->

## What Is an Embedding?

Embeddings give meaning to tokens.

As humans, we intuitively know what the word **"money"** means—we connect it with cash, rupees, paying, and banks. Embeddings help a machine build that same intuitive sense of what **"money"** means.

---

In Part 2, we saw how AI chops a sentence into small pieces and gives each piece a number.

Try it on a simple line: *"Riya paid 500 rupees at the bank."* AI splits it into pieces like `R` + `iya`, `paid`, `500`, `ru` + `pees`, `at`, `the`, and `bank`—each with its own ID number.

That works great for reading text, yet it leaves us with a funny problem.

Look at GPT-4's real ID numbers for a few everyday words: `money` is `#3300`, `bank` is `#6201`, `paid` is `#7318`, `coffee` is `#11033`, `banana` is `#44196`, and `chai` is `#45181`.

On that number line, `chai` sits right next to `banana`, nowhere near `coffee`. Those numbers are just store barcodes—they tell AI nothing about what a word actually means.

---

## The Wall Map: Pinning Meanings Next Door

Imagine putting words on a giant **city map pinned to your wall** instead of a numbered list.

You walk up to the wall and group words by what they mean:

* You pin `paid`, `rupees`, `money`, and `wallet` in the **Money** neighborhood.
* Across town, you pin `river`, `stream`, and `water` in the **Nature** neighborhood.
* Down south, you pin `chai`, `coffee`, and `banana` in the **Food & Drink** neighborhood.

Once every word sits on the map, checking similarity is easy. You don't open a dictionary—you just look at **which pins live next door**.

---

## How We Use Embeddings in Practice

In AI, that wall map is called an **embedding**.

Wait—how does a number like `#45181` (`chai`) actually turn into a pin on the map?

Think of a giant spreadsheet with one row for every token ID. AI doesn't do math on `45181`. It simply jumps straight to **row #45181** and grabs the list of coordinates saved on that row.

In our small model today (`all-MiniLM-L6-v2`), every row holds **384 numbers** (a 384-size vector):

`chai` (`#45181`) → `[-0.124, 0.058, -0.035, -0.004, ... 384 numbers total]`

Bigger models use even longer rows, like 1,536 or 3,072 numbers. Just like GPS uses 2 numbers to find a cafe, those 384 numbers pinpoint meaning—one hints *"is this food?"*, another hints *"is this a drink?"*, and so on.

Look at the difference side by side:

![Why BPE Numbers Aren't Enough: Barcodes vs. Neighborhoods](assets/01_barcodes_vs_map.png)
*Caption: Left: Token IDs are random barcodes where `chai` (`#45181`) sits next to `banana` (`#44196`). Right: Putting real AI word coordinates on a flat map groups `chai` near `coffee` and `paid` near `money`.*

Now let's zoom in on one tricky word from our sentence: **`bank`**.

![The Wall Map: Words With Similar Meanings Live Nearby](assets/02_city_map_embeddings.png)
*Caption: Because a simple map gives `bank` only one pin, it gets pulled halfway between `money` and `river`.*

Before reading the rest of the sentence, `bank` could mean a place where Riya deposits rupees, *or* the edge of a river. So on a single static map, `bank` hovers right between both neighborhoods.

When an app searches documents, it simply checks how close two pins sit—from `0.0` (totally different) to `1.0` (exact match):

![Who Lives Next Door? Word Similarity Scores](assets/03_similarity_heatmap.png)
*Caption: `bank` scores `0.47` with `money` and `0.50` with `river`—almost a tie—while dropping to `0.28` with `banana`.*

Look at row 4 (`bank`). It feels equally close to `money` (`0.47`) and `river` (`0.50`), while `paid` and `money` light up side by side (`0.48`).

---

## Popular Embedding Models (And How to Pick One)

Not every map holds the same level of detail. Some are small and fast; others cover huge documents across dozens of languages.

In real projects, teams pick from two buckets:

* **Cloud APIs (Ready out of the box):** **OpenAI** (`text-embedding-3-small` and `3-large`) is the common low-cost default for English search. **Google Gemini Embedding** puts text, images, and audio onto one map, while **Voyage AI** and **Cohere Embed** focus on code, legal files, and long PDFs.
* **Open Models (Free to run yourself):** **MiniLM** (`all-MiniLM-L6-v2`, which we use today) is tiny and runs fast even without a GPU. For Hindi, Bengali, or other Indian languages, teams often pick **BGE-M3**, **Multilingual E5**, **Nomic Embed**, or **Qwen-Embedding**.

So how do we test if an embedding model is actually good? We check four simple things:

1. **The Public Report Card (MTEB):** Think of **MTEB** as a standard driving test. It ranks models on search, grouping topics, and matching similar words so you can spot weak ones fast.
2. **Real Questions From Your Users:** Public scores don't know *your* data. Test 20–50 real user questions and check if the right answer lands in the top 3 results—even when a wrong line shares a keyword like `bank`.
3. **Simple Gut Checks:** Does `paid` score higher with `rupees` than with `banana`? Does `chai` land close to `tea`?
4. **Size vs. Speed:** More numbers per pin mean bigger storage bills. Moving from 384 numbers (`MiniLM`) to 3,072 numbers (`OpenAI 3-large`) takes **8× more memory** for every line you save.

![Evaluating Embeddings: Retrieval Sanity Check and Model Sizes](assets/04_evaluating_embeddings.png)
*Caption: Left: When we ask "How much money did Riya spend at the bank?", `MiniLM` puts the right line #1 (`0.76`) and pushes the `"river bank"` trap down (`0.19`). Right: Comparing pin sizes across popular models.*

---

## Build & Learn (≤15 Minutes): Use Embeddings in Colab

Time to pin your own words onto this map. Everything runs in **Google Colab** in under two minutes with no GPU or API keys needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/03a_using_embeddings/03a_using_embeddings.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1 — Setup (collapsed):** Installs the tools and hides all chart-drawing code so you only read the short AI steps.
* **Step 2 — Barcodes vs. Map:** Shows the token numbers for *"Riya paid 500 rupees at the bank."*, prints `chai`'s 384-number embedding (`#45181`), and plots the city map next to the barcodes.
* **Step 3 — Zoom Into the Map:** Draws the three neighborhoods and shows `bank` hovering between `money` and `river`.
* **Step 4 — Check Similarity Scores:** Prints the `0.0`–`1.0` grid so you can see which words live closest together.
* **Step 5 — Test Search Quality:** Checks if `MiniLM` ranks *"Riya paid 500 rupees at the bank."* above a tricky `"river bank"` sentence, and compares model sizes.
* **Step 6 — Try It Yourself!:** Swap in 6–10 words of your own (cricket terms, Indian food, or a two-meaning word like `bat`) and watch the notebook map them for you.

---

## The Simple Takeaway

* **Token numbers don't show meaning:** BPE IDs are just random barcodes (`#45181` vs. `#44196`).
* **Embeddings turn words into map pins:** Words with similar meanings (`paid`, `rupees`, `money`) land in the same neighborhood, making search as simple as checking distance.
* **Pick a model that fits your data:** Always test real user questions and weigh vector size (`384` vs. `3,072`) against speed and storage cost.

> **What's Still Broken?**
> We just used a ready-made map (`MiniLM`) to group words and beat a `"river bank"` keyword trap. Right now, though, that map feels like a magic trick: *how did the model figure out to put `paid` next to `rupees` and push `banana` away without anyone pinning words by hand?* In **Part 3B**, we open the workshop and watch how embedding models learn their map from scratch through a simple tug-of-war.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 3B): How Embedding Models Are Built —** *Watching random pins organize into a city map through a simple tug-of-war.*
