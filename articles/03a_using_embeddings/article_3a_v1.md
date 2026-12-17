BUILD AND LEARN AI · PART 3A

# How Embeddings Turn Token IDs Into Word Coordinates (And How to Use Them)

*Part 3A of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

In [Part 2](../02_bpe/article_2_v1.md), we saw how Byte Pair Encoding splits *"Riya paid 500 rupees at the bank."* into subword pieces (`R` + `iya`, `paid`, `500`, `ru` + `pees`, `at`, `the`, `bank`, `.`) and gives each piece an integer ID.

That solves unknown words and keeps sequence lengths short, yet it leaves an immediate problem. Look at GPT-4's real BPE IDs for seven everyday words: `money` is `#3300`, `bank` is `#6201`, `paid` is `#7318`, `coffee` is `#11033`, `river` is `#15140`, `banana` is `#44196`, and `chai` is `#45181`.

On that number line, `chai` (`#45181`) sits right next to `banana` (`#44196`) rather than anywhere near `coffee` (`#11033`). Like college roll numbers in a register, adjacent token IDs only tell a model which row to look up. They carry zero information about meaning.

---

## What Is an Embedding?

Embeddings give meaning to tokens by replacing a single arbitrary row ID with a list of numeric coordinates. As humans, we already connect the word `"money"` with rupees, bank accounts, payments, and wallets. An **embedding** builds that same structured sense inside a machine.

When you shortlist apartments on NoBroker or MagicBricks, a listing ID like `#45181` tells you nothing about whether two flats fit your needs. Instead, you represent each flat with a feature list like `[monthly_rent, sq_ft, bhk_count, km_from_office]`. Two flats near the same office with similar rent end up close together across those features, even if their listing numbers are thousands apart.

Word and sentence embeddings work the exact same way, just with hundreds of learned features instead of four housing filters. When a model receives `#45181` (`chai`), it doesn't do arithmetic on the integer `45181`. It jumps straight to row `45181` inside a giant coordinate table and retrieves a **384-number coordinate vector** (for `all-MiniLM-L6-v2`):

```text
"chai" (#45181)  ──►  [-0.124, 0.058, -0.035, -0.004, ... 384 numbers total]
```

Larger embedding models store even wider coordinate rows (`1,024`, `1,536`, or `3,072` numbers). Unlike human-labeled columns like `rent` or `bhk_count`, each number inside a trained embedding encodes subtle patterns learned from reading billions of sentences. When you project those 384 coordinates down onto a 2D chart using PCA, words with related meanings cluster together automatically:

![Why Token IDs Aren't Enough: Roll Numbers vs. Learned Coordinates](assets/01_roll_numbers_vs_coords_v1.png)
*Caption: Left: BPE token IDs are arbitrary register numbers where `chai` (`#45181`) lands near `banana` (`#44196`). Right: Real 384-dimensional coordinates from `MiniLM` projected to 2D group `chai` near `coffee` and `paid` near `money`.*

---

## Static Coordinates and Double-Meaning Words (`bank`)

Zooming into those 2D clusters highlights a real limitation you run into with standalone word vectors, especially for a word like **`bank`** in our running sentence:

![Static Word Embeddings: How 'bank' Sits Between Both Meanings](assets/02_meaning_neighborhoods_v1.png)
*Caption: Real 384-dimensional vectors from `all-MiniLM-L6-v2` projected to 2D. Because a single standalone vector gives `bank` only one fixed row of coordinates, it gets pulled halfway between finance words and water words.*

Before seeing the surrounding sentence (`Riya paid 500 rupees...` versus `muddy river...`), a static lookup vector for `bank` cannot tell whether you mean an HDFC branch or a riverbank. Giving `bank` one permanent row forces its coordinates to compromise between both topics. Sentence encoders solve this by passing token vectors through Transformer context layers before producing the final embedding.

---

## Measuring Similarity and Checking Vector Memory

To retrieve matching documents in search or RAG, an application needs a numeric score comparing two vectors. Checking raw Euclidean gap fails easily when documents have different magnitudes, so production search compares the **angle** between vectors instead:

```text
cosine_similarity(a, b) = (a · b) / (||a|| * ||b||)
```

When two vectors point in the same direction, the cosine similarity approaches **`+1.0`**. When they are unrelated (`90°` apart), the score sits near **`0.0`**, and opposing directions turn negative toward `-1.0`. If you normalize every stored vector to length `1` beforehand (`||a|| = ||b|| = 1`), the denominator disappears cleanly and similarity becomes a fast dot product `a · b`.

Computing all pairwise cosine similarities on our test words illustrates how close `bank` sits to both senses in `all-MiniLM-L6-v2`:

![Cosine Similarity Matrix Across Word Vectors](assets/03_similarity_heatmap_v1.png)
*Caption: `bank` scores nearly identically with `money` (`0.47`) and `river` (`0.50`), while dropping sharply with unrelated words like `banana` (`0.28`). `paid` and `money` align closely at `0.48`.*

In Python, encoding sentences and ranking candidate matches takes just a few lines with `sentence-transformers`:

```python
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")  # Compact 384-dim open model
query = "How much money did Riya spend at the bank?"
docs = ["Riya paid 500 rupees at the bank.", "Boats docked along the muddy river bank at sunset."]

q_vec = model.encode([query], normalize_embeddings=True)  # L2-normalize to length 1
d_vecs = model.encode(docs, normalize_embeddings=True)
scores = cosine_similarity(q_vec, d_vecs)[0]  # Returns [0.76, 0.19]
```

Setting `normalize_embeddings=True` scales every vector to length `1.0` at encode time so your vector database can rank millions of chunks with fast dot products. Vector storage scales linearly with dimension count:

```text
Index RAM (Bytes) = Num Chunks × Vector Dimensions × Bytes per Float
```

With standard 32-bit floats (`4 bytes` per number), each `384`-number vector from `MiniLM` uses `1.5 KB`, whereas a `3,072`-number vector from `OpenAI text-embedding-3-large` uses `12 KB`, increasing vector RAM and index costs by **8×** for the exact same document count.

---

## Popular Embedding Models and How to Evaluate Them

Different projects balance accuracy, multilingual coverage, latency, and index cost differently. Teams generally choose across two options:

* **Cloud APIs:** **OpenAI** (`text-embedding-3-small` at 1,536 dims and `3-large` at 3,072 dims) is widely used for English search and RAG. **Google Gemini Embedding** unifies text and multimodal search, while **Cohere Embed** and **Voyage AI** perform strongly on retrieval benchmarks and technical code.
* **Open-Weight Models:** **`all-MiniLM-L6-v2`** (`384` dims) runs comfortably on CPU for lightweight English apps. For Hindi, Bengali, and mixed Indian-language workloads, **`BGE-M3`** (`1,024` dims), **Multilingual E5**, **Nomic Embed**, and **Qwen-Embedding** support multi-script retrieval locally.

Before putting any embedding model into production, verify quality across four checks:

1. **Use MTEB as a shortlist filter:** Public leaderboards like **MTEB** (Massive Text Embedding Benchmark) rank models across retrieval, clustering, and semantic similarity so you don't pick outdated architectures.
2. **Test keyword traps from your domain:** Public scores don't reflect your internal jargon, product names, or Hinglish phrases. Collect 30–50 real user queries paired with tricky distractors containing overlapping keywords (like `river bank`) and check top-3 recall.
3. **Run fast pair sanity checks:** Verify domain synonyms outscore unrelated noise (`paid` + `rupees` beating `paid` + `banana`).
4. **Match dimensions to infrastructure:** Test whether a compact `384` or `768` vector hits your accuracy bar before paying `4×`–`8×` index storage overhead.

Running that sanity check on Riya's query shows `MiniLM` ranking the right payment document at **`0.76`** while pushing the `"muddy river bank"` distractor down to **`0.19`**:

![Evaluating Embeddings — Query: "How much money did Riya spend at the bank?"](assets/04_evaluating_embeddings_v1.png)
*Caption: Left: `MiniLM` scores `"Riya paid 500 rupees at the bank."` at `0.76`, well ahead of `"Boats docked along the muddy river bank."` (`0.19`). Right: Vector dimensions and relative index RAM across common models.*

---

## Build & Learn (≤15 Minutes): Inspect Real Embeddings in Colab

Running real 384-dimensional vectors against GPT-4's BPE token IDs shows why geometric similarity beats exact keyword matching. Everything runs in **Google Colab** in under two minutes with no GPU or API keys needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/03a_using_embeddings/03a_using_embeddings_v1.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1: Setup (collapsed):** Installs `sentence-transformers` and `tiktoken`, keeping plotting boilerplate tucked away.
* **Step 2: Compare Token IDs vs. Coordinates:** Tokenizes `"Riya paid 500 rupees at the bank."`, inspects `chai`'s 384-number vector (`#45181`), and plots BPE roll numbers beside PCA clusters.
* **Step 3: Inspect `bank` Between Topics:** Plots financial words, river words, and cafe words showing where a static vector lands `bank`.
* **Step 4: Compute Cosine Similarity Scores:** Builds the full `7 × 7` cosine similarity matrix.
* **Step 5: Run a Retrieval Sanity Check:** Scores Riya's query against the `"river bank"` distractor and compares popular model dimensions.
* **Step 6: Try It Yourself:** Swap in your own word list (including multi-meaning words like `bat`) to plot custom clusters and similarities.

---

## The Simple Takeaway

* **Token IDs carry no semantic geometry:** Integer IDs (`#44196` vs. `#45181`) only act as register row pointers into a table.
* **Embeddings encode meaning as coordinate vectors:** Models represent every token and sentence as a multi-dimensional vector where similar meanings align in cosine angle.
* **Always verify on hard keyword distractors and RAM budgets:** Good retrieval separates true intent (`0.76`) from shared-keyword traps (`0.19`) while fitting your vector storage budget (`384` vs. `3,072` dimensions).

> **What's Still Broken?**
> We just used a ready-made model (`all-MiniLM-L6-v2`) to retrieve `"Riya paid 500 rupees at the bank."` ahead of a `"river bank"` distractor (`0.76` vs. `0.19`). Right now, though, those 384 coordinates per word came straight out of a pre-trained file, leaving open how a model actually discovers those numbers from scratch without human labeling. In Part 3B, we build that training loop in 25 lines of NumPy and watch random numbers in token matrix `E` organize across 35 updates.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 3B):** Building Embeddings — How contrastive training updates token table `E` across 35 loops to learn word coordinates from scratch.
