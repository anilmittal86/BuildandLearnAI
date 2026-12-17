BUILD AND LEARN AI · PART 2

# How Byte Pair Encoding Builds a Tokenizer Vocabulary From Raw Text

*Part 2 of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

In [Part 1](../01_training_data_and_tokens/article_1_v1.md), we passed *"Riya paid 500 rupees at the bank."* through GPT-4's tokenizer (`cl100k_base`) and watched it split `Riya` into `R` + `iya` and `rupees` into `ru` + `pees`, while keeping `paid`, `at`, and `bank` intact.

That behavior raises a practical engineering question. Nobody maintains a hand-written list of valid prefixes and suffixes across hundreds of languages, programming syntaxes, and spellings. Instead, the tokenizer learns its chunk table directly from raw text using an algorithm called **Byte Pair Encoding (BPE)**.

Surprisingly, the core loop has zero deep learning in it. It started as a 1994 file-compression algorithm published by software engineer **Philip Gage** in the *C Users Journal*. More than twenty years later, in 2015, researchers **Rico Sennrich, Barry Haddow, and Alexandra Birch** adapted it to solve neural machine translation's rare-word problem. Modern LLMs run that same greedy counting loop on raw UTF-8 bytes, ensuring a model never hits an unknown-word crash on a typo, a new product name, or an Indian script.

---

## The Core Idea: Merging Frequent Neighbors Into Shorthand

Imagine storing notes where you refuse to memorize every rare word in the dictionary, yet typing every single character separately makes your messages way too long. A natural compromise is to add shorthand entries only for character sequences that repeat constantly, like `st`, `in`, and `ing`.

BPE automates that exact trade-off in four steps:

1. **Start at the bottom:** Split every word in the training corpus into single characters (or raw UTF-8 bytes in production).
2. **Count neighbor pairs:** Scan the text and count how often every side-by-side pair `(a, b)` appears.
3. **Merge the most frequent pair:** Combine the single highest-count pair into a new token and add it to the vocabulary table.
4. **Repeat:** Keep counting and merging until the vocabulary reaches your chosen size.

There are no grammar rules and no part-of-speech taggers. Frequent pairs automatically absorb smaller pieces over successive passes.

Running just 5 merges on the 5-word sample `"fast faster fastest newer newest"` shows how fast common stems and patterns appear:

![How BPE Merges Neighboring Chunks Step by Step](assets/01_bpe_merge_steps_v1.png)
*Caption: Starting from 28 single characters, 5 greedy merges compress the sample down to 13 tokens (`st`, `fa`, `fast`, `faste`, `ne`) purely from neighbor counts.*

In Step 1, `s` and `t` appear together five times, so `st` merges first. Next, `f` + `a` merges into `fa`, and `fa` + `st` snaps into the full word `fast` by Step 3, without anyone telling the algorithm what English words mean.

---

## The Vocabulary vs. Sequence-Length Trade-Off

If every merge makes sequences shorter, engineers often wonder why models don't just keep merging until entire sentences sit in the vocabulary. The answer comes down to a simple trade-off between **shorter sequences** and **table size**.

To analyze that trade-off cleanly, it helps to track how much compression each additional merge step buys you:

```text
Vocab Size(k) = Base Vocabulary + k
Tokens Saved at Step k = count(most_frequent_pair at step k)
```

On merge step `1`, replacing the winning pair `count` times removes `count` tokens from the corpus while adding just `1` new row to the vocabulary table. Once the common pairs are merged, later steps find pairs that only appear a handful of times, so each new vocabulary row saves fewer tokens while still forcing the model to allocate an extra embedding vector in memory.

Running 45 merges on a short 4-sentence paragraph about Riya's payment and daily engineering work shows that curve in practice:

![Watching BPE Compress Text Merge by Merge](assets/02_bpe_live_compression_v1.gif)
*Caption: Across greedy merge rounds, the paragraph starting with "Riya paid 500 rupees at the bank" shrinks from 295 single characters down to 152 subword tokens as the vocabulary grows from 26 to 68 entries.*

Plotting sequence length against savings per merge makes the stopping point obvious:

![The BPE Trade-Off: Sequence Length vs. Vocabulary Size](assets/02_compression_vs_vocab_v1.png)
*Caption: Top: Total tokens drop rapidly during early merges before flattening out (`295` down to `152`). Bottom: Merge 1 removes `15` tokens on its own, whereas late merges remove just `2` tokens.*

And looking inside the learned entries shows why no manual dictionary is required:

![Top Subword Chunks BPE Learned From Counting](assets/03_learned_chunks_v1.png)
*Caption: Common English suffixes (`in`, `ing`, `es`, `st`) and frequent words (`and`, `the`) emerge solely from frequency counts.*

Because `in` appeared 15 times, it merged first, immediately pairing with `g` (`14x`) on the second pass to form `ing`. In production models, engineers usually stop between **32,000 and 100,000** tokens (`50,257` in GPT-2, `100,277` in GPT-4's `cl100k_base`) to capture massive early compression without blowing up the vocabulary table.

---

## Why This Explains Part 1's Indian-Language Token Tax

Remember from Part 1 why `"Good morning, how are you today?"` took **8 tokens** in English, **26** in Hindi, and **36** in Bengali? BPE explains the exact mechanism behind that gap.

Production byte-level BPE starts with a `256`-entry base vocabulary covering every single UTF-8 byte (`0`–`255`), then runs tens of thousands of merge steps on the pretraining dataset. Because English prose and code dominate most web-crawled datasets, English letter and subword pairs win almost all early counting rounds and earn full-word slots in the vocabulary.

Non-English scripts make up a much smaller share of that text. Furthermore, Devanagari and Bengali characters start at 3 UTF-8 bytes per character instead of 1 byte, so fewer rare byte pairs win merge slots and common Indian words stay fragmented into small pieces.

---

## The Core BPE Loop in 20 Lines of Python

Below is the exact greedy counting and merging algorithm written in plain Python, with zero external libraries:

```python
from collections import Counter  # Count side-by-side token pairs

def train_bpe(text, num_merges):
    words = [list(w) for w in text.lower().split()]  # Split words into character lists
    vocab, merges = set(ch for w in words for ch in w), []
    for _ in range(num_merges):
        pairs = Counter()
        for w in words:
            pairs.update(zip(w, w[1:]))  # Count every adjacent neighbor pair
        best_pair, count = pairs.most_common(1)[0] if pairs else (None, 0)  # Pick top pair
        if count < 2:
            break
        new_tok = best_pair[0] + best_pair[1]  # Merge pair into one new token
        updated = []
        for w in words:  # Replace best_pair left to right across every word
            merged, i = [], 0
            while i < len(w):
                if i < len(w) - 1 and (w[i], w[i + 1]) == best_pair:
                    merged.append(new_tok); i += 2
                else:
                    merged.append(w[i]); i += 1
            updated.append(merged)
        words = updated; vocab.add(new_tok); merges.append((new_tok, best_pair, count))
    return vocab, merges
```

### Why Each Step Matters

* **Word-level pre-splitting (`text.lower().split()`):** Prevents BPE from merging across whitespace boundaries in a toy demo (`cl100k_base` uses a regex pre-tokenizer for the same reason).
* **Ordered merge rules (`merges`):** Training records merges in strict priority order. When encoding a brand-new sentence later, the tokenizer replays those learned rules from highest priority to lowest.
* **Early stopping (`count < 2`):** Once no neighbor pair repeats at least twice, additional vocabulary rows stop compressing the training corpus.

---

## Build & Learn (≤15 Minutes): Run BPE From Scratch in Colab

Running this counting loop on your own text makes subword tokenization immediately concrete. Everything runs in plain Python inside **Google Colab** in under two minutes with no GPU required.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/02_bpe/02_bpe_v1.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1: Setup & Visual Helpers (collapsed):** Loads chart-drawing utilities in the background so you only see the BPE loop.
* **Step 2: Read `run_bpe`:** Inspect the complete plain-Python BPE training loop (with the inline left-to-right replacement pass) and check every line's comment.
* **Step 3: Trace 5 Merges:** Run BPE on `"fast faster fastest newer newest"` and inspect how `st` and `fast` form first.
* **Step 4: Run 45 Merges on a Paragraph:** Watch the live compression GIF, the sequence-length vs. vocabulary curve, and the top 15 merged chunks chart.
* **Step 5: Try It Yourself:** Paste a Hinglish chat line or `"Riya paid 500 rupees at the bank..."` into `my_text` to see which custom subword chunks emerge.

---

## The Simple Takeaway

* **BPE is pure frequency counting:** A tokenizer builds its subword table greedily by merging whichever adjacent pair repeats most often, with zero grammar rules or neural layers inside.
* **Vocabulary size balances speed against memory:** Early merges deliver huge compression drops (`295 → 152` tokens in our sample), whereas later merges give diminishing returns while growing the model's lookup table.
* **Training data drives token efficiency:** Byte-level BPE allocates vocabulary slots to whichever languages appear most often in pretraining text, causing under-represented scripts to consume more tokens per sentence.

> **What's Still Broken?**
> BPE neatly splits *"Riya paid 500 rupees at the bank."* into reusable subword tokens and assigns each one a clean integer ID (`#7318` for `paid`, `#6201` for `bank`). Look closely at those integers, though: they behave like college roll numbers where `#6201` (`bank`) carries zero mathematical hint that it relates to `paid` or `rupees` any more than to `banana`. In Part 3A, we fix that by mapping each token ID to an **Embedding**, a list of continuous coordinates where words with similar meanings sit close together.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 3A):** Using Embeddings — How AI turns meaningless token roll numbers into coordinate vectors that capture meaning.
