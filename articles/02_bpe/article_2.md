BUILD AND LEARN AI · PART 2

# The 1994 File-Shrinking Trick Powering Every Modern AI

*New here? In [Part 1](../01_training_data_and_tokens/article_1.md), we treated the tokenizer like a black box and watched it chop `"samosas"` and `"unforgettably"` into pieces. Today we pop open the lid.*

<!-- AUTHOR ANECDOTE: Add a 2–3 line personal ML reflection here before publishing!
Prompts to pick from:
1. Why BPE is secretly your favorite part of the LLM stack—watching something so tiny and transparent sit right at the front door of billion-parameter neural networks.
2. A moment you explained BPE to a junior engineer or friend and watched their reaction when they realized there is zero deep learning inside the tokenizer itself.
-->

Here is a plot twist most AI hype threads leave out.

Before a massive language model thinks a single thought, the very first thing touching your prompt isn't a neural network at all.

It's a greedy, 30-line file-shrinking trick invented by a software programmer named **Philip Gage** in a **1994 *C Users Journal*** article—back when most of us were still using floppy disks.

For over twenty years, that trick sat quietly in data compression software. Then in **2015**, researchers at the University of Edinburgh (**Rico Sennrich, Barry Haddow, and Alexandra Birch**) realized it solved AI's biggest headache: rare and unseen words.

Today, every major language model runs a version of it—called **Byte Pair Encoding (BPE)**—on raw bytes, so the model never freezes on a typo, a new slang word, or a different script.

---

## How BPE Works: Lego Bricks That Build Any Word

Forget formulas and textbooks. Imagine dumping out a giant box of tiny 1×1 Lego studs—just individual letters like `f`, `a`, `s`, `t`, `e`, `r`.

If you have to build a whole essay using only 1×1 studs, your hands will fall off. Your sentences turn into painfully long chains of single characters.

So how do you speed things up? You build bigger **Lego bricks** out of the pieces that always sit together.

The BPE factory runs four tiny steps on repeat:

1. **Start small:** Break every word in your training text into single characters.
2. **Count neighbors:** Scan the text and ask, *"Which two pieces sit side by side most often?"*
3. **Glue the winner:** Snap that winning pair into one solid brick everywhere it appears.
4. **Repeat:** Keep counting and gluing until your Lego box has as many bricks as you want.

No grammar rules. No dictionary. No neural network. Just counting and gluing.

Let's watch those first five merges happen on five tiny words: `"fast faster fastest newer newest"`.

![Watching BPE Snap Characters Into Lego Bricks](assets/01_bpe_merge_steps.png)
*Caption: Starting from 28 single-character studs, just 5 greedy merges shrink the phrase to 13 bricks—snap by snap, chunks like `st`, `fast`, and `ne` form automatically.*

Look at what happened without a single English lesson. Because `s` and `t` sat next to each other five times, BPE glued them first. Then `f` + `a` became `fa`, and `fa` + `st` snapped straight into `fast`.

---

## Why Bigger Isn't Always Better: The Lego Box Trade-Off

If gluing pairs makes your prompts shorter, why not keep gluing until every sentence in the world is one giant brick?

Think about carrying a Lego box to a friend's house.

* **Too few merges:** Your box only holds 26 single-letter studs. Prompts stay huge, and the AI takes forever to read them.
* **Too many merges:** Your box swells to millions of custom one-off bricks—most of which you'll barely ever touch again.

Somewhere in the middle sits a sweet spot. Modern models usually stop around **32,000 to 100,000** bricks—short prompts, manageable box.

When we run our tiny 30-line BPE loop for 45 merges on a short everyday paragraph about chai, cricket, and coding, you can literally watch those character studs snap into bricks live:

![Watching BPE Compress Our Chai, Cricket and Coding Paragraph Live](assets/02_bpe_live_compression.gif)
*Caption: Watch the first sentence collapse from three rows of raw letters down to two rows of solid bricks—`hot`, `chai`, `cricket`, `the`, and `coding` snap together right before your eyes.*

And here is what that full 45-merge run looks like as a trade-off chart:

![The BPE Trade-Off: When Is Your Lego Box Big Enough?](assets/02_compression_vs_vocab.png)
*Caption: Top: The paragraph shrinks from 325 character studs to 165 tokens as the Lego box grows from 25 to 70 bricks. Bottom: The first brick saves 16 tokens on its own, while later bricks save just 2 tokens each.*

Look at those orange bars at the bottom left. The first dozen merges do the heavy lifting—after that, every extra brick barely shrinks your text anymore.

And what actually ended up inside our custom Lego box after those 45 rounds?

![Inside Your Custom Lego Box: Top Bricks BPE Invented](assets/03_learned_lego_bricks.png)
*Caption: Common word endings (`ing`, `er`) and frequent words from our paragraph (`the`, `and`, `chai`) emerged purely from counting neighbor pairs.*

Look at that list: `ing`, `er`, `the`, `and`, `chai`. A 30-line counting loop invented real English suffixes and our favorite evening drink without knowing a single word of English.

---

## Why This Explains Part 1's "Token Tax"

Now that you've seen the BPE factory up close, Part 1's language mystery makes total sense.

Remember how `"Good morning, how are you today?"` took **8 tokens** in English, **26** in Hindi, and **36** in Bengali?

It isn't because Hindi or Bengali are "harder." It's because BPE is a popularity contest.

When you feed the BPE factory mostly English text, common English chunks win every counting round and get molded into big, comfortable bricks. Underrepresented scripts barely show up in the count, so they're left building whole words out of tiny single-byte studs.

---

## Build & Learn (≤15 Minutes): Run Your Own 30-Line BPE Loop in Colab

Time to watch BPE invent bricks from scratch in your browser. No GPU, no API keys, and **zero tokenizer libraries**—just plain Python running in Google Colab in under two minutes.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/02_bpe/02_bpe_lego_bricks.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click the Play ▶ button) from top to bottom:

* **Step 1 — Load the visual helpers (collapsed):** Click Play once to load the chart-drawing helpers behind the scenes. All plotting boilerplate stays tucked away so you only read what matters.
* **Step 2 — Read the 30-line BPE loop:** Scan the plain-Python merge function. You'll literally see all three steps—count pairs, pick the winner, glue it—right in front of you.
* **Step 3 — Watch 5 merges happen live:** Run it on `"fast faster fastest newer newest"` and watch the merge ladder chart draw right below the cell.
* **Step 4 — Run 45 merges on a paragraph:** Watch the animated Lego-brick compression play live below the cell as the text shrinks from 325 studs to 165 bricks, then inspect the trade-off chart and top 15 bricks BPE invented.
* **Step 5 — Try It Yourself!:** Paste your own line—a piece of cricket commentary, a Hinglish WhatsApp message, or a list of words—tweak the number of merges, and watch BPE build a custom Lego box for *your* words.

---

## The Simple Takeaway

* **AI's front door is a 1994 compression trick:** Byte Pair Encoding builds words out of reusable subword Lego bricks simply by counting which neighbors sit together most often.
* **There's no magic dictionary inside:** Common suffixes (`ing`, `er`) and frequent words (`the`, `chai`) emerge automatically from your training text—which also explains why non-English scripts pay a token tax.
* **Compression trades off against memory:** More merges mean shorter prompts, at the cost of a bigger Lego box—so real LLMs stop around 32K–100K bricks.

> **What's Still Broken?**
> Take a simple sentence like *"Riya paid 500 rupees at the bank."*—BPE cleanly chops it into subword pieces and assigns each piece a fixed integer ID. Look closely at those numbers: mathematically, the ID for `bank` is just an arbitrary barcode with no closer relationship to `paid` or `rupees` than to `banana`. Next time, we replace these meaningless IDs with **Embeddings**—placing every token onto a city map where similar meanings actually live next door to each other.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 3A): Using Embeddings —** *Now that every Lego brick has a number ID, how does AI learn that "chai" and "coffee" live in the same neighborhood? Think of a city map.*
