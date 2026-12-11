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

Nobody pins millions of words on a wall by hand. Instead, the computer draws the map itself by playing a simple game of tug-of-war.

---

## The Big Idea: A Game of Tug-of-War

Imagine tossing word stickers onto a blank board with your eyes closed. At the start, the board is a mess—`money` might land next to `banana`, and `river` might sit beside `rupees`.

Now we teach the computer two tiny rules and repeat them millions of times:

* **Pull friends closer:** Words that belong together (`paid`, `rupees`, and `money`) get nudged closer.
* **Push strangers apart:** Unrelated words (`paid` and `banana`) get nudged farther away.

Watch 8 words go from a random mess to neat neighborhoods in 35 steps:

![How Embedding Models Learn: The Tug-of-War](assets/01_embedding_training_live.gif)
*Caption: All 8 words start in random spots (Step 0). In 35 quick steps, matching words pull together while unrelated ones drift apart—leaving `bank` right between `money` and `river`.*

Nobody told the computer, *"Hey, rupees are a kind of money."* That neighborhood formed purely from playing pull-and-push.

---

## Step 1: Preparing the Data (Making Flashcards)

Before the computer can play, we prepare its study material.

We don't hand it a dictionary or grammar textbook. Instead, we turn real text into millions of flashcards in three simple formats:

![Preparing the Data: Three Flashcard Formats](assets/02_training_data_formats.png)
*Caption: The three flashcard shapes used to train embedding models—simple matching pairs, tricky lookalike traps, and scored pairs.*

* **Best Friends (Pairs):** One question and its matching answer—used at huge web scale.
* **The Tricky Twin (Triplets):** One question, its true match, and one sneaky lookalike trap.
* **The Similarity Meter (Scored Pairs):** Two sentences with a target closeness score from `0.0` to `1.0`.

The real secret is **Flashcard #2 (The Tricky Twin)**.

Teaching a model that Riya's bank payment is different from *"Hot masala chai"* is too easy. Even an untrained model learns that fast.

To make a model sharp, you hand it a **lookalike trap** (called a **hard negative**): a sentence like *"Muddy river bank."* Because it shares the exact word `bank`, the model is forced to read the whole sentence and push that trap away.

---

## Step 2: How the Training Loop Works

Think of an embedding model as a reading machine connected to a giant address book. Every word has a row of numbers holding its spot on the map.

During training, the computer runs four simple steps on repeat:

1. **Blend a sentence into one pin:** Look up each word's row in the address book and average them (often after passing through reading layers) to get one pin for the whole sentence.
2. **Measure distance:** Check whether two pins point in the same direction on the map, on a scale from `-1.0` (opposite) to `+1.0` (identical).
3. **Score the mistake:** Show the model a group of real matches—or in our tiny Colab demo, one true match and one river-bank trap. If the trap fools the model, a referee score (called **contrastive loss**) gives it a penalty.
4. **Nudge the pins:** Pull the query and the true match closer together, and push the trap away. When the model is confused, it tugs hard; once the pins separate, the tug naturally softens.

Watch that exact 20-line pure NumPy loop run on Riya's question:

![Inside the Contrastive Training Loop (20 Lines of Pure NumPy)](assets/03_contrastive_training_curve.png)
*Caption: Left: Training mistakes drop fast over 35 steps. Right: The river-bank trap actually starts ahead (`+0.41` vs. `-0.36`), then the tug-of-war flips them cleanly—pulling the true payment up to `+0.50` and pushing the trap down to `-0.45`.*

Within seconds, the model stops guessing randomly and carves out a clear gap between the real payment sentence and the river-bank trap.

---

## Step 3: What Does the Saved Output Actually Look Like?

Once training finishes, we freeze the model and stop updating any coordinates.

So what is the final file sitting on your laptop or server?

* **A compact model file (often `.safetensors` or `.pt`)** holding all learned weights, paired with a small word-map file (`tokenizer.json`).
* **Easy to fit on a laptop:** Most production embedding models hold `30M` to `500M` numbers—meaning the saved file is roughly **`100 MB` to `2 GB`** on disk.
* **Tiny output per sentence:** When you feed a sentence into this finished model, it doesn't write text back. It hands you one fixed list of `384` to `1,536` numbers (`1.5 KB` to `6 KB` per document)—its permanent address on the map.

You throw away all the flashcards and training penalties. All you keep is this fast, frozen map-maker.

---

## Build & Learn (≤15 Minutes): Train Embeddings in Colab

Time to watch both the tug-of-war animation and the 20-line NumPy training loop run yourself. Everything works in **Google Colab** in under a minute with no GPU or downloads needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/03b_building_embeddings/03b_building_embeddings.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1 — Setup (collapsed):** Hides all chart-drawing code so you only read the clean training steps.
* **Step 2 — Watch Random Pins Organize (GIF):** Runs 35 pull-and-push steps on 8 words and plays the live animation right below the cell.
* **Step 3 — See the 3 Flashcard Formats:** Draws the pair, lookalike trap, and scored-pair cards for *"Riya paid 500 rupees at the bank."*
* **Step 4 — Run the 20-Line NumPy Loop:** Trains from random 4D coordinates without any black-box AI libraries and plots how the true answer beats the river-bank trap.
* **Step 5 — Try It Yourself!:** Swap in your own words, pulls, and pushes to watch a custom map organize itself.

---

## The Simple Takeaway

* **Data is flashcards:** Models learn from matching pairs and sneaky lookalike traps (**hard negatives**), not grammar books.
* **Training is a tug-of-war:** Each step pulls the true match closer, pushes traps away, and softens the tug as the model stops getting fooled.
* **The output is a frozen map-maker:** Once training ends, you keep a compact `100 MB`–`2 GB` file that turns any sentence into map coordinates in milliseconds.

> **What's Still Broken?**
> Even after training a custom map, a sentence is still just a loose bag of pins with no word order. Drop the exact same pins onto the board for *"Riya paid 500 rupees at the bank."* and *"The bank paid Riya 500 rupees."*, and the average of those vectors looks identical—even though who lost the money completely flipped! Next time, we fix that with **Positional Encodings**—clipping numbered seat tags onto every word so the model always knows *who paid whom*.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 4): Positional Encodings —** *Numbered seat tags so "Riya paid the bank" never gets mixed up with "The bank paid Riya."*
