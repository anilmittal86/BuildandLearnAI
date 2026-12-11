BUILD AND LEARN AI · PART 3B

# How Embedding Models Are Built (From Random Pins to a City Map)

*Part 3B of Build and Learn AI — a companion to [Part 3A (Embeddings)](../03a_using_embeddings/article_3a.md), or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

<!-- AUTHOR ANECDOTE: Add a 2–3 line personal ML reflection here before publishing!
Prompts to pick from:
1. A time an off-the-shelf embedding model failed on your domain data until you collected 200 hard negatives and fine-tuned it in 20 minutes.
2. Why seeing contrastive loss pull matching documents together for the first time feels way simpler than people expect from the papers.
-->

In [Part 3A](../03a_using_embeddings/article_3a.md), we saw a city map of words in action. We asked about Riya's spending, and the map picked *"Riya paid 500 rupees at the bank."* right above a tricky sentence about a river bank.

That brings up the big question: **who actually drew that map?**

Nobody pins millions of words on a wall by hand. Instead, the model draws the map itself by playing a simple **tug-of-war**.

---

## The Tug-of-War: Pull Matches, Push Mismatches

When training starts, the model knows nothing. Every word gets dropped onto a **random spot** on the map.

Then we show the model real examples and run two simple rules over and over:

* **Pull together:** Words that belong together (`paid`, `rupees`, and `money`) get pulled closer.
* **Push apart:** Unrelated words (`paid` and `banana`) get nudged farther away.

Watch 8 words go from random chaos to clean neighborhoods in 35 steps:

![How Embedding Models Learn: The Tug-of-War](assets/01_embedding_training_live.gif)
*Caption: All 8 words start in random spots (Step 0). In 35 quick steps, matching words pull together while unrelated ones drift apart—leaving `bank` right between `money` and `river`.*

Nobody wrote a rule saying *"put rupees next to money."* That neighborhood formed purely from the pull-and-push game.

---

## What Training Data Actually Looks Like

To train a model on full sentences instead of single words, we don't feed it grammar rules. We feed it examples in three simple shapes:

![What Training Data Actually Looks Like (3 Formats)](assets/02_training_data_formats.png)
*Caption: The three data shapes used to train embedding models—simple pairs for scale, lookalike traps for sharp accuracy, and scored pairs for subtle shades of meaning.*

Look closely at **Format 2 (Triplets with Hard Negatives)**. That's where real quality comes from.

Pushing *"Hot masala chai"* away from Riya's bank question is easy—even a beginner model knows those don't match.

The real secret is feeding the model a **lookalike trap** (called a **hard negative**): a sentence like `"Muddy river bank"` that uses the exact same word `bank`, and teaching the model to push *that* trap away.

---

## Inside the Training Loop

Teams rarely start from zero. They take a base language model that already reads basic English, blend all word pins in a sentence into **one sentence pin**, and run a quick loop:

1. **Pick a small batch:** Grab, say, 32 matching `(question, true answer)` pairs at once.
2. **Use the rest as free traps:** Each question pulls its true answer closer while pushing away the other 31 answers in that batch—plus any lookalike traps you added.
3. **Score the mistake and nudge:** Whenever a wrong sentence scores too high, a score (called **contrastive loss**) nudges the pins so the true match moves toward `+1.0` and the trap drops below `0`.

Watch that happen in a real PyTorch run on Riya's question:

![Inside Real Contrastive Training (PyTorch Simulation)](assets/03_contrastive_training_curve.png)
*Caption: Left: Training mistakes drop fast over 55 steps. Right: The query starts confused, then pulls *"Riya paid 500 rupees..."* up to `0.51` while pushing *"Muddy river bank"* down to `-0.63`.*

In seconds, the model stops guessing randomly and puts a huge gap between the real payment sentence and the river-bank trap.

---

## Build & Learn (≤15 Minutes): Train Embeddings in Colab

Time to watch both the tug-of-war animation and the PyTorch loop run yourself. Everything works in **Google Colab** in under a minute with no GPU or downloads needed.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/03b_building_embeddings/03b_building_embeddings.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1 — Setup (collapsed):** Hides all chart-drawing code so you only see the clean training steps.
* **Step 2 — Watch Random Pins Organize (GIF):** Runs 35 pull-and-push steps on 8 words and plays the live animation right below the cell.
* **Step 3 — See the 3 Data Formats:** Shows the pair, lookalike trap, and scored-pair examples for *"Riya paid 500 rupees at the bank."*
* **Step 4 — Run Real PyTorch Training:** Runs 55 quick training steps and plots how the right answer separates from the river-bank trap.
* **Step 5 — Try It Yourself!:** Swap in your own words, pulls, and pushes to watch a custom map organize itself.

---

## The Simple Takeaway

* **Embeddings learn by tug-of-war:** Words start random; millions of small steps pull matches closer and push mismatches apart.
* **Lookalike traps make models sharp:** Training on tricky sentences that share keywords (like `"muddy river bank"`) teaches context instead of simple keyword matching.
* **Batches give free negatives:** Every other answer in a training batch acts as an instant mismatch to push away.

> **What's Still Broken?**
> Even after training a custom map, a sentence is still just a loose bag of pins with no word order. Drop the exact same pins onto the wall for *"Riya paid 500 rupees at the bank."* and *"The bank paid Riya 500 rupees."*, and the list of pins looks identical—even though who lost the money completely flipped! Next time, we fix that with **Positional Encodings**—clipping numbered seat tags onto every word so the model always knows *who paid whom*.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 4): Positional Encodings —** *Numbered seat tags so "Riya paid the bank" never gets mixed up with "The bank paid Riya."*
