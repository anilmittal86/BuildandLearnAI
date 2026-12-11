BUILD AND LEARN AI · PART 1

# Why AI Is Really Just "What It Reads" (And How It Chops Your Words)

*New here? In [Part 0](../00_Welcome_to_AI/article_0_welcome_to_build_and_learn_ai.md), we saw how machines picked up human-like skills and built a tiny voice-to-Bengali app in Colab.*

<!-- AUTHOR ANECDOTE: Add a 2–3 line personal ML story here before publishing!
Prompts to pick from:
1. A time at work when a model failed on Indian names, Hinglish, or local slang—and you realized it wasn't a "model bug", it was missing from its training data.
2. A moment you saw a teammate spend hours tweaking model settings when the real issue was simply what data the model had read.
-->

You can usually tell what someone reads just by talking to them for five minutes.

A friend who reads finance blogs all day thinks in stock tickers and interest rates. Another who lives on cricket forums talks in pitch conditions and strike rates. Ask the finance friend about yesterday's Ranji match, and they'll just shrug.

Neither of them is smarter than the other. It simply wasn't in their reading diet.

AI models work the exact same way: **you are what you read.**

---

## What "Training Data" Actually Means

Before an AI model can answer a single question, someone has to feed it mountains of text.

Web pages, books, Wikipedia articles, public code, news archives—all of that reading material is called **training data**.

During training, the model doesn't memorize facts like a database. Instead, it picks up patterns from what shows up often, and what rarely appears at all.

So if a model read billions of English articles and only a tiny sliver of Hindi or Bengali, two things happen naturally:

* **Its strengths mirror its reading list:** It writes crisp English and clean Python code because it has seen millions of examples.
* **Its blind spots mirror what was missing:** Local idioms, regional languages, or niche domains feel clumsy because the model barely saw them.

![You Are What You Read: How Big Is LLM Training Data](assets/03_training_data_scale.png)
*Caption: From one WhatsApp message to ~12 trillion tokens—a modern LLM reads roughly 120 million novels worth of text.*

Look at that scale jump. A single WhatsApp message is around 20 pieces of text. Modern language models read around **12 trillion** pieces.

When something reads 120 million novels worth of text, it starts sounding remarkably fluent—until you step outside what it read.

---

## Computers Don't Read Words—They Read Tokens

Here is the catch. You and I read sentences word by word, letter by letter.

A computer chip only understands numbers. You can't feed the word `"samosas"` straight into silicon and expect it to know what to do.

So before an AI model reads *anything*, a small helper tool called a **tokenizer** chops your text into bite-sized chunks called **tokens**.

Sometimes a token is a whole common word. Sometimes it's half a word, a single punctuation mark, or even a space glued onto the front of the next word.

Let's look at one real example from GPT-4's tokenizer:

![How AI Reads One Sentence (Not Word by Word!)](assets/01_token_chunks.png)
*Caption: Our 8-word sentence turns into 14 tokens. Notice how spaces (`·`) stick to the next word, `"samosas"` splits into `sam` + `osas`, and `"unforgettably"` breaks into 4 pieces.*

Look closely at what happened there. That sentence only had 8 English words, yet the AI saw **14 chunks**.

* Common words like `ordered`, `hot`, and `crispy` stayed intact in one piece.
* `"samosas"` wasn't common enough in its reading diet, so it got split into `sam` and `osas`.
* A long word like `"unforgettably"` got chopped into four reusable Lego pieces: `un`, `forget`, `t`, `ably`.

---

## The Hidden "Token Tax" on Non-English Languages

Remember our Bengali translator from Part 0? Here is where training data and tokens collide in the real world.

Because most popular tokenizers learned their chunks mostly from English text, everyday English words get neat single tokens.

Write the **exact same sentence** in Hindi or Bengali, and the tokenizer doesn't recognize whole words anymore. It panics and chops your sentence into tiny, expensive fragments.

Let's test `"Good morning, how are you today?"` across five formats using the exact same tokenizer:

![Same Meaning, Different Token Cost](assets/02_language_token_tax.png)
*Caption: Saying "Good morning, how are you today?" takes 8 tokens in English, 14 in Hinglish (`Subah namaste, aaj aap kaise hain?`), 26 in Hindi (`सुप्रभात, आज आप कैसे हैं?`), and 36 in Bengali (`সুপ্রভাত, আজ আপনি কেমন আছেন?`).*

That gap isn't a tiny detail. It's a **4.5× token tax**.

If you build an AI app for Indian users in Bengali or Hindi, the model has to process three to four times more tokens for the exact same thought—making responses slower and costlier, simply because of what the tokenizer read first.

---

## Build & Learn (≤15 Minutes): Count Tokens in Google Colab

Enough reading—let's run a real tokenizer yourself and watch it chop your own sentences right in your browser.

No Python setup, no GPU, and no API key needed. Everything lives in a ready-to-run **Google Colab** notebook.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/01_training_data_and_tokens/article_1_tokens.ipynb)**

Once it's open, just press **Shift + Enter** (or click the Play ▶ button) on each cell from top to bottom.

### What Each Step in the Notebook Does

*(All the chart-drawing boilerplate is tucked inside a collapsed **Step 1** cell, so you only see the 5–10 lines of real AI code that matter.)*

* **Step 1 — Setup & Chart Helpers (Collapsed):** Click ▶ once to install `tiktoken` and load the plotting helpers behind the scenes. You don't need to read any matplotlib code.

* **Step 2 — Chop one sentence (6 lines):** Loads GPT-4's real tokenizer (`cl100k_base`), chops `sentence` into tokens, prints the count, and draws the pastel token blocks right below the cell.

* **Step 3 — Test the "Language Token Tax" (10 lines):** Runs `enc.encode(text)` on the exact same greeting in English, Python, Hinglish, Hindi, and Bengali, then plots the bar chart comparing their token counts.

* **Step 4 — Plot the training-data scale (1 line):** Draws the log-scale chart from a 20-token WhatsApp message all the way up to 12 trillion tokens.

### Play With It

Inside **Step 2**, change `SAMPLE_SENTENCE` to:
* Your full name or hometown
* A line of Hinglish from your last WhatsApp chat
* A weird made-up word or a long URL

Press **Shift + Enter** on just that cell, and watch the chart redraw with your own words in one second.

---

## The Simple Takeaway

* **You are what you read:** An AI model's strengths, accents, and blind spots come straight from the trillions of tokens it read during training.
* **Tokens aren't words:** Text gets chopped into common chunks before a model ever sees it—spaces, punctuation, and rare words all count.
* **Training mix hits your wallet:** Non-English scripts like Hindi and Bengali often burn 3× to 4.5× more tokens for the exact same meaning.

> **What's Still Broken?**
> Splitting text by spaces works on simple English sentences, but across the entire internet it causes our dictionary to explode into millions of entries—including every typo, plural, and suffix. Worse, the moment our model encounters a name or word it hasn't memorized, it hits an unknown token and goes completely blind. Next time, we solve this with **Byte-Pair Encoding (BPE)**—breaking words into reusable Lego bricks so the model can represent *any* word with a fixed vocabulary.

---

*Next up in Part 2: how AI actually decides where to chop words—like Lego bricks.*

**[Read the full Build and Learn AI series →](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)**
