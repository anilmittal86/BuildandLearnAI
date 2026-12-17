BUILD AND LEARN AI · PART 1

# Why AI Only Knows What It Reads (And How Text Turns Into Tokens)

*Part 1 of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

In [Part 0](../00_Welcome_to_AI/article_0_welcome_to_build_and_learn_ai.md), we wired up three small models in Colab to convert spoken English into Bengali audio. That demo showed one clear thing about modern AI: nobody hardcoded Bengali grammar rules into those models. They picked up the language directly from examples.

Once you ship an AI feature to real users, though, that reliance on examples shows up quickly. Whenever a model handles standard Python or US English cleanly, then stumbles on an Indian name, a Hinglish support chat, or a regional script, the first instinct is usually to tweak the prompt or blame the model settings. Most of the time, the issue started long before you wrote that prompt.

Two things decide how well a language model handles your text: what it read during training, and how a small preprocessing step chops your words into pieces before the model ever sees them.

---

## What You Read Shapes What You Know

You can usually tell what someone reads just by talking to them for five minutes. A friend who follows stock markets all day thinks in Sensex moves, repo rates, and quarterly earnings. Another friend who lives on cricket forums talks about pitch conditions, strike rates, and Ranji Trophy form.

Ask the market regular about yesterday's Ranji match, and they'll draw a blank. It isn't a question of intelligence; it simply wasn't in what they read. Language models behave the exact same way. During training, a model doesn't memorize facts in a searchable database. It adjusts billions of internal numbers based on which patterns appear millions of times in its **training data** (the massive mix of web pages, books, Wikipedia articles, public code, and news archives fed to it before release), and which ones barely show up at all.

Before a model can learn from any of that text, it runs into a basic constraint: computers only do math on numbers, not raw strings. You can't multiply matrices on a word like `"rupees"` or `"नमस्ते"` directly. Every piece of text has to pass through a **tokenizer**, a tool that splits text into chunks called **tokens** and swaps each chunk for an integer ID from a fixed lookup table.

Think of those IDs like college roll numbers. Roll number `41` and roll number `42` don't mean two students share the same marks or background; they are just row numbers in a register. Token IDs work the same way. They only tell the model which row to look up in its table.

Even choosing what enters that register involves a sharp engineering trade-off. Give every whole word its own roll number, and your dictionary swells into millions of entries once you count typos, plurals, URLs, and regional spellings, while still failing on any brand-new word. Give every single character its own roll number, and the dictionary stays tiny, yet a simple paragraph stretches into thousands of tiny steps for the model to process. Modern models settle in the middle with **subword tokens**: frequent words stay intact in one piece, while rarer words split into smaller chunks that appear often enough across the training text.

---

## How Big Is Modern Training Data?

When engineers say an AI model has read a lot of text, the scale is easy to underestimate. A single WhatsApp message is roughly 20 tokens, a Medium article is around 1,500 tokens, and a full novel is about 100,000 tokens.

Modern large language models train on roughly **12 trillion tokens**, which works out to around 120 million novels worth of text.

![You Are What You Read: How Big Is LLM Training Data](assets/03_training_data_scale.png)
*Caption: From one WhatsApp message to ~12 trillion tokens. A modern LLM trains on roughly 120 million novels worth of text.*

At that scale, a model gets very comfortable with whatever dominated those trillions of tokens, such as standard English prose and popular programming languages like Python. At the same time, if regional Indian languages, local idioms, or Hinglish chats made up only a tiny fraction of that mix, the model will naturally be weaker there.

---

## How a Tokenizer Actually Splits a Sentence

To see what a model actually receives, let's pass our running example through GPT-4's real tokenizer (`cl100k_base`). Here is what happens to the 7-word sentence **"Riya paid 500 rupees at the bank."**:

```text
Chunks : ['R', 'iya', ' paid', ' ', '500', ' ru', 'pees', ' at', ' the', ' bank', '.']
IDs    : [ 49, 80574,    7318, 220,  2636, 11369,  82400,   520,    279,    6201,  13]
```

Those 7 everyday words turned into **11 tokens**. Common English words like `paid`, `at`, `the`, and `bank` stayed intact as single tokens (with the leading space glued onto the front), and each got its own integer roll number.

Notice what didn't stay whole: an everyday Indian name like `Riya` got split into `R` and `iya`, and `rupees` split into `ru` and `pees`. Try the same structure with `"John paid 500 dollars at the bank."`, and the exact same tokenizer needs only **9 tokens**, because `John` and `dollars` appeared often enough in its training text to earn single entries in the vocabulary.

We see the exact same behavior in our Colab chart on the sentence `"I ordered 2 hot samosas, unforgettably crispy!"`:

![How AI Reads One Sentence (Not Word by Word!)](assets/01_token_chunks.png)
*Caption: An 8-word sentence turns into 14 tokens. Spaces (`·`) attach to the front of the next word, `"samosas"` splits into `sam` + `osas`, and `"unforgettably"` breaks into four pieces.*

Three small details in that chart explain how tokenizers behave in practice:

* **Spaces aren't thrown away:** That leading dot (`·`) shows the space glued onto the front of `ordered`, `hot`, `sam`, `un`, and `crispy`. Before numbers like `2`, the space sits in its own token.
* **Common English stays whole:** Words like `ordered`, `hot`, and `crispy` show up so often in English text that they stay single tokens.
* **Uncommon or long words split up:** Because `samosas` appeared less often in the tokenizer's training mix, it splits into `sam` and `osas`. Longer words like `unforgettably` break into four smaller pieces (`un`, `forget`, `t`, `ably`) that the model can reuse across thousands of other words.

---

## Why Indian Languages Pay a Hidden Token Tax

Remember our Bengali translation app from Part 0? Here is where training data balance turns into a real engineering cost.

When we pass `"Good morning, how are you today?"` through the exact same GPT-4 tokenizer across five formats, the token counts jump sharply:

![Same Meaning, Different Token Cost](assets/02_language_token_tax.png)
*Caption: Writing "Good morning, how are you today?" takes 8 tokens in English, 11 in Python, 14 in Hinglish (`Subah namaste, aaj aap kaise hain?`), 26 in Hindi (`सुप्रभात, आज आप कैसे हैं?`), and 36 in Bengali (`সুপ্রভাত, আজ আপনি কেমন আছেন?`).*

That gap between 8 tokens in English and 36 in Bengali is a **4.5× token tax** for the exact same meaning. To see why non-English scripts inflate so quickly, it helps to separate two things: how many raw bytes a script needs on disk, and how efficiently the tokenizer packs those bytes into chunks.

```text
Total Tokens = Total UTF-8 Bytes / Average Bytes per Token
```

Two factors push `Total Tokens` up at the same time for Indian scripts. First, standard English letters take **1 byte** each in UTF-8, while Devanagari and Bengali characters take **3 bytes** each, so that 28-character Bengali greeting already weighs 72 bytes compared to 32 bytes in English. Second, because `cl100k_base` built its vocabulary mainly from English text, English averages **4.0 bytes per token** (whole words pack into one ID), whereas Bengali drops to **2.0 bytes per token** because the tokenizer falls back to tiny raw-byte fragments.

In production, API bills, context limits, and response times all scale with `Total Tokens`. Serving users in Hindi or Bengali with an English-heavy tokenizer doesn't just risk weaker fluency; it takes 3× to 4.5× more tokens to process the exact same thought.

---

## Build & Learn (≤15 Minutes): Count Tokens in Google Colab

Seeing your own sentences split token by token makes this click right away. Everything runs in a ready-to-use **Google Colab** notebook in your browser, with no Python installation, GPU, or API key required.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/01_training_data_and_tokens/article_1_tokens.ipynb)**

Once the notebook opens, press **Shift + Enter** (or click the Play ▶ button) on each cell from top to bottom. All chart-drawing boilerplate is hidden inside the collapsed **Step 1** form cell, so you only see the short tokenizer code that matters.

* **Step 1: Setup & Chart Helpers (Collapsed):** Click ▶ once to install `tiktoken` and load the plotting functions in the background.
* **Step 2: Chop One Sentence Into Tokens:** Loads GPT-4's `cl100k_base` tokenizer, encodes `sentence` into token IDs, decodes each ID back into its text chunk, and plots the token blocks below the cell.
* **Step 3: Compare Five Languages Side by Side:** Runs `enc.encode(text)` on the same greeting in English, Python code, Hinglish, Hindi, and Bengali, prints the counts, and draws the comparison bar chart.
* **Step 4: Plot Training Data Scale:** Generates the log-scale chart comparing a 20-token WhatsApp message against 12 trillion training tokens.

### Try It Yourself in Step 2

Change `sentence` in **Step 2** and re-run just that cell to see how the tokenizer handles your own inputs:

* Test our running example: `"Riya paid 500 rupees at the bank."`
* Try your own full name, hometown, or a Hinglish line from WhatsApp
* Paste a URL or a made-up word and check how many pieces it turns into

---

## The Simple Takeaway

* **Training mix defines fluency and blind spots:** Language models learn statistical patterns from trillions of tokens, so they handle frequent patterns well and stumble where coverage was thin.
* **Tokens are subword chunks with roll-number IDs:** Text isn't read word by word; it is split into reusable pieces mapped to arbitrary integer indices before reaching the model.
* **Script and training bias hit cost and speed:** English stays compact (~4 bytes per token), while Hindi and Bengali can burn 3× to 4.5× more tokens for the exact same meaning.

> **What's Still Broken?**
> So far, we treated the tokenizer as a black box that somehow knew to split `Riya` into `R` + `iya` and `rupees` into `ru` + `pees` without crashing on unseen words. We still haven't seen how an algorithm actually builds that chunk table from raw training text without letting the dictionary explode or shrinking everything down to single letters. In Part 2, we open that black box and write **Byte Pair Encoding (BPE)** from scratch in 30 lines of Python to see how those subword chunks are learned automatically.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 2):** Byte Pair Encoding (BPE) — How a 30-line counting loop from 1994 builds a subword vocabulary directly from training text.
