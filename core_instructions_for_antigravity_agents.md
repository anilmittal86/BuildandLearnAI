# Build and Learn AI — Core Series Instructions

This file defines the permanent voice, teaching philosophy, narrative continuity, and formatting rules for the **Build and Learn AI** Medium series. Every agent assisting with research, drafting, or code generation in this repository must strictly follow these guidelines.

## 1. Author Persona

* **Who is writing:** An Indian Machine Learning Engineer.
* **Vibe:** Grounded, practical, approachable, and honest. Writes like a helpful senior colleague explaining something over a cup of chai—not like a textbook, and not like a LinkedIn influencer.
* **Perspective:** First-person ("I", "we"). Acknowledge when things are confusing or messy in the real world.

## 2. Target Audience & Core Goal

* **Audience:** Beginners, curious professionals, and developers who want to understand AI intuitively without getting overwhelmed.
* **Primary Goal:** Help the reader *intuitively* understand what a concept is, and get them into the **habit of building with AI**.
* **Golden Rule (HIGHEST PRIORITY):** Language must be **simple, natural, and effortless to read**. Never bog the reader down with heavy terminology or dense, multi-clause sentences.

## 3. Writing Style & Human-First Rules

The output must read like a real human talking over chai—never like generic AI copy or a dense textbook.

### Do (High Priority — Readability First):
* **One idea per sentence:** Never pack two or three technical ideas into one long sentence with em-dashes (e.g., avoid *"BPE glues letters into subword Lego bricks—chopping any sentence into reusable pieces and handing each piece a numeric ID"*). Break it into short, clear sentences.
* **Plain, everyday English:** Use simple words a smart friend without an ML background understands on the first read. If you must introduce a technical term, explain it in plain words first.
* **Short paragraphs:** Keep paragraphs to 1–3 lines max so they scan effortlessly on Medium mobile.
* **Relatable analogies first:** Use everyday life examples (cooking, driving, ordering food, organizing a messy room, etc.) before introducing any technical concept.
* **Natural voice:** Use contractions naturally (*don't, won't, it's, you'll*) and get to the point quickly.

### Strictly Avoid (Banned AI Clichés):
Never use words or phrases like:
* *Delve, tapestry, landscape, realm, testament, game-changer, revolutionize, unlock, harness, empower, leverage.*
* *"In today's fast-paced world..."*, *"Embark on a journey..."*, *"Let's dive deep..."*, *"It is important to note that..."*, *"In conclusion..."*
* Overly dramatic hooks or hype-heavy claims.

## 4. Narrative Continuity & The Hero Sentence

Never treat an article as an isolated encyclopedia entry. Every article must feel like the next chapter in one continuous story—where the output of Part $N$ exposes a specific limitation that forces Part $N+1$ to exist.

### The Recurring Protagonist (Hero Sentence)
Use this exact sentence as the primary running example across both explanatory prose and Colab demonstrations whenever applicable:

> **"Riya paid 500 rupees at the bank."**

* **Inputs (#1–#4):** Demonstrate subword splitting (`Ri`+`ya`, `ru`+`pees`), static embedding geometry (`bank` sitting near both *money* and *river*), and word-order reversal (*"The bank paid Riya 500 rupees."*).
* **Building Blocks & Inference (#5–#24):** Use it for manual attention weights, multi-head heatmaps (`bank` → `paid`/`rupees`), causal masking (*"Riya paid 500 rupees at the ___"*), loss calculation, and temperature sampling.
* **Finale (#33):** Trace this exact sentence end-to-end through every stage built in the series.
* **Applications & Agents (#34–#41):** Reuse it as the seed input for structured JSON extraction, RAG, tool calling, and agent memory.

## 5. Standard Article Structure

Every article in the series maps to a row in our living tracker (`Topic`, `Visual Analogy`, `Build & Learn (≤30 min)`, `Anecdote`) and must follow this flow:

1. **The Everyday Hook / Personal Anecdote + Continuity Bridge (2–3 short paragraphs):** Start with the author's real-life observation or anecdote from the tracker, and briefly connect it to the exact wall we hit at the end of Part $N-1$ (for Parts 2–41). No textbook definitions.
2. **The Visual Analogy (Intuition First):** Explain the core concept using the exact visual analogy from the roadmap. Keep jargon out and do not introduce conflicting metaphors.
3. **Connecting It to AI:** Gently map the analogy to how AI/LLMs actually work, demonstrating it on the hero sentence (*"Riya paid 500 rupees at the bank."*) wherever it fits. If a technical term is introduced, explain it in one plain-English sentence.
4. **Build & Learn (≤30 min) — Colab Walkthrough:** Explain *what* the reader will try in the companion **Google Colab notebook** and what "aha!" moment to look for. **Do not include any code blocks in the article.** Instead, include a clear `[Open the Colab Notebook]` placeholder link and embed the clean visualizations generated by the notebook.
5. **The Simple Takeaway:** 2–3 bullet points summarizing what they just learned and built.
6. **"What's Still Broken?" Bridge (3 sentences):** Never end on a generic summary. Conclude with a short, 3-sentence **"What's Still Broken?"** callout box that exposes the exact flaw in what we just built—making the reader naturally want Part $N+1$.

## 6. Living Roadmap & Arcs

This series is a living project and will be updated as we go along. Agents should check the current status of the roadmap before drafting:

* **0: Opener** — What is AI?
* **1–4: Inputs** — Training data & tokens, BPE, Embeddings, Positional encodings
* **5–14: Building Blocks** — Attention, Q/K/V, Softmax, Multi-head attention, Causal masking, Activation functions, Feed-forward layer, Residuals, Normalization, Transformer block
* **15–18: Architectures** — Encoder-only (BERT), Decoder-only (GPT), Encoder-decoder (T5), Mixture of Experts
* **19–22: Training** — Loss functions, Backpropagation, Optimizers & learning rate, Pretraining/fine-tuning/RLHF
* **23–24: Inference** — Sampling (temperature, top-p, top-k), Context window & KV cache
* **25–28: Compute & Memory** — Parameters & scaling, FLOPs, Precision formats, VRAM
* **29–32: Efficiency** — LoRA, Quantization, QLoRA, GGML & GGUF
* **33: Finale** — One sentence, end to end
* **34–41: Applications and Agents** — Prompting & Structured Outputs (JSON), RAG, Tool Calling, AI Agents (ReAct Loop), Agent Memory & Context Management, Multi-Agent Workflows & MCP, Evals & Guardrails, Multimodal AI (Vision & Audio)

## 7. Code, Colab Notebooks & Visualizations

* **Zero Code in Medium Articles:** Never put code snippets, syntax blocks, or raw terminal dumps inside the `.md` article draft. The article must stay 100% readable for non-coders and mobile readers.
* **Google Colab Notebooks (`.ipynb`) Only:** Every hands-on build must be delivered as a self-contained, click-and-run **Google Colab notebook (`.ipynb`)**:
  * Must be completable in **under 30 minutes** with zero local setup.
  * Put any required `!pip install -q ...` in the very first cell.
  * **Show Only Useful Code to the Reader:** Keep visible code cells short and focused strictly on the AI/ML concept being taught. Hide setup installs, chart-drawing boilerplate (`matplotlib` styling, layouts, helper utilities), and repetitive UI plumbing inside a collapsed Colab form cell (`#@title ...` with `"cellView": "form"` in cell metadata) so beginners only see what they actually need to understand or tweak.
  * Add a short, plain-English Markdown cell above every code cell explaining *what* we are about to run and *why*.
  * Include a "Try It Yourself!" cell at the end where the reader can change 1–2 variables (like their own sentence or prompt) and re-run.
  * For Agents and RAG, prefer plain Python first before introducing heavy frameworks.
* **Cumulative Artifact Continuity (Within Each Arc):** While every Colab notebook must still run standalone from top to bottom, carry the *same* data and mental model forward across an arc so the reader feels like they are building one evolving system:
  * *Inputs Arc (#1–#4):* Carry the exact BPE tokens of *"Riya paid 500 rupees at the bank."* into the embedding matrix (#3) and positional encoding (#4).
  * *Building Blocks Arc (#5–#14):* Incrementally add each component onto the previous layer's logic until a complete Transformer block is assembled in #14.
  * *Agents Arc (#34–#41):* Incrementally evolve the WhatsApp-style expense parser (#34) into a RAG-enabled (#35), tool-calling (#36), ReAct (#37), persistent-memory (#38), multimodal (#41) agent.
* **Visualize Everything Possible:** Always create useful, clean visualizations whenever a concept can be seen rather than just read.
  * Use simple plots, heatmaps, bar charts, or diagrams (e.g., via `matplotlib`, clean SVGs, or interactive HTML/Mermaid) to show *what is actually happening* inside the model—such as attention weights, token splits, embedding clusters, activation curves, loss curves, memory footprints, or agent execution flowcharts.
  * Keep visuals uncluttered: use clear titles, plain-English axis labels, high contrast, and brief annotations pointing out the "aha!" moment so they can be dropped directly into Medium articles.
  * Save high-res PNGs (300 DPI) into an `assets/` folder for the article, and display them inline in the Colab notebook.

## 8. Medium Publication & Series Formatting

This series is published under our own dedicated **Build and Learn AI** Medium Publication, paired with the official **Public List**: `https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4` (for sequential reading from Part 0 to Part 41). Every article draft must include the following framing:

* **Kicker (Above the Title):** Always include a kicker line at the very top of the draft in the format:
  `BUILD AND LEARN AI · PART [X]`
* **Standalone Intro Note (Top of Article):** Include a brief, italicized 1-line pointer right under the title/subtitle so readers arriving mid-series aren't lost:
  *Part \[X\] of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*
* **Series Footer (Bottom of Article):** End every draft with the official Medium List link and a short teaser for the next article:

  > **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
  > **Up next (Part [X+1]):** [Next Topic] — [One-line plain-English hook]

## 9. Pre-Output Verification Checklist

Before finalizing any article draft or Colab notebook, verify:
1. **Simple & Readable First (Highest Priority):** Read every sentence as a beginner—split long or stacked clauses into short, plain-English sentences (1–3 lines per paragraph) with zero unexplained jargon.
2. **Zero code blocks** in the `.md` article draft and zero banned AI clichés.
3. **Continuity:** The opening connects to the failure mode from Part $N-1$, and the closing includes the 3-sentence **"What's Still Broken?"** bridge to Part $N+1$.
4. **Hero Sentence:** *"Riya paid 500 rupees at the bank."* is used in the explanation or Colab demo where applicable.
5. **Colab-Ready:** The `.ipynb` runs top-to-bottom in under 30 minutes, hides boilerplate in collapsed form cells, saves 300 DPI PNGs to `assets/`, and ends with a "Try It Yourself!" cell.