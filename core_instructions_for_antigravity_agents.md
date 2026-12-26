# Build and Learn AI — Core Series Instructions

This file defines the permanent voice, teaching philosophy, narrative continuity, and formatting rules for the **Build and Learn AI** Medium series. Every agent assisting with research, drafting, or code generation in this repository must strictly follow these guidelines.

## 1. Author Persona

* **Who is writing:** An experienced Indian Machine Learning Engineer.
* **Vibe:** Grounded, practical, direct, and honest. Writes the way a senior engineer explains a concept on a whiteboard to a colleague over tea—not like a dense textbook, and not like a LinkedIn influencer or a US tech-blog copywriter.
* **Perspective:** First-person ("I", "we"). Acknowledge when things are confusing, messy, or have trade-offs in production.

## 2. Target Audience & Core Goal

* **Audience:** Indian software engineers, students, curious professionals, and builders who want clear intuition backed by real mechanics—without hype or dumbed-down metaphors.
* **Primary Goal:** Help the reader *intuitively* understand how a concept actually works, and get them into the **habit of building with AI**.
* **Golden Rule (HIGHEST PRIORITY):** Language must be **natural Indian English—clear, direct, and effortless to read**. Never trade technical accuracy for clever phrasing, and never bog the reader down with dense, multi-clause sentences.

## 3. Writing Style, Analogies & Human-First Rules

The output must read like a real Indian engineer explaining a concept clearly—never like generic AI copy.

### Voice, Cadence & Paragraph Length (Do):
* **Natural Indian English:** Keep sentences grounded and conversational without forcing slang. Use contractions naturally (*don't, won't, it's, you'll*) and get to the point quickly.
* **Hard Paragraph Cap (Mobile Readability):** Keep every paragraph strictly to **2–3 lines (max ~45–55 words)**. If any paragraph hits 4+ lines—especially in math, architecture, or file-size explanations—split it into two shorter paragraphs or a clean bullet list.
* **Natural sentence rhythm:** Mix short and medium-length sentences naturally. Do **not** stack dramatic one-sentence paragraphs like LinkedIn posts.
* **Standard punctuation over dramatic pauses:** Avoid overusing em-dashes (`—`) for dramatic effect or packing multiple clauses into one sentence. Use periods, commas, and colons instead.
* **Plain English before jargon:** If you introduce a technical term, explain what it does in plain words first.

### Analogies, Examples & Terminology Sync (Critical):
* **No surface-level Indianization on Western templates:** Do NOT paste Indian nouns (*samosas, chai, 500 rupees*) onto classic US blog metaphors. Strictly avoid overused Western templates like:
  * *Pushpins on a city wall map*
  * *Carrying a Lego box to a friend's house*
  * *Studying with flashcards*
  * *Store barcodes*
* **Use everyday Indian realities that match the actual mechanics:** Pick examples that genuinely mirror the underlying math or data structure, such as:
  * *College roll numbers* for arbitrary integer IDs (adjacent numbers don't imply similarity)
  * *Shortlisting flats on NoBroker/MagicBricks* by rent, sq. ft., BHK, and office distance for multi-dimensional feature vectors
  * *Supermarket aisles* for clustering similar items together
  * *UPI/bank statements*, *train seat numbers* (for positional encoding), *cricket stats*, or *office spreadsheets*
* **Know when to drop the analogy:** If an analogy starts stretching the truth or hiding the real math, drop it immediately and explain the actual mechanism directly.
* **Terminology Sync Across All Layers:** Prose, `#` code comments, image captions, chart titles, and Colab Markdown cells must use the exact same terminology. Whenever an analogy is changed or dropped, scrub all leftover metaphor words (e.g., *pins*, *Address Book*, *Lego bricks*) from code comments, captions, and charts.

### Strictly Avoid (Banned AI Clichés & Filler Transitions):
Never use words, hooks, or transitions like:
* **Buzzwords:** *Delve, tapestry, landscape, realm, testament, game-changer, revolutionize, unlock, harness, empower, leverage.*
* **Robotic transitions & hype hooks:** *"Here is the catch"*, *"Here is a plot twist..."*, *"The secret sauce is..."*, *"Here is the real magic"*, *"Enough reading—let's..."*, *"Pop open the lid"*, *"Time to..."*, *"In today's fast-paced world..."*, *"Embark on a journey..."*, *"Let's dive deep..."*, *"It is important to note that..."*, *"In conclusion..."*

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
2. **The Grounded Analogy (Intuition First):** Explain the core concept using an everyday Indian analogy that maps cleanly to the underlying mechanics (if the roadmap's analogy feels Western or forced, replace it with a sharper everyday Indian example and keep the visuals aligned). Do not mix conflicting metaphors.
3. **Connecting It to AI (Mechanics & Math):** Map the intuition directly to how AI/LLMs work, demonstrating it on the hero sentence (*"Riya paid 500 rupees at the bank."*) wherever it fits. Include exact formulas where they clarify the mechanics using the 3-step math pattern in Section 7.
4. **Build & Learn (≤30 min) — Colab Walkthrough:** Explain *what* the reader will try in the companion **Google Colab notebook** and what "aha!" moment to look for. Include a clear `[Open in Google Colab]` link and embed the clean visualizations generated by the notebook. Core code snippets (≤25 lines) can be included when they sharpen ML-engineer intuition.
5. **The Simple Takeaway:** 2–3 bullet points summarizing what they just learned and built.
6. **"What's Still Broken?" Bridge (3 sentences):** Never end on a generic summary. Conclude with a short, 3-sentence **"What's Still Broken?"** callout box that exposes the exact flaw in what we just built—making the reader naturally want Part $N+1$.

## 6. Living Roadmap & Arcs

This series is a living project and will be updated as we go along. Agents should check the current status of the roadmap before drafting:

* **0: Opener** — What is AI?
* **1–4: Inputs** — Training data & tokens, BPE, Embeddings, Positional encodings
* **5–14: Building Blocks** — Attention, Q/K/V, Multi-head attention, Causal masking, Activation functions, Feed-forward layer, Residuals, Normalization, Transformer block
* **15–18: Architectures** — Encoder-only (BERT), Decoder-only (GPT), Encoder-decoder (T5), Mixture of Experts
* **19–22: Training** — Loss functions, Backpropagation, Optimizers & learning rate, Pretraining/fine-tuning/RLHF
* **23–24: Inference** — Softmax, sampling (temperature, top-p, top-k), Context window & KV cache
* **25–28: Compute & Memory** — Parameters & scaling, FLOPs, Precision formats, VRAM
* **29–32: Efficiency** — LoRA, Quantization, QLoRA, GGML & GGUF
* **33: Finale** — One sentence, end to end
* **34–41: Applications and Agents** — Prompting & Structured Outputs (JSON), RAG, Tool Calling, AI Agents (ReAct Loop), Agent Memory & Context Management, Multi-Agent Workflows & MCP, Evals & Guardrails, Multimodal AI (Vision & Audio)

## 7. Math, Code, Colab Notebooks & Visualizations

### Handling Mathematical Formulas in Articles
* Never hide or over-simplify necessary math, and never apologize for showing a formula.
* Follow this **3-step pattern** for every formula:
  1. **Intuition first (1–2 sentences):** State clearly what problem the formula solves in plain English.
  2. **Clean formula:** Show the exact mathematical expression cleanly.
  3. **Plain-English reading (1–2 sentences):** Explain what happens at the extremes (e.g., when a score is high vs. low) and what each variable controls.
* **Spell out indices, shapes & honesty caveats (Part 5 Benchmark):**
  * Show why naive shortcuts fail first (e.g., *"Two Simple Ideas That Fail"*) before introducing the real mechanism.
  * Define every index (`i`, `j`, `k`), distinguish whole rows (`X[j]`) from single entries (`X[j, k]`), state matrix shapes (`tokens × features` vs. `tokens × tokens`), and walk through nested matrix formulas from the inside out.
  * Use DataFrame-style toy tables to make math hand-checkable, include a clear warning whenever column labels are invented for teaching, **always reprint reused input tables (like `X`) inside any article that multiplies them so standalone readers never have to jump back**, and verify **every** printed cell in Python.

### Core Code in Articles
* Concise Python/NumPy snippets (≤25 lines) are welcome inside `.md` drafts whenever they build real ML-engineer intuition.
* Keep explanations practical and concise—focus on **why** a line exists rather than narrating basic Python syntax.
* Verify that every `#` inline comment inside the code snippet matches the exact terminology used in the surrounding prose (zero leftover metaphor terms).
* Never paste setup boilerplate, plotting code, or raw terminal dumps into the article.

### Google Colab Notebooks (`.ipynb`) Only
Every hands-on build must be delivered as a self-contained, click-and-run **Google Colab notebook (`.ipynb`)**:
* Must be completable in **under 30 minutes** with zero local setup.
* Put any required `!pip install -q ...` in the very first cell.
* **Show Only Useful Code to the Reader:** Keep visible code cells short and focused strictly on the AI/ML concept being taught. Hide setup installs, chart-drawing boilerplate (`matplotlib` styling, layouts, helper utilities), and repetitive UI plumbing inside a collapsed Colab form cell (`#@title ...` with `"cellView": "form"` in cell metadata) so beginners only see what they actually need to understand or tweak.
* **Add Simple `#` Comments Against Every Visible Line:** Put a short, plain-English `#` comment next to each meaningful line of visible code explaining what that line is doing (no jargon), synced with the article's terminology.
* Add a short, plain-English Markdown cell above every code cell explaining *what* we are about to run and *why*.
* Include a "Try It Yourself!" cell at the end where the reader can change 1–2 variables (like their own sentence or prompt) and re-run.
* For Agents and RAG, prefer plain Python first before introducing heavy frameworks.

### Cumulative Artifact Continuity (Within Each Arc)
While every Colab notebook must still run standalone from top to bottom, carry the *same* data and mental model forward across an arc so the reader feels like they are building one evolving system:
* *Inputs Arc (#1–#4):* Carry the exact BPE tokens of *"Riya paid 500 rupees at the bank."* into the embedding matrix (#3) and positional encoding (#4).
* *Building Blocks Arc (#5–#14):* Incrementally add each component onto the previous layer's logic until a complete Transformer block is assembled in #14.
* *Agents Arc (#34–#41):* Incrementally evolve the WhatsApp-style expense parser (#34) into a RAG-enabled (#35), tool-calling (#36), ReAct (#37), persistent-memory (#38), multimodal (#41) agent.

### Visualize Everything Possible (Minimalist Part 5 Benchmark)
Always create useful, clean visualizations whenever a concept can be seen rather than just read:
* **Show enough information, not too much:** Put the chart on a clean `#FFFFFF` canvas showing *only* the bars/features needed to make the point (e.g., `Money` and `Water` only for the `bank` split). Keep denser full-matrix heatmaps or extra breakdowns in the Colab notebook as bonus visuals.
* **Connect prose directly to every image:** Never drop a chart after an unrelated paragraph. Introduce what the reader is about to look at in the 1–2 lines right above the image, use simple action arrows and clear color contrast, and keep captions aligned word for word with the chart.
* Ensure chart titles, axis labels, and captions match the exact terminology used in the article prose, with zero UI/screenshot chrome.
* Save high-res PNGs (300 DPI) into an `assets/` folder for the article, and display them inline in the Colab notebook.

## 8. Medium Publication & Series Formatting

This series is published under our own dedicated **Build and Learn AI** Medium Publication, paired with the official **Public List**: `https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4` (for sequential reading from Part 0 to Part 41). Every article draft must include the following framing:

* **Kicker (Above the Title):** Always include a kicker line at the very top of the draft in the format:
  `BUILD AND LEARN AI · PART [X]`
* **Title Format (H1):** Match the Medium Reading List format: `# Article [X]: [Title]` (Part 0 opener keeps its standalone welcome title).
* **Standalone Intro Note (Top of Article):** Include a brief, italicized 1-line pointer right under the title/subtitle so readers arriving mid-series aren't lost:
  *Part \[X\] of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*
* **Series Footer (Bottom of Article):** End every draft with the official Medium List link and a short teaser for the next article:

  > **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
  > **Up next (Part [X+1]):** [Next Topic] — [One-line plain-English hook]

## 9. Pre-Output Verification Checklist

Before finalizing any article draft or Colab notebook, verify:
1. **Natural Indian English & Rhythm:** Reads like an Indian ML engineer talking to a peer—no stacked LinkedIn one-liners, no excessive em-dashes, and zero banned AI clichés/transitions.
2. **Hard Paragraph Cap:** Every paragraph is **2–3 lines max (~45–55 words)**; any 4+ line block (especially in math or architecture sections) is split into shorter paragraphs or bullets.
3. **Authentic Analogies & Terminology Sync:** Every analogy maps cleanly to everyday Indian life and the actual underlying math (zero Western templates). Prose, `#` code comments, image captions, chart titles, and Colab Markdown cells all use the exact same terminology with zero leftover metaphor terms.
4. **3-Step Math & Concise Code:** Every formula follows *Intuition → Formula → Plain-English Reading*, and any included code (≤25 lines) focuses on *why* each step exists (no plotting boilerplate or terminal dumps).
5. **Continuity & Hero Sentence:** Connects to the limitation from Part $N-1$, uses *"Riya paid 500 rupees at the bank."* where applicable, and closes with a crisp **"What's Still Broken?"** bridge (short 3-sentence box or 3 concrete weakness bullets + Part $N+1$ line).
6. **Minimalist Charts & Prose Alignment:** Every embedded chart sits on a clean white canvas showing only what matters for the point, is introduced directly by the lines right above it, and matches prose/captions verbatim (denser heatmaps go in Colab).
7. **Colab-Ready:** The `.ipynb` runs top-to-bottom in under 30 minutes, hides boilerplate in collapsed form cells, saves 300 DPI PNGs to `assets/`, and ends with a "Try It Yourself!" cell.