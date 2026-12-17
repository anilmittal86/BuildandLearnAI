BUILD AND LEARN AI · PART 0

# What Is AI? (And Why We Will Build Our Way Through It)

*Part 0 of Build and Learn AI — you can read this on its own, or start from the [Build and Learn AI Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4).*

For decades, machines were built around rigid triggers. If you wanted a system to detect rain, you wired up a moisture sensor. If you wanted an automated trolley to stop before hitting a wall, you attached a distance sensor with a fixed cutoff like `distance < 1m`. The machine didn't understand what sat in front of it. It only reacted to a raw threshold, braking just as hard for a dry leaf blowing past as for a concrete wall.

Modern AI changes how machines handle that exact same job. Instead of relying only on hard-coded rules written by an engineer, a model reads camera frames, audio waves, or raw text and learns patterns directly from examples. That lets software handle the messy, ambiguous inputs humans navigate every day, from recognizing speech to spotting context in a sentence.

![Same Job, Different Brain: Stopping Before an Obstacle — Before AI vs. With AI](images/article_0_sensors_vs_ai.png)
*Caption: Classical software follows a fixed threshold rule (`if distance < 1m`). An AI model learns from examples to tell a wall or child apart from a passing leaf.*

---

## Why I Started This Series

If you open LinkedIn or X on any weekday morning, there is another model release, another paper benchmark, and another acronym thread making you feel behind. Even as a Machine Learning engineer working with these tools daily, the pace can get noisy fast.

Most introductory tutorials make the learning curve steeper than it needs to be. They throw terms like *transformers, embeddings, backpropagation,* and *quantization* at you on day one without showing what problem each piece actually solves in code.

This series, **Build and Learn AI**, takes a different approach. If I can't explain a mechanism in plain language and map it directly to the underlying numbers or code, I leave it out. And in every single part, we spend under 30 minutes running a focused Google Colab build so you understand AI by working with it, not just reading summaries.

---

## What We Will Build Together

We work our way from how text first enters a model all the way to running models efficiently and building agent workflows:

1. **Inputs (Articles 1–4):** How machines turn raw text into numbers they can compute on, covering training data, tokenization, BPE, embeddings, and positional encodings.
2. **Building Blocks (Articles 5–14):** The core layers inside a modern Transformer, from attention and softmax to feed-forward networks, residuals, and normalization.
3. **Architectures (Articles 15–18):** How those blocks assemble into encoder-only (BERT), decoder-only (GPT), encoder-decoder (T5), and Mixture of Experts models.
4. **Training (Articles 19–22):** How models measure error with loss functions, update weights via backpropagation, tune optimizers, and align with human feedback.
5. **Inference (Articles 23–24):** What happens at runtime when a model samples tokens, manages its context window, and reuses key-value caches.
6. **Compute and Memory (Articles 25–28):** Why models need GPUs, how parameter counts translate to FLOPs, and what precision formats do to VRAM usage.
7. **Efficiency (Articles 29–32):** Techniques like LoRA, quantization, QLoRA, and GGUF that let you run and fine-tune models on consumer hardware.
8. **End-to-End Finale (Article 33):** Tracing one single sentence step by step through every layer we built.
9. **Applications and Agents (Articles 34–41):** Applying these models in production through structured JSON outputs, RAG, tool calling, ReAct loops, memory, MCP, evals, and multimodal pipelines.

---

## Your First 30-Minute Build: Speech to Bengali

Before touching any theory, let's see modern pattern-learning models pass data across a real pipeline. For this opener, we wire up a small application in Google Colab that records spoken English from your microphone, translates it into Bengali text, and optionally reads the Bengali translation aloud.

Here is the three-stage relay inside the notebook:

1. **Listen:** `whisper-tiny` converts your recorded voice audio into English text.
2. **Translate:** Meta's `nllb-200` converts that English sentence into Bengali script.
3. **Speak:** `gTTS` synthesizes a playable `.mp3` audio clip in Bengali.

![Under the Hood: Your Voice to Bengali in 3 Steps](images/article_0_voice_to_bengali_flow_v1.png)
*Caption: Instead of one giant do-everything system, practical AI apps chain small, specialized models in a clean pipeline.*

Notice the architecture pattern right away: you don't train or rely on one massive model to do everything. Three small, specialized models pass the baton in order, while a quick plotting helper draws your sound wave and measures how many seconds each step took.

---

## Build & Learn (≤30 Minutes): Run It in Google Colab

Rather than making you configure Python audio drivers or package versions on your laptop, the entire opener sits in a click-and-run **Google Colab** notebook running on Google's cloud servers.

👉 **[Open in Google Colab](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/00_Welcome_to_AI/notebooks/article_0_voice_to_bengali.ipynb)**

Once the notebook opens, *(optional for faster speed)* choose **Runtime → Change runtime type → T4 GPU**, then press **Shift + Enter** (or click Play ▶) from top to bottom:

* **Step 1: Setup & Helpers (collapsed):** Installs `transformers`, `gTTS`, `gradio`, and `librosa`, and hides chart-plotting boilerplate inside a collapsed form cell.
* **Step 2: Load the Models Once:** Checks whether a GPU or CPU is active, then loads `whisper-tiny` and `nllb-200` into memory once so Colab doesn't re-download weights on every recording.
* **Step 3: Connect Listen, Translate, and Speak:** Runs the pipeline end to end and launches a **Gradio** browser widget with a microphone button (`gradio.live` link) because Colab runs on cloud servers that can't access your local mic directly.

### Quick Tips When You Run It
* **Browser blocked the mic?** Open the printed `https://....gradio.live` link directly in a new tab, grant microphone permission, record your sentence, and hit **Submit**.
* **Want to test another Indian language?** Change `"ben_Beng"` in Step 3 to `"hin_Deva"` (Hindi) or `"tam_Taml"` (Tamil), and set `lang="hi"` or `lang="ta"` in `gTTS`.

---

## The Simple Takeaway

* **AI learns patterns instead of rigid rules:** Old systems break outside pre-written conditions like `distance < 1m`, whereas trained models handle noisy audio, images, and text from examples.
* **Practical AI apps are pipelines:** Real products rarely depend on a single monolithic model. They connect focused models like `Whisper → NLLB → gTTS` cleanly.
* **Learning happens by building:** Running small models end to end in Colab strips away the hype and turns abstract ideas into mechanics you can measure.

> **What's Still Broken?**
> Our Bengali translator works straight out of the box, yet we treated every model inside it as a black box. Look closer at the translation model (`nllb-200`): nobody programmed Bengali grammar into it by hand, and computers still cannot compute matrix math directly on raw characters like `"rupees"` or `"শুভ"`. In Part 1, we look at how training data shapes what a model knows and how a tokenizer converts messy text into integer IDs.

---

> **Read the full series:** [Build and Learn AI — Complete Reading List](https://medium.com/@anil_iitkgp/list/build-and-learn-ai-7b9b5b66b5e4)
> **Up next (Part 1):** Training Data and Tokens — Why AI models only know what they read, and how text turns into subword IDs.
