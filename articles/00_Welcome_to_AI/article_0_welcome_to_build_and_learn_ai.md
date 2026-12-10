# Article 0: What Is AI? (And Why We Are Going to Build Our Way Through It)

For a long time, machines were just metal and wires doing one fixed job. 

If you wanted a machine to know it was raining, you attached a rain sensor. If you wanted it to stop before hitting a wall, you gave it a distance sensor. It couldn’t *understand* anything—it just reacted to a trigger.

Today, something wild has happened. Those same pieces of metal and silicon can now see, hear, talk, think, and take decisions. They are starting to pick up human-like capabilities.

That is really what AI is at its core—teaching machines to handle the messy, everyday things humans do naturally.

![Same Job, Different Brain: Stopping Before an Obstacle — Before AI vs. With AI](images/article_0_sensors_vs_ai.png)

## Why This Series Exists

If you open LinkedIn or X right now, it feels like everyone is an AI expert. Every morning there is a new model, a new acronym, and a new thread making you feel like you’re already behind.

Honestly? Even as a Machine Learning engineer who works in this space every day, it gets exhausting.

Most tutorials make it worse. They throw heavy words at you on day one—*transformers, embeddings, backpropagation, quantization*—until your brain shuts down and you close the tab.

Think of this article as a **trailer for a different kind of series**: **Build and Learn AI**.

Here is my one simple rule: **if I can't explain a concept using a simple, everyday example, I won't put it in.** And in every single article, we will spend less than 30 minutes actually building something small so you get into the habit of working *with* AI, not just reading about it.

## What We Will Build & Learn Together

We are going to go from the absolute basics all the way to running models on your own laptop—one bite-sized piece at a time:

1. **Inputs (Articles 1–4):** How machines turn human language into something they can actually read (tokens, embeddings, and word order).
2. **Building Blocks (Articles 5–14):** The Lego pieces inside modern AI—from attention to stacking a full transformer block.
3. **Architectures (Articles 15–18):** The different "shapes" of AI models (like GPT, BERT, translators, and Mixture of Experts).
4. **Training (Articles 19–22):** How a model learns from its mistakes, gets smarter, and learns to follow human feedback.
5. **Inference (Articles 23–24):** What actually happens when you type a prompt and the model generates an answer.
6. **Compute & Memory (Articles 25–28):** Why AI needs big GPUs, what VRAM actually does, and how model size works.
7. **Efficiency (Articles 29–32):** Clever tricks (like LoRA and quantization) that let you run and fine-tune models without a supercomputer.
8. **The Finale (Article 33):** Tracing one single sentence from start to finish through everything we built.

*(We will keep updating this roadmap as we go along.)*

## Your First 30-Minute Build: Talk in Your Language, Hear It in Bengali

Before we learn a single piece of theory, let’s see that "machines can hear and talk" idea in action. 

For our opener build, we are going to put together a tiny application that listens to your input speech and converts it into another language—**Bengali**.

Here is the simple flow of what we are building:
1. **Listen:** Record a short sentence from your microphone (Speech-to-Text).
2. **Translate:** Pass that text to a lightweight translation model to turn it into Bengali.
3. **Speak (Optional):** Play the Bengali translation back out loud.

![Under the Hood: Your Voice to Bengali in 3 Steps](images/article_0_voice_to_bengali_flow.png)

Notice how this isn't one giant magical brain doing everything. It's three small, focused models passing the baton in a relay race—plus a quick visual chart at the end so you can *see* your voice wave and where the time went.

## How to Run This in Google Colab (No Setup on Your Laptop)

Instead of making you install Python or fight setup errors on your machine, I put the whole build inside a ready-to-run **Google Colab** notebook. Colab is a free Python playground that runs in your browser on Google's computers.

👉 **[Open the Article 0 Colab Notebook](https://colab.research.google.com/github/anilmittal86/BuildandLearnAI/blob/main/articles/00_Welcome_to_AI/notebooks/article_0_voice_to_bengali.ipynb)**

Once you have the notebook open:
1. *(Optional, makes it faster)* Click **Runtime → Change runtime type**, select **T4 GPU**, and hit **Save**.
2. Run each cell from top to bottom with **Shift + Enter** (or click the Play ▶ button).

## What Each Step in the Notebook Does

You don't need to memorize the code—just follow what each block is doing in plain English as you click Play:

* **Step 1 — Install the tools:** Downloads four lightweight Python packages into Colab: `transformers` (to run the AI models), `gTTS` (to speak Bengali out loud), `gradio` (to give you a microphone button in the browser), and `librosa` (to draw your voice wave).

* **Step 2 — Load the models once:** Checks if a free GPU is available, then loads two pre-trained models into memory: `whisper-tiny` to turn your spoken English into text, and Meta's `nllb-200` to translate English into Bengali (`ben_Beng`). Loading them in their own cell means Colab doesn't re-download them every time you speak.

* **Step 3 — Listen, Translate, and Speak:** Wires the three-step relay together inside one function. First, Whisper listens to your recording and writes down the English sentence. Next, NLLB translates that sentence into Bengali script. Finally, `gTTS` turns the Bengali text into a playable `.mp3` audio clip.

* **Step 4 — Visualize & Launch the App:** Plots two quick charts—your actual recorded sound wave and how many seconds each AI step took—so you can *see* what happened under the hood. Then **Gradio** opens a small web app right below the cell with a **Record** button and **Submit** button.

> **Why Gradio?** Because Colab runs on Google's cloud servers and not on your laptop, regular Python audio libraries can't access your microphone. Gradio solves that by giving you a clean browser mic button in one line of code.

### Quick Tips When You Run It

* **Mic permission blocked?** Sometimes your browser blocks microphone access inside Colab's small preview box. Just click the **`https://....gradio.live`** link printed right below the last cell, allow microphone access there, and try again.
* **Want to try another language?** Inside the notebook, swap `"ben_Beng"` for `"hin_Deva"` (Hindi) or `"tam_Taml"` (Tamil), and change `lang="bn"` in `gTTS` to `"hi"` or `"ta"`.

## What You Just Learned (And Built)

* **AI isn't magic—it's pattern learning:** Old machines needed rigid sensor rules. Modern models learn messy human skills like hearing and translating straight from examples.
* **Real AI apps are pipelines:** You didn't build one giant model. You connected three small, specialized models (`Whisper` → `NLLB` → `gTTS`) and watched them pass the baton.
* **Colab is your playground:** You ran real speech and translation models in your browser in under 30 minutes with zero local setup.

You don’t need a PhD, and you don’t need to be a senior developer. All you need is curiosity and 30 minutes to try things out, break them, and see what happens.

In **Article 1**, we start at the very beginning: **Training data and tokens**—why an AI really is "what it reads."

See you in the next one.
