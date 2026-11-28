<div align="center">

<img src="https://capsule-render.vercel.app/api?type=venom&color=0:0f0c29,50:6d28d9,100:8b5cf6&height=230&section=header&text=Quote%20Generator&fontSize=70&fontColor=ffffff&animation=scaleIn&fontAlignY=42&desc=Where%20words%20meet%20neural%20networks&descAlignY=66&descSize=18" width="100%" alt="Quote Generator banner" />

<a href="https://git.io/typing-svg">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&duration=3500&pause=1000&color=8B5CF6&center=true&vCenter=true&width=760&lines=Type+a+seed.+Pick+a+model.+Get+a+quote;RNN+%C2%B7+LSTM+%C2%B7+GRU+compared+on+3%2C038+quotes;85%2C271+training+sequences+%C2%B7+100+epochs+%C2%B7+Streamlit+app" alt="Typing animation" />
</a>

**A next-word prediction project: three recurrent neural networks (Vanilla RNN, LSTM, GRU) trained on 3,038 quotes, and a web app that writes a new quote from your seed text.**

<p>
  <a href="https://vani-verse-vault-quill-studio.onrender.com/"><img src="https://img.shields.io/badge/🚀_Live_Demo-Open_App-8b5cf6?style=for-the-badge&labelColor=0b1020" alt="Live Demo" /></a>
  <a href="https://github.com/Adarsh-SSingh/Quote-Predictor"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" /></a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/Deployed_on-Render-46E3B7?style=flat-square&logo=render&logoColor=black" alt="Render" />
</p>

<p>
  <img src="https://img.shields.io/badge/Quotes-3%2C038-8b5cf6?style=flat-square" alt="Quotes" />
  <img src="https://img.shields.io/badge/Training_sequences-85%2C271-00B8D4?style=flat-square" alt="Training sequences" />
  <img src="https://img.shields.io/badge/Models-RNN_%C2%B7_LSTM_%C2%B7_GRU-FF2E63?style=flat-square" alt="Models" />
</p>

</div>

---

## 📌 Overview

Predicting the next word is the core task behind language models. This project builds it from scratch with recurrent networks: clean a quotes dataset, turn every quote into many "words so far → next word" training examples, train three architectures on the same data, and let a user pick one to generate text word by word.

The project covers the full workflow: text cleaning → tokenization → sequence building → training and comparing three models → saved model files → a deployed Streamlit web app.

---

## 📸 Screenshots

<table>
  <tr>
    <td width="50%" align="center">
      <b>🖥️ App Interface</b><br/><br/>
      <img src="./assets/screenshot1.png" alt="Quote Generator interface" width="100%" />
    </td>
    <td width="50%" align="center">
      <b>✨ Generated Quote</b><br/><br/>
      <img src="./assets/screenshot2.png" alt="Generated quote" width="100%" />
    </td>
  </tr>
</table>

---

## ✨ Features

- **Seed text input:** type the start of a quote (for example, *"the purpose of life is"*).
- **Model selection:** switch between Vanilla RNN, LSTM and GRU and compare their output on the same seed.
- **Length control:** choose how many words to generate.
- **Responsive dark UI:** a glassmorphism theme with gradients, working on desktop and mobile.

---

## 🧠 Models

All three models share the same structure and differ only in the recurrent layer.

| Model | Recurrent layer | Idea |
|:-----:|:----------------|:-----|
| 🔵 **Vanilla RNN** | `SimpleRNN(128)` | Simplest recurrent cell, fastest to run |
| 🟣 **LSTM** | `LSTM(128)` | Gated memory, designed for longer dependencies |
| 🩷 **GRU** | `GRU(128)` | Fewer gates than LSTM, lighter to train |

```text
┌─────────────────────────────────────────┐
│  Embedding Layer                        │
│  vocab_size = 10,000  →  dim = 50       │
└──────────────────┬──────────────────────┘
                   │
┌──────────────────▼──────────────────────┐
│  LSTM / GRU / SimpleRNN                 │
│  units = 128                            │
└──────────────────┬──────────────────────┘
                   │
┌──────────────────▼──────────────────────┐
│  Dense Layer                            │
│  units = 10,000  →  softmax             │
└─────────────────────────────────────────┘
```

---

## 🔄 Training Pipeline

| Step | What was done |
|---|---|
| **Data** | 3,038 quotes from a CSV (`quote`, `Author` columns) |
| **Cleaning** | Lowercase, punctuation removed with `str.maketrans` |
| **Tokenization** | Keras `Tokenizer`, `num_words=10,000` (8,978 unique tokens found) |
| **Sequences** | Every quote becomes prefix → next-word pairs: **85,271** training samples |
| **Padding** | Pre-padded to a maximum length of **745** tokens |
| **Training** | Adam, categorical cross-entropy, batch size 128, **100 epochs**, 10% validation split |
| **Export** | Models saved as `.h5`; tokenizer and max length saved with `pickle` |

### 📈 Training results

| Model | Train accuracy | Validation accuracy | Train loss |
|:-----:|:--------------:|:-------------------:|:----------:|
| 🔵 Vanilla RNN | 74.5% | 6.9% | 1.07 |
| 🟣 LSTM | 73.6% | 7.5% | 1.20 |
| 🩷 GRU | 76.2% | 7.4% | 1.01 |

**How to read this**

- **The models memorise the training quotes.** Training accuracy is about 75% but validation accuracy is only about 7%. After 100 epochs with no early stopping or dropout, the networks fit the training sequences closely and generalise poorly. Next-word accuracy is also a harsh metric for open-ended text (many next words are acceptable), so the validation figure understates quality, but the size of the gap shows overfitting.
- **The three models are close.** Validation accuracy differs by less than one point (6.9% to 7.5%), which is too small to rank them. GRU reached the lowest training loss (1.01).
- **Output quality was judged by reading generated quotes,** not measured with a metric such as perplexity.

---

## 🛠️ Tech Stack

| Layer | Technology |
|:-----:|:-----------|
| **Deep learning** | TensorFlow · Keras |
| **Web app** | Streamlit |
| **Data processing** | NumPy · Pandas |
| **Training environment** | Google Colab (T4 GPU) |
| **Deployment** | Render |

---

## 🗂️ Project Structure

```text
Quote-Predictor/
├── .streamlit/
│   └── config.toml                # Streamlit theme
├── Data/
│   └── qoute_dataset.csv          # Training dataset (3,038 quotes)
├── models/                        # Trained model artifacts
│   ├── lstm_model.h5
│   ├── rnn_model.h5
│   ├── gru_model.h5
│   ├── tokenizer.pkl
│   └── max_len.pkl
├── Notebook/
│   └── codefile.ipynb             # Complete training workflow
├── assets/                        # README screenshots
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
└── README.md
```

---

## 🚀 Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/Adarsh-SSingh/Quote-Predictor.git
cd Quote-Predictor

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Launch the app
streamlit run app.py
```

The app opens at `http://localhost:8501`.

> **Live demo note:** if the app is hosted on Render's free tier, the first load after a period of inactivity can take about a minute while the service wakes up.

---

## ⚠️ Limitations

- Generated quotes are **not evaluated with a metric** (no perplexity or human rating), only by reading them.
- Large train/validation gap: the models memorise training quotes, so output can echo phrases from the dataset.
- Word-level vocabulary of 10,000 words, so rare words are dropped.
- One small dataset (3,038 quotes) and a single training run per model, so small differences between the models are not reliable.
- Text is generated one word at a time from the model's predictions, with no temperature or beam search yet.

## 🔭 Future Improvements

- Early stopping, dropout and regularisation to reduce overfitting; plot train and validation curves.
- Evaluate with perplexity on a held-out set.
- Temperature control and beam search for more varied, better text.
- Compare against a small Transformer on the same data.
- Download generated quotes as text or as an image.

---

## 🤝 Connect

<div align="center">

<a href="https://www.linkedin.com/in/adarsh--ssingh/"><img src="https://img.shields.io/badge/LinkedIn-Adarsh_Singh-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
<a href="https://github.com/Adarsh-SSingh"><img src="https://img.shields.io/badge/GitHub-Adarsh--SSingh-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub" /></a>
<a href="mailto:adarshsingh748263@gmail.com"><img src="https://img.shields.io/badge/Email-Say_Hello-EA4335?style=for-the-badge&logo=gmail&logoColor=white" alt="Email" /></a>

<br/><br/>

If this project helped you, consider giving it a ⭐

<img src="https://capsule-render.vercel.app/api?type=rect&color=0:8b5cf6,50:6d28d9,100:0f0c29&height=90&section=footer&text=Thanks%20for%20visiting&fontSize=24&fontColor=ffffff&animation=fadeIn&fontAlignY=65" width="100%" alt="Footer" />

</div>
