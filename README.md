<div align="center">

<img src="assets/banner.svg" width="100%" alt="Quote Predictor Studio: next-word prediction with RNN, LSTM and GRU" />

<br/>

**A next-word prediction project: three recurrent neural networks (Vanilla RNN, LSTM, GRU) trained on 3,038 quotes, and a web app that writes a new quote from your seed text.**

<br/>

<a href="https://vani-verse-vault-quill-studio.onrender.com/"><img src="https://img.shields.io/badge/Try_it_live-8b5cf6?style=flat&logo=streamlit&logoColor=white" alt="Live Demo" /></a>
<a href="https://github.com/Adarsh-SSingh/Quote-Predictor"><img src="https://img.shields.io/badge/Source_code-181717?style=flat&logo=github&logoColor=white" alt="GitHub" /></a>
<img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white" alt="TensorFlow" />
<img src="https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white" alt="Keras" />
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white" alt="Streamlit" />
<img src="https://img.shields.io/badge/Render-46E3B7?style=flat&logo=render&logoColor=black" alt="Render" />

</div>

---

## 💭 What it does

Predicting the next word is the core task behind language models. This project builds it from scratch with recurrent networks: clean a quotes dataset, turn every quote into many "words so far → next word" training examples, train three architectures on the same data, and let a user pick one to generate text word by word.

The project covers the full workflow: text cleaning → tokenization → sequence building → training and comparing three models → saved model files → a deployed Streamlit web app.

---

## 🖼️ Preview

<table>
  <tr>
    <td width="50%" align="center">
      <b>🖥️ App Interface</b><br/><br/>
      <img src="./assets/screenshot1.png" alt="Quote Predictor Studio interface" width="100%" />
    </td>
    <td width="50%" align="center">
      <b>✨ Generated Quote</b><br/><br/>
      <img src="./assets/screenshot2.png" alt="Generated quote" width="100%" />
    </td>
  </tr>
</table>

---

## 🎛️ Features

- **Seed text input:** type the start of a quote (default: *"the purpose of life is"*).
- **Model selection:** switch between LSTM, GRU and Vanilla RNN and compare their output on the same seed.
- **Length control:** a slider for how many words to generate (5 to 40, in steps of 5).
- **Studio Metrics cards:** vocabulary size, maximum sequence length, embedding size (50), hidden units (128) and number of models, read from the loaded model files.
- **Dark UI:** a custom purple and pink theme (Playfair Display and Inter fonts) written as CSS inside `app.py`.

---

## 🧬 The three models

All three models share the same structure and differ only in the recurrent layer.

| Model | Recurrent layer | Trainable parameters | Idea |
|:-----:|:----------------|:--------------------:|:-----|
| 🔵 **Vanilla RNN** | `SimpleRNN(128)` | 1,812,912 | Simplest recurrent cell, fastest to run |
| 🟣 **LSTM** | `LSTM(128)` | 1,881,648 | Gated memory, designed for longer dependencies |
| 🩷 **GRU** | `GRU(128)` | 1,859,120 | Fewer gates than LSTM, lighter to train |

Most of the parameters are not in the recurrent layer: the embedding has 500,000 (10,000 × 50) and the output layer has 1,290,000 (128 × 10,000 + 10,000 biases). The recurrent layer adds only about 23K (RNN), 92K (LSTM) or 69K (GRU).

```text
┌─────────────────────────────────────────┐
│  Embedding Layer                        │
│  input_dim = 10,000  →  dim = 50        │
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

## 🏋️ How it was trained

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

Values at epoch 100:

| Model | Train accuracy | Validation accuracy | Train loss | Validation loss |
|:-----:|:--------------:|:-------------------:|:----------:|:---------------:|
| 🔵 Vanilla RNN | 74.5% | 6.7% | 1.08 | 11.42 |
| 🟣 LSTM | 73.6% | 7.5% | 1.20 | 11.82 |
| 🩷 GRU | 76.2% | 7.4% | 1.01 | 11.36 |

**How to read this**

- **The models memorise the training quotes.** Training accuracy is about 75% but validation accuracy is only about 7%, and validation loss rose from about 6.6 in epoch 1 to above 11 by epoch 100 while training loss fell from about 6.8 to about 1. After 100 epochs with no early stopping or dropout, the networks fit the training sequences closely and generalise poorly. Next-word accuracy is also a harsh metric for open-ended text (many next words are acceptable), so the validation figure understates quality, but the size of the gap shows overfitting.
- **The three models are close.** Validation accuracy differs by less than one point (6.7% to 7.5%), which is too small to rank them. GRU reached the lowest training loss (1.01) and LSTM the highest validation accuracy (7.5%).
- **Output quality was judged by reading generated quotes,** not measured with a metric such as perplexity.

---

## 🧱 Built with

| Layer | Technology |
|:-----:|:-----------|
| **Deep learning** | TensorFlow · Keras |
| **Web app** | Streamlit |
| **Data processing** | NumPy · Pandas |
| **Training environment** | Google Colab (T4 GPU) |
| **Deployment** | Render |

---

## 📁 What is in the repo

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

## ▶️ Run it yourself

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

## 🚧 Limitations

- Generated quotes are **not evaluated with a metric** (no perplexity or human rating), only by reading them.
- Large train/validation gap: the models memorise training quotes, so output can echo phrases from the dataset.
- Word-level vocabulary: a seed word the tokenizer has never seen is ignored, and a seed made only of unseen words produces no output.
- One small dataset (3,038 quotes) and a single training run per model, so small differences between the models are not reliable.
- Text is generated one word at a time by always taking the single most likely next word (`argmax`). There is no temperature or sampling, so the same seed and model always give the same output, and the text can drift into repetition.
- Every generated word runs the model on an input padded to 745 tokens, so longer outputs take noticeably longer.

## 🔮 What I would do next

- Early stopping, dropout and regularisation to reduce overfitting; plot train and validation curves.
- Evaluate with perplexity on a held-out set.
- Temperature or top-k sampling, and beam search, for more varied, better text.
- Compare against a small Transformer on the same data.
- Download generated quotes as text or as an image.

---

## 👋 Say hello

<div align="center">

<a href="https://www.linkedin.com/in/adarsh--ssingh/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=flat&logo=linkedin&logoColor=white" alt="LinkedIn" /></a>
<a href="https://github.com/Adarsh-SSingh"><img src="https://img.shields.io/badge/GitHub-181717?style=flat&logo=github&logoColor=white" alt="GitHub" /></a>
<a href="mailto:adarshsingh748263@gmail.com"><img src="https://img.shields.io/badge/Email-EA4335?style=flat&logo=gmail&logoColor=white" alt="Email" /></a>

<br/><br/>

*Built by Adarsh Singh with a lot of epochs.*

<br/>

<img src="assets/footer.svg" width="100%" alt="Thanks for visiting" />

</div>
