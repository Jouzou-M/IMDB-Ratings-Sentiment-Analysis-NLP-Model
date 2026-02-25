# IMDB Ratings Sentiment Analysis — NLP Model

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange?logo=tensorflow&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-IMDB%2050K-yellow)

Binary sentiment classification of IMDB movie reviews using a **Bidirectional LSTM** neural network. Trained on 50,000 labeled reviews from the HuggingFace `imdb` dataset.

---

## Demo Predictions

| Review | Sentiment | Confidence |
|--------|-----------|------------|
| "This movie was absolutely fantastic! I loved every minute of it." | ✅ Positive | 72.3% |
| "What a terrible waste of time. I couldn't even finish watching it." | ❌ Negative | 93.7% |
| "Didn't understand the plot but loved the 60s production and direction." | ✅ Positive | 67.0% |

---

## Model Architecture

```
Input: Movie Review Text
         │
         ▼
 ┌─────────────────────┐
 │  Keras Tokenizer    │  vocab = 10,000 words, OOV token = '<OOV>'
 └─────────────────────┘
         │
         ▼
 ┌─────────────────────┐
 │  Sequence Padding   │  max_len = 250, post-pad & post-truncate
 └─────────────────────┘
         │
         ▼
 ┌─────────────────────┐
 │  Embedding Layer    │  input_dim=10000, output_dim=64, input_len=250
 └─────────────────────┘
         │
         ▼
 ┌─────────────────────┐
 │  Bidirectional LSTM │  32 units (processes text forward + backward)
 └─────────────────────┘
         │
         ▼
 ┌─────────────────────┐
 │  Dense (16, ReLU)   │
 └─────────────────────┘
         │
         ▼
 ┌─────────────────────┐
 │  Dropout (0.3)      │  regularization
 └─────────────────────┘
         │
         ▼
 ┌─────────────────────┐
 │  Dense (1, Sigmoid) │  output probability
 └─────────────────────┘
         │
         ▼
  0 = Negative  /  1 = Positive
```

**Training configuration:**

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=1e-3) |
| Loss | Binary Crossentropy |
| Epochs | 5 (EarlyStopping patience=3) |
| Batch size | 32 |
| Validation | 20% of training data |
| Checkpoint | best weights saved by `val_accuracy` |
| Hardware | Google Colab TPU / CPU / GPU |

---

## Dataset

| Split | Size |
|-------|------|
| Train | 25,000 reviews |
| Test | 25,000 reviews |
| Unsupervised | 50,000 reviews (unused) |

**Source:** HuggingFace [`imdb`](https://huggingface.co/datasets/imdb) — Stanford AI Lab dataset.
Labels: `0` = negative, `1` = positive.

---

## Project Structure

```
IMDB-Ratings-Sentiment-Analysis-NLP-Model/
├── IMDB_Ratings_Sentiment_Analysis_NLP_Model.ipynb   # Main notebook
├── requirements.txt                                   # Python dependencies
├── README.md                                          # This file
├── LICENSE                                            # MIT License
└── .gitignore                                         # Excludes model outputs & cache
```

Model outputs (generated at runtime, not tracked in git):
```
sentiment_model_outputs/
├── best_model.keras              # Best checkpoint (by val_accuracy)
├── final_sentiment_model.keras   # Final model after all epochs
└── tokenizer.pickle              # Fitted Keras Tokenizer
```

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Jouzou-M/IMDB-Ratings-Sentiment-Analysis-NLP-Model.git
cd IMDB-Ratings-Sentiment-Analysis-NLP-Model

# Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate       # Linux / macOS
# venv\Scripts\activate        # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Option A — Google Colab (recommended)

Open the notebook in Colab for free GPU/TPU access:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jouzou-M/IMDB-Ratings-Sentiment-Analysis-NLP-Model/blob/main/IMDB_Ratings_Sentiment_Analysis_NLP_Model.ipynb)

### Option B — Local Jupyter

```bash
pip install jupyter
jupyter notebook IMDB_Ratings_Sentiment_Analysis_NLP_Model.ipynb
```

Run all cells in order. The notebook will:
1. Install the `datasets` package
2. Download the IMDB dataset from HuggingFace (~80 MB)
3. Tokenize and pad all sequences
4. Build and train the Bidirectional LSTM
5. Save the model and tokenizer to `sentiment_model_outputs/`
6. Run inference on three sample reviews

### Running Inference on Custom Text

After training, use the `predict_sentiment` function defined in the notebook:

```python
sample_reviews = [
    "An unforgettable masterpiece that will stand the test of time.",
    "Boring, predictable, and a complete waste of two hours."
]

predictions = predict_sentiment(sample_reviews, model, tokenizer)

for text, pred in zip(sample_reviews, predictions):
    sentiment = "Positive" if pred[0] > 0.5 else "Negative"
    confidence = pred[0] if pred[0] > 0.5 else 1 - pred[0]
    print(f"[{sentiment} — {confidence:.1%}] {text}")
```

---

## Results

| Metric | Value |
|--------|-------|
| Architecture | Bidirectional LSTM |
| Vocabulary size | 10,000 tokens |
| Sequence length | 250 tokens |
| Embedding dimensions | 64 |
| Training hardware | Google Colab TPU |
| Typical test accuracy | ~86–88% |

---

## Known Issues

- **TPU metric naming:** When running on Colab TPU, `ModelCheckpoint(monitor='val_accuracy')` may fail silently if the compiled metric name differs. Use `monitor='val_loss'` as a workaround, or run on CPU/GPU.
- **`input_length` deprecation:** Keras 3.x emits a warning that `Embedding(input_length=...)` is deprecated. The argument can be safely removed without affecting behaviour.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
