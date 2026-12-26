# Neural Machine Translation using Seq2Seq Models

German-to-English (`de` → `en`) Neural Machine Translation built with TensorFlow/Keras encoder–decoder architectures on the **Multi30k** dataset (`bentrevett/multi30k`), comparing fixed-context baseline RNNs against **Bahdanau Attention** models.

---

## Overview

This project trains and evaluates four Seq2Seq architectures for German-to-English translation using greedy decoding and `sacrebleu` evaluation, and visualizes training curves and Bahdanau attention alignment heatmaps:

1. **Baseline LSTM** (Encoder–Decoder without attention)
2. **Baseline GRU** (Encoder–Decoder without attention)
3. **Attention LSTM** (Encoder–Decoder with Bahdanau Attention)
4. **Attention GRU** (Encoder–Decoder with Bahdanau Attention)

---

## Results (`final_bleu_comparison.csv`)

Evaluated on the Multi30k test split with greedy decoding (`sacrebleu`):

| Model | BLEU Score |
|---|---:|
| Baseline LSTM | 13.87 |
| Baseline GRU | 11.96 |
| Attention LSTM | 25.70 |
| **Attention GRU** | **25.92** |

- Adding Bahdanau Attention nearly **doubles** BLEU compared to fixed-context baseline models (`+11.83` for LSTM, `+13.96` for GRU).
- **Attention GRU** achieved the highest test BLEU (`25.92`), closely followed by **Attention LSTM** (`25.70`).

### Example Translations (`translation_examples.csv`)

| German Input | Reference English | Baseline LSTM | Attention GRU |
|---|---|---|---|
| `leute reparieren das dach eines hauses` | `people are fixing the roof of a house` | `people are looking at a camera` | `people are fixing the roof of a house` |
| `ein typ arbeitet an einem gebäude` | `a guy works on a building` | `a man is working on a street` | `a guy working on a building` |

---

## Experimental Setup

- **Dataset:** `bentrevett/multi30k` (German → English) via Hugging Face `datasets`
- **Embedding Dimension:** `128`
- **Hidden Units:** `128`
- **Max Sequence Length:** `40`
- **Vocabulary Limit:** `12,000` tokens (`src_tokenizer.json`, `tgt_tokenizer.json`)
- **Batch Size:** `64`
- **Epochs:** `15`
- **Random Seed:** `42`
- **Decoding:** Greedy decoding

*(Note: `project_metadata.json` and `project_report.txt` list `Number of Layers: 2`, while the notebook's `build_seq2seq` and `build_attention_seq2seq` functions instantiate a single encoder RNN layer and single decoder RNN layer.)*

---

## Repository Structure

```text
├── neural-machine-translation-using-seq2seq-models.ipynb   # Main training, evaluation & plotting notebook
├── project_report.txt                                      # Summary report of config, BLEU scores & findings
├── project_metadata.json                                   # Experiment configuration & best model metadata
├── final_bleu_comparison.csv                               # Final test BLEU comparison across all 4 models
├── translation_examples.csv                                # Sample German->English predictions by model
├── failure_analysis.csv                                    # Error/failure cases for qualitative analysis
├── attention_lstm_training.csv                             # Training history for Attention LSTM
├── attention_gru_training.csv                              # Training history for Attention GRU
├── bleu_comparison.png                                     # Bar chart comparing BLEU scores
├── attention_heatmap_lstm.png                              # Bahdanau attention alignment heatmap (LSTM)
├── attention_heatmap_gru.png                               # Bahdanau attention alignment heatmap (GRU)
├── src_tokenizer.json                                      # Saved German source tokenizer
├── tgt_tokenizer.json                                      # Saved English target tokenizer
├── Dataset.zip                                             # Archived dataset copy
└── LICENSE                                                 # Project license
```

---

## How to Run

### Google Colab (Original Environment)
1. Open `neural-machine-translation-using-seq2seq-models.ipynb` in Google Colab (GPU/TPU recommended).
2. Run **Cell 0** to install dependencies:
   ```bash
   pip install datasets sacrebleu seaborn
   ```
3. Mount Google Drive in **Cell 2** (saves checkpoints, logs, and figures to `/content/drive/MyDrive/NMT_Seq2Seq_Project`).

### Local / Jupyter
1. Install Python dependencies (`tensorflow`, `datasets`, `sacrebleu`, `numpy`, `pandas`, `matplotlib`, `seaborn`).
2. In **Cell 2**, replace the `google.colab.drive` mount and `/content/drive/...` path with a local directory (e.g., `PROJECT_DIR = Path("./outputs")`).
3. Run cells sequentially from top to bottom.

---

## Limitations

- **Vocabulary & OOV handling:** Limited to 12,000 tokens, so rare words may map to `[UNK]`.
- **Sequence length:** Inputs/outputs are capped at 40 tokens, which can truncate longer sentences.
- **Greedy decoding:** Uses argmax decoding rather than beam search, which can miss globally better translations.
- **Notebook coupling:** Currently structured as a Colab notebook rather than modular `.py` scripts.

---

## License

See [LICENSE](LICENSE) for details.
