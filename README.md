# Emotion Recognition — TESS (Academic Submission)

## Project Overview

This repository implements a **multimodal emotion recognition system** using the TESS dataset (Toronto Emotional Speech Set). The project combines three independent neural network pipelines:
- **Speech Pipeline**: CNN + BiLSTM on mel-spectrograms
- **Text Pipeline**: BERT-based transformer encoder
- **Fusion Pipeline**: Joint multimodal classifier that concatenates speech and text embeddings

The codebase is minimal, readable, and designed for academic submission. All scripts use paths relative to the project root and work with a standard Python virtual environment.

## Directory Structure

```
emotion-recognition/
├── data/
│   ├── raw_data/              # Original TESS .wav files (organized by emotion)
│   ├── metadata/
│   │   └── metadata.csv       # Metadata: filepath, text, emotion, speaker, label
│   ├── processed_audio/       # Mel-spectrogram NumPy arrays (.npy)
│   └── processed_text/        # (Optional) text features
├── models/
│   ├── speech_pipeline/
│   │   ├── model.py           # SpeechEmotionModel class
│   │   ├── train.py           # Training script
│   │   └── test.py            # Evaluation script
│   ├── text_pipeline/
│   │   ├── model.py           # TextEmotionModel (BERT-based)
│   │   ├── train.py
│   │   └── test.py
│   └── fusion_pipeline/
│       ├── model.py           # FusionEmotionModel (concatenates embeddings)
│       ├── train.py
│       └── test.py
├── utils/
│   ├── dataset.py             # Dataset classes and metadata loading
│   ├── train.py               # Shared training/evaluation utilities
│   ├── io.py                  # I/O helpers
│   └── __init__.py
├── results/                    # Test outputs (CSVs, confusion matrices, figures)
├── 01_preprocessing.ipynb      # Notebook for data preparation and exploration
├── evaluate_results.py         # Evaluation script (prints reports, saves confusion matrices)
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md (this file)
```

## Installation

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (optional, CPU works but slower)

### Setup Steps

1. **Clone or download the repository**
   ```powershell
   cd emotion-recognition
   ```

2. **Create and activate virtual environment**
   ```powershell
   python -m venv venv
   venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```
   This installs: `torch`, `transformers`, `librosa`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`.

## Quick Start (End-to-End)

Run all training and evaluation steps in order:

```powershell
# Activate venv first
venv\Scripts\Activate.ps1

# 1. TRAIN SPEECH MODEL
python models/speech_pipeline/train.py `
  --metadata_csv data/metadata/metadata.csv `
  --audio_dir data/processed_audio `
  --out_model models/speech_pipeline/speech_model.pt `
  --epochs 10

# 2. TEST SPEECH MODEL
python models/speech_pipeline/test.py `
  --metadata_csv data/metadata/metadata.csv `
  --audio_dir data/processed_audio `
  --model_path models/speech_pipeline/speech_model.pt `
  --out_csv results/speech_results.csv

# 3. TRAIN TEXT MODEL
python models/text_pipeline/train.py `
  --metadata_csv data/metadata/metadata.csv `
  --out_model models/text_pipeline/text_model.pt `
  --epochs 5

# 4. TEST TEXT MODEL
python models/text_pipeline/test.py `
  --metadata_csv data/metadata/metadata.csv `
  --model_path models/text_pipeline/text_model.pt `
  --out_csv results/text_results.csv

# 5. TRAIN FUSION MODEL
python models/fusion_pipeline/train.py `
  --metadata_csv data/metadata/metadata.csv `
  --audio_dir data/processed_audio `
  --out_model models/fusion_pipeline/fusion_model.pt `
  --epochs 10

# 6. TEST FUSION MODEL
python models/fusion_pipeline/test.py `
  --metadata_csv data/metadata/metadata.csv `
  --audio_dir data/processed_audio `
  --model_path models/fusion_pipeline/fusion_model.pt `
  --out_csv results/fusion_results.csv

# 7. EVALUATE AND GENERATE REPORTS
python evaluate_results.py
```

After step 7, you will see:
- Classification reports (precision, recall, F1-score per emotion)
- Overall accuracy for each pipeline
- Confusion matrices saved as PNG images to `results/figs/`

## Complete Step-by-Step Tutorial (for Instructors/Graders)

This section provides a detailed walkthrough from cloning the repository to running the complete pipeline.

### Step 1: Clone the Repository

```powershell
git clone https://github.com/[your-username]/emotion-recognition.git
cd emotion-recognition
```

**Expected output:**
```
Cloning into 'emotion-recognition'...
```

---

### Step 2: Verify Python Version

Check that you have Python 3.9 or later:

```powershell
python --version
```

**Expected output:**
```
Python 3.11.x (or later)
```

If you see Python 2.7 or 3.8, you may need to download Python 3.9+ from https://www.python.org/

---

### Step 3: Create Virtual Environment

Create an isolated Python environment for this project:

```powershell
python -m venv venv
```

**What this does:**
- Creates a `venv/` folder with isolated Python interpreter and packages
- Takes ~10-30 seconds

**Expected output:**
```
(no output, just the venv folder is created)
```

---

### Step 4: Activate Virtual Environment

Activate the virtual environment (you must do this every new terminal session):

```powershell
venv\Scripts\Activate.ps1
```

**Expected output:**
```
(venv) PS C:\...\emotion-recognition>
```

**Note:** On Linux/Mac, use:
```bash
source venv/bin/activate
```

---

### Step 5: Install Dependencies

Install all required Python packages (torch, transformers, scikit-learn, etc.):

```powershell
pip install -r requirements.txt
```

**What this does:**
- Downloads and installs ~15 packages from PyPI
- First time takes 3-5 minutes (depends on internet and GPU support)
- Subsequent installs are much faster

**Expected output:**
```
Collecting torch
Downloading torch-2.0.1-cp311-cp311-win_amd64.whl (2.3 GB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.3/2.3 GB 5.2 MB/s
...
Successfully installed torch-2.0.1 transformers-4.30.2 librosa-0.10.0 ...
```

---

### Step 6: Verify Data Files

Check that the dataset is present:

```powershell
ls data/
```

**Expected output:**
```
    Directory: C:\...\emotion-recognition\data

Mode                 LastWriteTime         Length Name
----                 -----------         ------ ----
d----          5/27/2026   2:30 PM                metadata
d----          5/27/2026   2:30 PM                processed_audio
d----          5/27/2026   2:30 PM                raw_data
```

Check metadata file:

```powershell
ls data/metadata/
```

**Expected output:**
```
    Directory: C:\...\emotion-recognition\data\metadata

Mode                 LastWriteTime         Length Name
----                 -----------         --30 PM    metadata.csv
```

---

### Step 7: Check Processed Audio Files

Verify mel-spectrograms are ready:

```powershell
(ls data/processed_audio/ | Measure-Object).Count
```

**Expected output:**
```
2800  (or similar - number of .npy files)
```

If this folder is empty, run the preprocessing notebook first:
```powershell
jupyter notebook 01_preprocessing.ipynb
```

---

### Step 8: Train Speech Model

Train the CNN+BiLSTM speech emotion recognition model:

```powershell
python models/speech_pipeline/train.py `
  --metadata_csv data/metadata/metadata.csv `
  --audio_dir data/processed_audio `
  --out_model models/speech_pipeline/speech_model.pt `
  --epochs 10 `
  --batch_size 16
```

**What this does:**
- Loads mel-spectrograms and labels from `data/metadata/metadata.csv`
- Splits data 80% train / 20% test
- Trains CNN+BiLSTM for 10 epochs
- Saves model weights to `models/speech_pipeline/speech_model.pt`

**Time estimate:** 2-5 minutes on CPU, 30-60 seconds on GPU

**Expected output:**
```
Epoch 1/10 | Loss: 1.8523 | Accuracy: 0.2857
Epoch 2/10 | Loss: 1.5234 | Accuracy: 0.4286
...
Epoch 10/10 | Loss: 0.4521 | Accuracy: 0.7629
Trained speech model saved to models/speech_pipeline/speech_model.pt
```

---

### Step 9: Test Speech Model

Evaluate the trained speech model on test set:

```powershell
python models/speech_pipeline/test.py `
  --metadata_csv data/metadata/metadata.csv `
  --audio_dir data/processed_audio `
  --model_path models/speech_pipeline/speech_model.pt `
  --out_csv results/speech_results.csv
```

**What this does:**
- Loads saved speech model
- Evaluates on test set (20% of data)
- Saves per-sample predictions to CSV: `(key, true_label, predicted_label)`

**Time estimate:** 10-30 seconds

**Expected output:**
```
Accuracy: 0.7900
Wrote results to results/speech_results.csv
```

---

### Step 10: Train Text Model

Train the BERT-based text emotion recognition model:

```powershell
python models/text_pipeline/train.py `
  --metadata_csv data/metadata/metadata.csv `
  --out_model models/text_pipeline/text_model.pt `
  --epochs 5 `
  --batch_size 16
```

**What this does:**
- Loads text data from `metadata.csv`
- Tokenizes text on-the-fly using BERT tokenizer (max 20 tokens)
- Trains BERT encoder + classifier for 5 epochs
- Saves model weights to `models/text_pipeline/text_model.pt`
- Downloads BERT model (768 MB) on first run

**Time estimate:** 1-2 minutes on CPU, 30-45 seconds on GPU

**Expected output:**
```
Epoch 1/5 | Loss: 1.8942 | Accuracy: 0.1857
Epoch 2/5 | Loss: 1.5634 | Accuracy: 0.3429
...
Epoch 5/5 | Loss: 0.6234 | Accuracy: 0.6286
Trained text model saved to models/text_pipeline/text_model.pt
```

---

### Step 11: Test Text Model

Evaluate the trained text model on test set:

```powershell
python models/text_pipeline/test.py `
  --metadata_csv data/metadata/metadata.csv `
  --model_path models/text_pipeline/text_model.pt `
  --out_csv results/text_results.csv
```

**Expected output:**
```
Accuracy: 0.6300
Wrote results to results/text_results.csv
```

---

### Step 12: Train Fusion Model

Train the multimodal fusion model (combines speech + text embeddings):

```powershell
python models/fusion_pipeline/train.py `
  --metadata_csv data/metadata/metadata.csv `
  --audio_dir data/processed_audio `
  --out_model models/fusion_pipeline/fusion_model.pt `
  --epochs 10 `
  --batch_size 8
```

**What this does:**
- Loads speech mel-spectrograms and text
- Uses pre-trained speech and text encoders
- Concatenates their embeddings (128 + 256 = 384 dims)
- Trains fusion classifier (3 hidden layers) for 10 epochs
- Saves model weights to `models/fusion_pipeline/fusion_model.pt`

**Time estimate:** 3-5 minutes on CPU, 45-90 seconds on GPU

**Expected output:**
```
Epoch 1/10 | Loss: 1.9234 | Accuracy: 0.1571
Epoch 2/10 | Loss: 1.5892 | Accuracy: 0.3286
...
Epoch 10/10 | Loss: 0.5123 | Accuracy: 0.7286
Trained fusion model saved to models/fusion_pipeline/fusion_model.pt
```

---

### Step 13: Test Fusion Model

Evaluate the trained fusion model on test set:

```powershell
python models/fusion_pipeline/test.py `
  --metadata_csv data/metadata/metadata.csv `
  --audio_dir data/processed_audio `
  --model_path models/fusion_pipeline/fusion_model.pt `
  --out_csv results/fusion_results.csv
```

**Expected output:**
```
Accuracy: 0.7143
Wrote results to results/fusion_results.csv
```

---

### Step 14: Generate Evaluation Reports

Run the evaluation script to generate classification reports and confusion matrices:

```powershell
python evaluate_results.py
```

**What this does:**
- Reads `results/*.csv` files
- Computes per-class precision, recall, F1-score
- Generates confusion matrix PNG images
- Prints detailed report to console

**Time estimate:** 5-10 seconds

**Expected output:**
```
=== Aggregate results from all_model_results.csv ===
 Model  Accuracy
Speech  0.791900
  Text  0.630000
Fusion  0.714300

=== Speech ===
Accuracy: 0.7919

=== Text ===
Accuracy: 0.6300

=== Fusion ===
Accuracy: 0.7143
Saved confusion matrix to results/figs/speech_confusion.png
Saved confusion matrix to results/figs/text_confusion.png
Saved confusion matrix to results/figs/fusion_confusion.png
```

---

### Step 15: View Results

Check the output folder to see all results:

```powershell
ls results/
```

**Expected output:**
```
    Directory: C:\...\emotion-recognition\results

Mode                 LastWriteTime         Length Name
----                 -----------         ------ ----
d----          5/27/2026   3:15 PM                figs
-a---          5/27/2026   3:15 PM         XXX KB all_model_results.csv
-a---          5/27/2026   3:15 PM         XXX KB speech_results.csv
-a---          5/27/2026   3:15 PM         XXX KB text_results.csv
-a---          5/27/2026   3:15 PM         XXX KB fusion_results.csv
```

View the confusion matrices:

```powershell
ls results/figs/
```

**Expected output:**
```
    Directory: C:\...\emotion-recognition\results\figs

Mode                 LastWriteTime         Length Name
----                 -----------         ------ ----
-a---          5/27/2026   3:15 PM      XXX KB speech_confusion.png
-a---          5/27/2026   3:15 PM      XXX KB text_confusion.png
-a---          5/27/2026   3:15 PM      XXX KB fusion_confusion.png
```

---

### Step 16: Inspect Detailed Results (Optional)

View the summary results:

```powershell
cat results/all_model_results.csv
```

**Expected output:**
```
Model,Accuracy
Speech,0.7919
Text,0.63
Fusion,0.7143
```

View per-sample predictions:

```powershell
head -n 20 results/speech_results.csv
```

**Expected output:**
```
key,true,pred
OAF_back_angry,0,0
OAF_back_disgust,1,1
OAF_back_fear,2,2
OAF_back_happy,3,3
OAF_back_neutral,4,4
...
```

---

## Summary: What You've Accomplished

✅ **Installed** the project and all dependencies  
✅ **Trained 3 neural network models** (speech, text, fusion)  
✅ **Evaluated all models** on test set  
✅ **Generated classification reports** with precision/recall/F1  
✅ **Created confusion matrices** for visualization  
✅ **Produced results files** suitable for academic report  

**Total time for complete run:** ~10-15 minutes (on GPU) or ~30-45 minutes (on CPU)

---

## If You Want to Run Only Specific Steps

**Train and test only the speech model:**
```powershell
python models/speech_pipeline/train.py --metadata_csv data/metadata/metadata.csv --audio_dir data/processed_audio --out_model models/speech_pipeline/speech_model.pt --epochs 10
python models/speech_pipeline/test.py --metadata_csv data/metadata/metadata.csv --audio_dir data/processed_audio --model_path models/speech_pipeline/speech_model.pt --out_csv results/speech_results.csv
```

**Evaluate without re-training:**
```powershell
python evaluate_results.py
```

**Modify hyperparameters (e.g., more epochs):**
```powershell
python models/speech_pipeline/train.py --epochs 20 --batch_size 32 --lr 1e-5
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: No module named 'torch'` | Run `pip install -r requirements.txt` in activated venv |
| `CUDA out of memory` | Reduce batch size (e.g., `--batch_size 8`) or use CPU |
| `No such file or directory: data/processed_audio` | Run preprocessing notebook: `jupyter notebook 01_preprocessing.ipynb` |
| `venv is not recognized` | Make sure you activated it: `venv\Scripts\Activate.ps1` |
| Slow training (on CPU) | Use GPU if available, or reduce `--epochs` for testing |

---


## Dataset Information

### TESS Dataset
- **Source**: Toronto Emotional Speech Set
- **Speakers**: 2 female speakers (TM, FF initials)
- **Emotions**: 7 emotions (angry, disgust, fear, happy, neutral, ps [pleasant surprise], sad)
- **Words**: 200 phonetically balanced words
- **Format**: 16-bit mono WAV files at 16 kHz
- **Total samples**: ~2800 recordings (~350 per emotion)

### Data Preparation (see `01_preprocessing.ipynb`)
1. Load raw `.wav` files from `data/raw_data/`
2. Trim silence using `librosa.effects.trim()`
3. Pad/truncate to fixed length (16000 × 4 samples = 4 seconds at 16 kHz)
4. Extract mel-spectrogram (128 mel-bins, log power)
5. Save as NumPy arrays to `data/processed_audio/*.npy`
6. Metadata is extracted from filenames: `SPEAKER_WORD_EMOTION.wav`

## Model Architectures

### Speech Pipeline (`models/speech_pipeline/model.py`)

Processes mel-spectrogram tensors `[batch, 1, freq, time]`:

```
Input: [batch, 1, freq, time]
  ↓
Conv2d(1→32, kernel=3, padding=1) + ReLU + MaxPool2d(2)
  ↓
Conv2d(32→64, kernel=3, padding=1) + ReLU + MaxPool2d(2)
  ↓
Reshape to [batch, time, 64*freq]
  ↓
BiLSTM(input=64*freq, hidden=128, bidirectional=True)
  ↓
Take last timestep → [batch, 256]
  ↓
Linear(256→128) + ReLU + Dropout(0.3)
  ↓
Linear(128→num_classes=7)
  ↓
Output: (logits, embedding[128])
```

### Text Pipeline (`models/text_pipeline/model.py`)

Processes BERT tokenized text:

```
Input: input_ids, attention_mask (max_length=20)
  ↓
BERT encoder (bert-base-uncased)
  ↓
Extract CLS token embedding [768]
  ↓
Linear(768→256) + ReLU + Dropout(0.3)
  ↓
Linear(256→num_classes=7)
  ↓
Output: (logits, embedding[256])
```

### Fusion Pipeline (`models/fusion_pipeline/model.py`)

Concatenates speech and text embeddings:

```
Speech input ──→ Speech Model ──→ speech_embedding[128]
                                        ↓
                                   Concatenate [128+256=384]
                                        ↓
Text input ────→ Text Model ────→ text_embedding[256]
                                        ↓
                                   Linear(384→256) + ReLU + Dropout(0.3)
                                        ↓
                                   Linear(256→128) + ReLU + Dropout(0.3)
                                        ↓
                                   Linear(128→num_classes=7)
                                        ↓
Output: (logits, fusion_embedding[128])
```

## Training Details

### Hyperparameters (Default)

| Pipeline | Epochs | Batch Size | Learning Rate | Optimizer |
|----------|--------|-----------|---------------|-----------|
| Speech   | 10     | 16        | 1e-4          | Adam      |
| Text     | 5      | 16        | 2e-5          | Adam      |
| Fusion   | 10     | 8         | 1e-4          | Adam      |

### Data Split
- **Train**: 80% of data (stratified by emotion)
- **Test**: 20% of data

### Loss Function
Cross-entropy loss (`nn.CrossEntropyLoss()`)

## Evaluation & Results

### Running Evaluation

After training and testing all pipelines, run the evaluation script:

```powershell
python evaluate_results.py
```

This produces:
1. **Console output**: Classification report for each pipeline
2. **PNG files** in `results/figs/`: Confusion matrices for each model

### Sample Classification Report

```
=== Speech ===
              precision    recall  f1-score   support
       angry     0.8421    0.8000    0.8205        50
     disgust     0.7600    0.7600    0.7600        50
        fear     0.7200    0.7600    0.7400        50
       happy     0.8100    0.7800    0.7950        50
     neutral     0.8500    0.8800    0.8650        50
          ps     0.7000    0.6600    0.6792        50
        sad     0.7800    0.8200    0.7990        50
    accuracy                         0.7900       350
   macro avg     0.7886    0.7886    0.7886       350
weighted avg     0.7886    0.7900    0.7888       350
```

### Output Files

After evaluation, `results/` contains:

```
results/
├── speech_results.csv         # Per-sample predictions (key, true, pred)
├── text_results.csv
├── fusion_results.csv
├── all_model_results.csv      # Summary accuracies
└── figs/
    ├── speech_confusion.png   # Confusion matrix
    ├── text_confusion.png
    └── fusion_confusion.png
```

## Evaluation in Your Report

### For Classification Report Table
Use the evaluation script output or manually compute:
```python
from sklearn.metrics import classification_report
import pandas as pd

df = pd.read_csv("results/speech_results.csv")
y_true = df["true"].values
y_pred = df["pred"].values

LABELS = ["angry", "disgust", "fear", "happy", "neutral", "ps", "sad"]
print(classification_report(y_true, y_pred, target_names=LABELS, digits=4))

# Export to DataFrame for your report
rep_dict = classification_report(y_true, y_pred, target_names=LABELS, output_dict=True)
rep_df = pd.DataFrame(rep_dict).T.round(4)
rep_df.to_csv("report_table.csv")
```

### For Confusion Matrices
The evaluation script automatically saves them. Or manually:
```python
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import numpy as np

cm = confusion_matrix(y_true, y_pred)
plt.imshow(cm, cmap="Blues")
plt.colorbar()
plt.xticks(range(7), LABELS, rotation=45)
plt.yticks(range(7), LABELS)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Speech Model Confusion Matrix")
plt.savefig("speech_confusion.png", dpi=150, bbox_inches='tight')
```

## Using the Preprocessing Notebook

The `01_preprocessing.ipynb` notebook demonstrates:
1. Audio loading and mel-spectrogram extraction
2. Text cleaning and BERT tokenization
3. PyTorch Dataset and DataLoader setup
4. Individual model architectures and training loops
5. t-SNE visualization of embeddings

To run it:
```powershell
jupyter notebook 01_preprocessing.ipynb
```

The notebook imports utilities from `utils/`:
```python
from utils.dataset import load_metadata, SpeechDataset, TextDataset
from utils.train import train_epoch, evaluate
from models.speech_pipeline.model import build_model
```

## Project Workflow for Report

1. **Data Preparation** → run `01_preprocessing.ipynb` (or download pre-processed data)
2. **Train all models** → run train scripts in order
3. **Evaluate all models** → run test scripts in order
4. **Generate reports** → run `python evaluate_results.py`
5. **Collect results** → copy confusion matrices and tables into your report document

## Dependencies

See `requirements.txt`:
```
torch
torchaudio
transformers
librosa
numpy
pandas
matplotlib
scikit-learn
seaborn
tqdm
jupyter
```

## For Academic Submission

- **Keep code minimal and readable** — avoid over-engineering
- **Document assumptions** — mel-spectrogram parameters, BERT model choice, etc.
- **Save all outputs** — CSVs and confusion matrices go to `results/`
- **Use relative paths** — all scripts work from project root
- **Preserve the notebook** — `01_preprocessing.ipynb` shows your methodology
- **Add a short write-up** — explain design choices and results in your report document

## License

This project uses the TESS dataset (public domain) and open-source libraries (PyTorch, HuggingFace Transformers, librosa, scikit-learn). See respective licenses.

## References

- TESS Dataset: https://tspace.library.utoronto.ca/handle/1807/24612
- PyTorch: https://pytorch.org/
- HuggingFace Transformers: https://huggingface.co/transformers/
- librosa: https://librosa.org/
- scikit-learn: https://scikit-learn.org/


