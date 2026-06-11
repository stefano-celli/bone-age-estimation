# Bone Age Estimation from X-rays

Stima dell'età ossea da radiografie della mano tramite deep learning. Progetto sviluppato sul dataset [RSNA Bone Age (Kaggle)](https://www.kaggle.com/competitions/rsna-bone-age).

---

## Risultati

| Metrica | Valore |
|---|---|
| **Miglior MAE (Validation)** | **9.15 mesi** |
| Epoche di training | 10 |
| Architettura | ResNet50 + input multimodale |

Il MAE di riferimento per soluzioni competitive su questo dataset è ~10-12 mesi. Il modello raggiunge 9.15 mesi sul validation set (split 85/15) dopo 10 epoche di training in locale con GPU.

---

## Architettura

Il modello combina due sorgenti di informazione:

- **Immagine radiografica** → estratte le feature tramite ResNet50 pre-addestrata su ImageNet (transfer learning). L'ultimo layer `fc` viene sostituito con un `Identity` per ottenere un vettore di 2048 feature.
- **Sesso del paziente** → tensore binario (0/1) concatenato alle feature dell'immagine.

Il vettore combinato (2049 dimensioni) viene passato a un blocco fully connected finale che produce l'età ossea stimata in mesi.

```
Input: Immagine (384x384) + Genere (0/1)
       ↓
ResNet50 backbone (pesi ImageNet, frozen durante il training)
       ↓
Feature vector [2048] + Genere [1] = [2049]
       ↓
Linear(2049 → 512) → ReLU → Dropout(0.3) → Linear(512 → 1)
       ↓
Output: Età ossea stimata (mesi)
```

**Scelta della loss:** MAE (L1Loss) invece di MSE, perché più robusta agli outlier tipici di questo dataset (bambini molto piccoli con pochi campioni).

**Optimizer:** AdamW con weight decay + ReduceLROnPlateau scheduler.

---

## Dataset

- **Nome:** RSNA Pediatric Bone Age Challenge
- **Fonte:** [Kaggle](https://www.kaggle.com/competitions/rsna-bone-age/data)
- **Dimensione:** ~12.600 radiografie della mano (training), range 0–228 mesi
- **Feature:** immagine PNG in scala di grigi, sesso del paziente, età ossea in mesi (label)

> Il dataset non è incluso nel repository. Scaricarlo da Kaggle e posizionarlo come descritto nella sezione Setup.

---

## Setup

### 1. Clona il repository

```bash
git clone https://gitlab.com/<tuo-username>/bone-age-estimation.git
cd bone-age-estimation
```

### 2. Installa le dipendenze

```bash
pip install -r requirements.txt
```

### 3. Scarica il dataset da Kaggle

Scarica il dataset RSNA Bone Age e organizza le cartelle così:

```
data/
├── boneage-training-dataset.csv
├── boneage-training-dataset/
│   └── boneage-training-dataset/
│       └── *.png
└── boneage-test-dataset/
    └── boneage-test-dataset/
        └── *.png
```

Imposta la variabile d'ambiente prima di eseguire gli script:

```bash
# Linux / macOS
export BONE_AGE_DATA_DIR=./data

# Windows (PowerShell)
$env:BONE_AGE_DATA_DIR = ".\data"
```

---

## Training

```bash
python train.py
```

Il modello migliore (miglior MAE sul validation set) viene salvato automaticamente come `best_bone_age_model.pth`.

### Parametri configurabili (in cima a `train.py`)

| Parametro | Default | Descrizione |
|---|---|---|
| `IMG_SIZE` | 384 | Dimensione input immagini |
| `BATCH_SIZE` | 16 | Batch size |
| `EPOCHS` | 10 | Numero di epoche |
| `LR` | 1e-4 | Learning rate iniziale |

---

## Inferenza

```bash
python inference.py
```

Genera il file `submission.csv` con le predizioni sul test set.

---

## Struttura del Repository

```
bone-age-estimation/
├── README.md
├── requirements.txt
├── train.py          # Training del modello
└── inference.py      # Inferenza sul test set
```

---

## Note tecniche

- **Training accelerato con GPU** (CUDA). In assenza di GPU il codice gira su CPU ma i tempi sono significativamente più lunghi.
- **Data augmentation** (solo training): rotazione casuale ±15°, flip orizzontale casuale.
- **Normalizzazione** ImageNet standard (mean/std a 3 canali) applicata sia a training che a validation/test.
- Il modello gestisce immagini in scala di grigi convertendole a RGB con `.convert('RGB')`.

---

## Stack tecnologico

`Python` · `PyTorch` · `torchvision` · `ResNet50` · `pandas` · `scikit-learn` · `Pillow`
