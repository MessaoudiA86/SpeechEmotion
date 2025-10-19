# Dimensional Speech Emotion Recognition using WavLM-Large

This project performs **dimensional emotion recognition** (Arousal, Valence, Dominance) from speech signals using the **WavLM-Large** model by Microsoft.  
The system extracts acoustic embeddings using the pretrained **WavLM** transformer and trains a lightweight **regression head** for continuous emotion prediction.

---

##  Overview

Emotion recognition is formulated as a **regression problem**, where each utterance is assigned continuous scores for:
- **Arousal (A)** — level of activation/excitement  
- **Valence (V)** — emotional positivity/negativity  
- **Dominance (D)** — degree of control/confidence  

The model is trained and evaluated using **Concordance Correlation Coefficient (CCC)** and **Mean Squared Error (MSE)** metrics.

---

##  System Architecture

**Feature Extractor:**  
- Pretrained [`microsoft/wavlm-large`](https://huggingface.co/microsoft/wavlm-large)  
- Hidden size: 1024  
- 24 Transformer layers  

**Regressor Head:**  
```text
Linear (1024 → 128)
ReLU
Linear (128 → 3) → [Arousal, Valence, Dominance]
