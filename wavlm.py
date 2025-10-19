import os
import torch
import torch.nn as nn
import torchaudio
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import WavLMModel, Wav2Vec2Processor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr
from sklearn.manifold import TSNE
import seaborn as sns
import matplotlib.pyplot as plt
import time

# -------------------------------
# Dataset Class
# -------------------------------
class MSPDataset(Dataset):
    def __init__(self, df, audio_dir, processor):
        self.df = df
        self.audio_dir = audio_dir
        self.processor = processor

        self.min_vals = df[['A_normalized','V_normalized','D_normalized']].min()
        self.max_vals = df[['A_normalized','V_normalized','D_normalized']].max()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        file_name = self.df.iloc[idx]['wavfile']
        labels = self.df.iloc[idx][['A_normalized','V_normalized','D_normalized']].values.astype(float)

        # Normalize labels [-1,1]
        labels = 2 * (labels - self.min_vals) / (self.max_vals - self.min_vals) - 1

        audio_path = os.path.join(self.audio_dir, file_name)
        waveform, sample_rate = torchaudio.load(audio_path)

        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
            waveform = resampler(waveform)

        input_values = self.processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt").input_values

        return input_values.squeeze(0), torch.tensor(labels, dtype=torch.float)

# -------------------------------
# CCC Calculation
# -------------------------------
def concordance_correlation_coefficient(y_true, y_pred):
    pearson_corr, _ = pearsonr(y_true, y_pred)
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    ccc = (2 * pearson_corr * np.sqrt(var_true) * np.sqrt(var_pred)) / (var_true + var_pred + (mean_true - mean_pred) ** 2)
    return ccc

# -------------------------------
# Collate Function
# -------------------------------
def collate_fn(batch):
    input_values, labels = zip(*batch)
    input_values = torch.nn.utils.rnn.pad_sequence(input_values, batch_first=True)
    labels = torch.stack(labels)
    return input_values, labels

# -------------------------------
# WavLM Model for Regression
# -------------------------------
class EmotionRecognitionModelWavLM(nn.Module):
    def __init__(self, model_name):
        super(EmotionRecognitionModelWavLM, self).__init__()
        self.wavlm = WavLMModel.from_pretrained(model_name)
        for param in self.wavlm.wavlm.parameters():  # Freeze feature extractor
            param.requires_grad = False

        self.regressor = nn.Sequential(
            nn.Linear(self.wavlm.config.hidden_size, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )

    def forward(self, input_values):
        with torch.no_grad():
            features = self.wavlm(input_values).last_hidden_state
        pooled = features.mean(dim=1)
        output = self.regressor(pooled)
        return output

# -------------------------------
# Paths & Load CSV
# -------------------------------

# -------------------------------
# Train/Validation/Test Split
# -------------------------------
train_val_df = df[~df['wavfile'].str.contains('M06|F06')]
test_df = df[df['wavfile'].str.contains('M06|F06')]
train_df, val_df = train_test_split(train_val_df, test_size=0.1, random_state=42)

# -------------------------------
# Load Processor & Model
# -------------------------------
model_name = "microsoft/wavlm-large"
processor = Wav2Vec2Processor.from_pretrained(model_name)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
emotion_model = EmotionRecognitionModelWavLM(model_name).to(device)

# -------------------------------
# DataLoaders
# -------------------------------
train_dataset = MSPDataset(train_df, audio_dir, processor)
val_dataset = MSPDataset(val_df, audio_dir, processor)
test_dataset = MSPDataset(test_df, audio_dir, processor)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=4, shuffle=False, collate_fn=collate_fn)

# -------------------------------
# Training Setup
# -------------------------------
optimizer = torch.optim.Adam(emotion_model.regressor.parameters(), lr=1e-4)
criterion = nn.MSELoss()
num_epochs = 5

# -------------------------------
# Training Loop with Timing
# -------------------------------
print("Training started...")
train_start_time = time.time()

for epoch in range(num_epochs):
    emotion_model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = emotion_model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

    epoch_loss = running_loss / len(train_loader.dataset)
    print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f}")

train_end_time = time.time()
print(f"Total training time: {train_end_time - train_start_time:.2f} seconds")

# -------------------------------
# Evaluation with Timing
# -------------------------------
emotion_model.eval()
true_labels = []
pred_labels = []

eval_start_time = time.time()

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        outputs = emotion_model(inputs)
        true_labels.append(labels.cpu().numpy())
        pred_labels.append(outputs.cpu().numpy())

eval_end_time = time.time()
total_inference_time = eval_end_time - eval_start_time

true_labels = np.concatenate(true_labels, axis=0)
pred_labels = np.concatenate(pred_labels, axis=0)

ccc_values = [concordance_correlation_coefficient(true_labels[:, i], pred_labels[:, i]) for i in range(3)]
mse_values = [mean_squared_error(true_labels[:, i], pred_labels[:, i]) for i in range(3)]

print(f"CCC (Arousal, Valence, Dominance): {ccc_values}")
print(f"MSE (Arousal, Valence, Dominance): {mse_values}")
print(f"Total inference time: {total_inference_time:.2f} seconds")
print(f"Average inference time per sample: {total_inference_time / len(test_dataset):.6f} seconds")

# -------------------------------
# t-SNE Visualization
# -------------------------------
features_list = []
labels_list = []

with torch.no_grad():
    for inputs, labels in test_loader:
        inputs = inputs.to(device)
        features = emotion_model.wavlm(inputs).last_hidden_state.mean(dim=1)
        features_list.append(features.cpu().numpy())
        labels_list.append(labels.numpy())

features_all = np.concatenate(features_list, axis=0)
labels_all = np.concatenate(labels_list, axis=0)

tsne = TSNE(n_components=2, random_state=42)
features_2d = tsne.fit_transform(features_all)

plt.figure(figsize=(8,6))
plt.scatter(features_2d[:,0], features_2d[:,1], c=labels_all[:,0], cmap='viridis', s=50)
plt.colorbar(label='Arousal')
plt.title('t-SNE Visualization of WavLM Features')
plt.show()

# -------------------------------
# Heatmap of Predictions vs True Labels
# -------------------------------
corr_matrix = np.corrcoef(true_labels.T, pred_labels.T)[:3, 3:]
plt.figure(figsize=(6,5))
sns.heatmap(corr_matrix, annot=True, xticklabels=['Pred A','Pred V','Pred D'], yticklabels=['True A','True V','True D'], cmap='coolwarm')
plt.title('Correlation Heatmap: True vs Predicted A/V/D')
plt.show()
