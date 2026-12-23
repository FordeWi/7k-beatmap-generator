import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# --- Configuration ---
DATA_DIR = "processed_data"
BATCH_SIZE = 32 
SEQ_LENGTH = 1024   
EPOCHS = 50
LEARNING_RATE = 0.001

RESUME_CHECKPOINT = None 
START_EPOCH = 0 

device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

# --- 1. Custom Dataset ---
class OsuDataset(Dataset):
    def __init__(self, file_list, seq_length, augment=False):
        self.files = file_list
        self.seq_length = seq_length
        self.augment = augment
        print(f"Initialized Dataset with {len(self.files)} files. (Augment: {self.augment})")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        X = data['X']  # Shape: (Time, 80, 4)
        Y = data['Y']  # Shape: (Time, 7)
        
        # --- THE NEW 3D METRIC ---
        # Shape: (3,) - [OverallDifficulty, NoteDensity, StyleVariance]
        D = data['D']  
        
        total_time = X.shape[0]
        
        if total_time > self.seq_length:
            start_idx = np.random.randint(0, total_time - self.seq_length)
            x_chunk = X[start_idx : start_idx + self.seq_length].copy()
            y_chunk = Y[start_idx : start_idx + self.seq_length]
        else:
            pad_len = self.seq_length - total_time
            x_chunk = np.pad(X, ((0, pad_len), (0, 0), (0, 0)), mode='constant')
            y_chunk = np.pad(Y, ((0, pad_len), (0, 0)), mode='constant')
            
        # Stem Dropout (Live Training Augmentation)
        if self.augment:
            rand_val = np.random.rand()
            if rand_val < 0.10:
                x_chunk[:, :, 3] = 0.0 # Mute Vocals
            elif rand_val < 0.20:
                x_chunk[:, :, 1] = 0.0 # Mute Bass
            
        x_tensor = torch.tensor(x_chunk, dtype=torch.float32).permute(2, 0, 1) 
        y_tensor = torch.tensor(y_chunk, dtype=torch.long)
        d_tensor = torch.tensor(D, dtype=torch.float32)
        
        return x_tensor, y_tensor, d_tensor


# --- 2. The Neural Network Architecture ---
from model import CRNN_AutoMapper

# --- Advanced Loss Function ---
class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.weight = weight 
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=self.weight, reduction='none')

    def forward(self, inputs, targets):
        ce_loss = self.ce(inputs, targets)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

# --- 3. Training Loop ---
def train():
    print(f"Using device: {device}")
    
    all_files = glob.glob(os.path.join(DATA_DIR, "*.npz"))
    if not all_files:
        print("No data found! Check processed_data folder.")
        return
        
    np.random.shuffle(all_files)
    split_idx = int(len(all_files) * 0.9)
    train_files = all_files[:split_idx]
    val_files = all_files[split_idx:]
    
    train_dataset = OsuDataset(train_files, SEQ_LENGTH, augment=True)
    val_dataset = OsuDataset(val_files, SEQ_LENGTH, augment=False)
    
    train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=4, pin_memory=True)
    val_dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, drop_last=True, num_workers=4, pin_memory=True)
    
    model = CRNN_AutoMapper().to(device)
    
    if RESUME_CHECKPOINT and os.path.exists(RESUME_CHECKPOINT):
        print(f"Loading checkpoint: {RESUME_CHECKPOINT}")
        model.load_state_dict(torch.load(RESUME_CHECKPOINT, map_location=device))
    else:
        print("No checkpoint found or specified. Starting from scratch.")

    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.5)
    
    for _ in range(START_EPOCH):
        scheduler.step()
    
    class_weights = torch.tensor([0.1, 15.0, 5.0], dtype=torch.float32).to(device)
    criterion = FocalLoss(weight=class_weights, gamma=2.0)
    
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None

    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    
    print("Starting Training...")
    
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    for epoch in range(START_EPOCH, EPOCHS):
        model.train() 
        total_train_loss = 0
        
        for batch_idx, (x, y, d) in enumerate(train_dataloader):
            x, y, d = x.to(device), y.to(device), d.to(device)
            
            optimizer.zero_grad()
            
            if scaler:
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    predictions = model(x, d) 
                    predictions_flat = predictions.view(-1, 3)
                    y_flat = y.view(-1)
                    loss = criterion(predictions_flat, y_flat)
                    
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                predictions = model(x, d) 
                predictions_flat = predictions.view(-1, 3)
                y_flat = y.view(-1)
                loss = criterion(predictions_flat, y_flat)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
            total_train_loss += loss.item()
            
            if batch_idx % 10 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}], Batch [{batch_idx}/{len(train_dataloader)}], Train Loss: {loss.item():.4f}")
                
        avg_train_loss = total_train_loss / len(train_dataloader)
        
        # --- Validation Loop ---
        model.eval() 
        total_val_loss = 0
        
        with torch.no_grad():
            for x, y, d in val_dataloader:
                x, y, d = x.to(device), y.to(device), d.to(device)
                
                if scaler:
                    with torch.autocast(device_type='cuda', dtype=torch.float16):
                        predictions = model(x, d)
                        predictions_flat = predictions.view(-1, 3)
                        y_flat = y.view(-1)
                        loss = criterion(predictions_flat, y_flat)
                else:
                    predictions = model(x, d)
                    predictions_flat = predictions.view(-1, 3)
                    y_flat = y.view(-1)
                    loss = criterion(predictions_flat, y_flat)
                    
                total_val_loss += loss.item()
                
        avg_val_loss = total_val_loss / len(val_dataloader) if len(val_dataloader) > 0 else 0
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        
        print(f"==> Epoch {epoch+1} Completed. Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Current LR: {current_lr:.6f}\n")
        
        os.makedirs("models", exist_ok=True)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "models/automapper_best.pth")
            print("    -> Saved NEW BEST model to models/automapper_best.pth")
        else:
            patience_counter += 1
            print(f"    -> No improvement in Val Loss. Patience: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered! Validation loss hasn't improved for {patience} epochs.")
                break
        
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), f"models/automapper_epoch_{epoch+1}.pth")

if __name__ == "__main__":
    train()