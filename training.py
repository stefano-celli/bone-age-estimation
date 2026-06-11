import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
import pandas as pd
from PIL import Image
import os
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import train_test_split

# ==================== CONFIG ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Usando: {DEVICE}")

# Path
BASE_DIR = r'C:\Users\angel\Downloads\Test_AI\archive'
TRAIN_CSV = os.path.join(BASE_DIR, 'boneage-training-dataset.csv')
TRAIN_IMG_DIR = os.path.join(BASE_DIR, r'boneage-training-dataset\boneage-training-dataset')
TEST_IMG_DIR = os.path.join(BASE_DIR, r'boneage-test-dataset\boneage-test-dataset')

IMG_SIZE = 384          
BATCH_SIZE = 16         
EPOCHS = 10             
LR = 1e-4

# ==================== DATASET ====================
class BoneAgeDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, f"{row['id']}.png")
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        age = torch.tensor([row['boneage']], dtype=torch.float32)
        # Assicuriamoci che il genere abbia la dimensione [1] per concatenarlo dopo
        gender = torch.tensor([1.0 if row['male'] else 0.0], dtype=torch.float32) 
        
        return image, age, gender

# Trasformazioni con Normalizzazione ImageNet (3 canali)
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), 
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ==================== MODELLO CUSTOM (Immagine + Genere) ====================
class BoneAgeNet(nn.Module):
    def __init__(self):
        super(BoneAgeNet, self).__init__()
        # Caricamento ResNet preaddestrata (risparmio tempo partendo da rete gia addrestata)
        self.backbone = models.resnet50(weights='IMAGENET1K_V1')
        in_features = self.backbone.fc.in_features
        
        # Rimuoviamo l'ultimo layer della ResNet (sostituendolo con Identity)
        self.backbone.fc = nn.Identity()
        
        # Creiamo un nuovo blocco fully connected
        # in_features (2048) + 1 (il genere) = 2049
        self.fc = nn.Sequential(
            nn.Linear(in_features + 1, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)   # output: età in mesi
        )

    def forward(self, image, gender):
        # Estrai le feature dall'immagine (Output: [Batch, 2048])
        img_features = self.backbone(image)
        
        # Concatena le feature dell'immagine con il tensore del genere (Output: [Batch, 2049])
        combined = torch.cat((img_features, gender), dim=1)
        
        # Passa tutto al layer finale
        output = self.fc(combined)
        return output

# ==================== FUNZIONE MAIN ====================
def main():
    # Carica dati
    df = pd.read_csv(TRAIN_CSV)
    df['id'] = df['id'].astype(str)

    # Split train / validation
    train_df, val_df = train_test_split(df, test_size=0.15, random_state=42)

    train_dataset = BoneAgeDataset(train_df, TRAIN_IMG_DIR, train_transform)
    val_dataset = BoneAgeDataset(val_df, TRAIN_IMG_DIR, val_transform)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    # ---------------------------------------------------------
    # 1. SANITY CHECK: Controlliamo il primo batch di dati
    # ---------------------------------------------------------
    print("\n" + "="*30)
    print(" SANITY CHECK DATI INIZIALE")
    sample_imgs, sample_ages, sample_genders = next(iter(train_loader))
    print(f"-> Shape Immagini: {sample_imgs.shape} (Atteso: [Batch, 3, 384, 384])")
    print(f"-> Shape Età:      {sample_ages.shape} (Atteso: [Batch, 1])")
    print(f"-> Shape Genere:   {sample_genders.shape} (Atteso: [Batch, 1])")
    
    # Stampiamo i primi 3 pazienti per vedere se hanno senso
    print("\nEsempio primi 3 pazienti nel batch:")
    for i in range(3):
        sesso = "Maschio" if sample_genders[i].item() == 1.0 else "Femmina"
        eta = sample_ages[i].item()
        print(f" - Paziente {i+1}: Sesso: {sesso}, Età ossea: {eta:.1f} mesi")
    print("="*30 + "\n")

    # Inizializza modello custom, loss, optimizer
    model = BoneAgeNet().to(DEVICE)
    
    criterion = nn.L1Loss()  # MAE
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    best_mae = float('inf')

    # Training Loop
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0
        
        for images, ages, genders in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Training]"):
            images = images.to(DEVICE)
            ages = ages.to(DEVICE)
            genders = genders.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images, genders)
            loss = criterion(outputs, ages)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0
        
        # Variabili per salvare l'ultimo batch e stamparlo come esempio
        last_ages = None
        last_outputs = None

        with torch.no_grad():
            for images, ages, genders in tqdm(val_loader, desc=f"Epoch {epoch+1}/{EPOCHS} [Validation]"):
                images = images.to(DEVICE)
                ages = ages.to(DEVICE)
                genders = genders.to(DEVICE)
                
                outputs = model(images, genders)
                val_loss += criterion(outputs, ages).item()
                
                # Salviamo le età e le previsioni dell'ultimo batch per stamparle
                last_ages = ages
                last_outputs = outputs
        
        train_loss /= len(train_loader)
        val_mae = val_loss / len(val_loader)
        
        # ---------------------------------------------------------
        # 2. ANTEPRIMA PREVISIONI (Live Preview)
        # ---------------------------------------------------------
        print(f"\n--- RISULTATI EPOCA {epoch+1} ---")
        print(f"Loss di Training (MAE): {train_loss:.2f} mesi")
        print(f"Errore sul Validation (MAE): {val_mae:.2f} mesi")
        
        # Estraiamo i primi 5 elementi dell'ultimo batch processato
        print("\n ESEMPIO DI PREVISIONI REALI DAL MODELLO:")
        reali =[round(x, 1) for x in last_ages[:5].squeeze().tolist()]
        previsti =[round(x, 1) for x in last_outputs[:5].squeeze().tolist()]
        
        for i in range(len(reali)):
            errore = abs(reali[i] - previsti[i])
            print(f"  Paziente {i+1} | Reale: {reali[i]:>5.1f} | Previsto dal modello: {previsti[i]:>5.1f} | Sbagliato di: {errore:.1f} mesi")
        print("-" * 35)
        
        scheduler.step(val_mae)
        
        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model.state_dict(), 'best_bone_age_model.pth')
            print(f" NUOVO RECORD! Modello salvato (Miglior MAE: {best_mae:.2f} mesi)\n")
        else:
            print("\n")

    print(f"Training completato! Miglior MAE di validazione assoluto: {best_mae:.2f} mesi")

if __name__ == '__main__':
    main()