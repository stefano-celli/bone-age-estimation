import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
import pandas as pd
from PIL import Image
import os
from tqdm import tqdm

# ==================== CONFIGURAZIONE ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Modalità Inferenza usando: {DEVICE}")

BASE_DIR = r'C:\Users\angel\Downloads\Test_AI\archive'
# Path del file CSV del TEST e della cartella immagini del TEST
TEST_CSV = os.path.join(BASE_DIR, 'boneage-test-dataset.csv')
TEST_IMG_DIR = os.path.join(BASE_DIR, r'boneage-test-dataset\boneage-test-dataset')

MODEL_WEIGHTS = 'best_bone_age_model.pth'  # file generato
IMG_SIZE = 384
BATCH_SIZE = 16

# ==================== DATASET DI TEST ====================
class BoneAgeTestDataset(Dataset):
    def __init__(self, df, img_dir, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = str(row['Case ID']) if 'Case ID' in row else str(row['id']) # Gestisce i nomi delle colonne di Kaggle
        
        img_path = os.path.join(self.img_dir, f"{img_id}.png")
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        is_male = row.get('male', row.get('sex', 'M') == 'M')
        gender = torch.tensor([1.0 if is_male else 0.0], dtype=torch.float32)
        
        return img_id, image, gender

# Trasformazione per il Test (Identica al Validation)
test_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ==================== ARCHITETTURA DEL MODELLO ====================
class BoneAgeNet(nn.Module):
    def __init__(self):
        super(BoneAgeNet, self).__init__()
        self.backbone = models.resnet50(weights=None) # Non scarichiamo più i pesi ImageNet
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.fc = nn.Sequential(
            nn.Linear(in_features + 1, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )

    def forward(self, image, gender):
        img_features = self.backbone(image)
        combined = torch.cat((img_features, gender), dim=1)
        output = self.fc(combined)
        return output

# ==================== FUNZIONE MAIN ====================
def main():
    print("Caricamento dataset di test...")
    df_test = pd.read_csv(TEST_CSV)
    
    test_dataset = BoneAgeTestDataset(df_test, TEST_IMG_DIR, test_transform)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    print("Inizializzazione del modello...")
    model = BoneAgeNet().to(DEVICE)
    
    # caricamento modello addestrato
    model.load_state_dict(torch.load(MODEL_WEIGHTS, map_location=DEVICE))
    model.eval()

    ids_list = []
    predictions_list =[]

    print("Inizio calcolo delle previsioni...")
    with torch.no_grad(): # Niente calcolo gradienti per risparmio RAM e tempo(lavorato in locale)
        for img_ids, images, genders in tqdm(test_loader, desc="Testing"):
            images = images.to(DEVICE)
            genders = genders.to(DEVICE)
            
            # Previsione dell'età
            outputs = model(images, genders)
            
            # Numeri previsioni
            preds = outputs.squeeze().cpu().numpy().tolist()

            if type(preds) is not list:
                preds = [preds]
                
            ids_list.extend(img_ids)
            predictions_list.extend(preds)

    # Creazione file Kaggle
    print("\nSalvataggio del file submission.csv...")
    submission_df = pd.DataFrame({
        'id': ids_list,
        'boneage': predictions_list
    })
    
    submission_df.to_csv('submission.csv', index=False)
    print("Finito! Trovi il file 'submission.csv' nella tua cartella.")

if __name__ == '__main__':
    main()