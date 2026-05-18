"""
Script pour entraîner les 3 modèles (Régression Logistique, Random Forest, MLP)
et les sauvegarder pour l'interface Streamlit.
"""

import pandas as pd
import numpy as np
import joblib
import os
import time
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

print("=" * 60)
print("ENTRAÎNEMENT DES 3 MODÈLES")
print("=" * 60)

# Features sélectionnées
SELECTED_FEATURES = [
    'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE',
    'CODE_GENDER', 'DAYS_BIRTH', 'CNT_CHILDREN', 'CNT_FAM_MEMBERS',
    'DAYS_EMPLOYED', 'NAME_EDUCATION_TYPE', 'NAME_FAMILY_STATUS',
    'NAME_HOUSING_TYPE', 'NAME_INCOME_TYPE', 'NAME_CONTRACT_TYPE',
    'FLAG_OWN_CAR', 'FLAG_OWN_REALTY',
    'EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3',
]

# 1. Charger les données
print("\n[1/6] Chargement des données...")
df = pd.read_csv('data/raw/application_train.csv')
print(f"  → {df.shape[0]} clients chargés")

# Garder les features + TARGET
df = df[SELECTED_FEATURES + ['TARGET']].copy()

# Traiter DAYS_EMPLOYED aberrant
df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)

# 2. Prétraitement
print("\n[2/6] Prétraitement des données...")

# Imputation
for col in df.select_dtypes(include=[np.number]).columns:
    df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# Sauvegarder les valeurs catégorielles pour l'interface
categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
categorical_values = {col: df[col].unique().tolist() for col in categorical_columns}

# Encoder
label_encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le

# Séparer X et y
X = df.drop(columns=['TARGET'])
y = df['TARGET']
feature_order = X.columns.tolist()

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Normaliser
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Stocker les métriques
metrics_all = {}

# 3. Régression Logistique
print("\n[3/6] Entraînement de la Régression Logistique...")
start = time.time()
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    class_weight='balanced',
    solver='lbfgs'
)
lr_model.fit(X_train_scaled, y_train)
lr_time = time.time() - start

lr_pred = lr_model.predict(X_test_scaled)
lr_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

metrics_all['Régression Logistique'] = {
    'accuracy': accuracy_score(y_test, lr_pred),
    'f1_score': f1_score(y_test, lr_pred),
    'auc_roc': roc_auc_score(y_test, lr_proba),
    'train_time': lr_time
}
print(f"  ✓ AUC: {metrics_all['Régression Logistique']['auc_roc']:.4f} (en {lr_time:.1f}s)")

# 4. Random Forest
print("\n[4/6] Entraînement du Random Forest...")
start = time.time()
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1,
    max_depth=10
)
rf_model.fit(X_train_scaled, y_train)
rf_time = time.time() - start

rf_pred = rf_model.predict(X_test_scaled)
rf_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

metrics_all['Random Forest'] = {
    'accuracy': accuracy_score(y_test, rf_pred),
    'f1_score': f1_score(y_test, rf_pred),
    'auc_roc': roc_auc_score(y_test, rf_proba),
    'train_time': rf_time
}
print(f"  ✓ AUC: {metrics_all['Random Forest']['auc_roc']:.4f} (en {rf_time:.1f}s)")

# 5. MLP (Deep Learning)
print("\n[5/6] Entraînement du MLP (Deep Learning)...")

class MLP(nn.Module):
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.network(x)

start = time.time()
input_dim = X_train_scaled.shape[1]
mlp_model = MLP(input_dim)

# Préparation des données
X_train_tensor = torch.FloatTensor(X_train_scaled)
y_train_tensor = torch.FloatTensor(y_train.values).unsqueeze(1)
X_test_tensor = torch.FloatTensor(X_test_scaled)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# Pondération pour le déséquilibre
pos_weight = torch.tensor([(y_train == 0).sum() / (y_train == 1).sum()])
criterion = nn.BCELoss()
optimizer = torch.optim.Adam(mlp_model.parameters(), lr=0.001)

# Entraînement
EPOCHS = 20
print(f"  Architecture : {input_dim} → 64 → 32 → 1")
for epoch in range(EPOCHS):
    mlp_model.train()
    total_loss = 0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = mlp_model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    if (epoch + 1) % 5 == 0:
        print(f"    Epoch {epoch+1}/{EPOCHS} - Loss: {total_loss/len(train_loader):.4f}")

mlp_time = time.time() - start

# Évaluation
mlp_model.eval()
with torch.no_grad():
    mlp_proba = mlp_model(X_test_tensor).numpy().ravel()
mlp_pred = (mlp_proba >= 0.5).astype(int)

metrics_all['MLP (Deep Learning)'] = {
    'accuracy': accuracy_score(y_test, mlp_pred),
    'f1_score': f1_score(y_test, mlp_pred),
    'auc_roc': roc_auc_score(y_test, mlp_proba),
    'train_time': mlp_time
}
print(f"  ✓ AUC: {metrics_all['MLP (Deep Learning)']['auc_roc']:.4f} (en {mlp_time:.1f}s)")

# 6. Sauvegarder tous les modèles
print("\n[6/6] Sauvegarde des modèles...")
os.makedirs('models', exist_ok=True)

artifacts = {
    'lr_model': lr_model,
    'rf_model': rf_model,
    'mlp_state_dict': mlp_model.state_dict(),
    'mlp_input_dim': input_dim,
    'scaler': scaler,
    'label_encoders': label_encoders,
    'feature_order': feature_order,
    'categorical_values': categorical_values,
    'selected_features': SELECTED_FEATURES,
    'metrics': metrics_all,
}

joblib.dump(artifacts, 'models/all_models.pkl')
print("  ✓ Tous les modèles sauvegardés : models/all_models.pkl")

# Récapitulatif
print("\n" + "=" * 60)
print("RÉCAPITULATIF DES PERFORMANCES")
print("=" * 60)
print(f"\n{'Modèle':<25} {'Accuracy':<12} {'F1-Score':<12} {'AUC-ROC':<12} {'Temps (s)':<12}")
print("-" * 75)
for name, m in metrics_all.items():
    print(f"{name:<25} {m['accuracy']:<12.4f} {m['f1_score']:<12.4f} {m['auc_roc']:<12.4f} {m['train_time']:<12.1f}")

print("\n" + "=" * 60)
print("✓ ENTRAÎNEMENT TERMINÉ — Lance l'interface :")
print("   streamlit run app.py")
print("=" * 60)
