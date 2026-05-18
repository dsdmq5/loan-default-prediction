"""
Module de définition des modèles.
Modèles ML classiques (Régression Logistique, Random Forest) et Deep Learning (MLP).
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


def build_logistic_regression(random_state=42):
    """
    Construit un modèle de Régression Logistique.
    
    Parameters
    ----------
    random_state : int
    
    Returns
    -------
    LogisticRegression
    """
    model = LogisticRegression(
        max_iter=1000,
        random_state=random_state,
        solver='lbfgs',
        class_weight='balanced'  # Gère le déséquilibre des classes
    )
    print("Modèle : Régression Logistique")
    print("  - solver: lbfgs")
    print("  - class_weight: balanced")
    print("  - max_iter: 1000")
    return model


def build_random_forest(n_estimators=100, random_state=42):
    """
    Construit un modèle Random Forest.
    
    Parameters
    ----------
    n_estimators : int
        Nombre d'arbres.
    random_state : int
    
    Returns
    -------
    RandomForestClassifier
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        class_weight='balanced',
        n_jobs=-1
    )
    print(f"Modèle : Random Forest")
    print(f"  - n_estimators: {n_estimators}")
    print(f"  - class_weight: balanced")
    print(f"  - n_jobs: -1 (parallèle)")
    return model


def build_mlp(input_dim, learning_rate=0.001):
    """
    Construit un modèle MLP (Multi-Layer Perceptron) avec PyTorch.
    Architecture : [64 → 32 → 1]
    
    Parameters
    ----------
    input_dim : int
        Nombre de features en entrée.
    learning_rate : float
        Taux d'apprentissage pour Adam.
    
    Returns
    -------
    torch.nn.Module
    """
    import torch
    import torch.nn as nn
    
    class MLP(nn.Module):
        def __init__(self, input_dim):
            super(MLP, self).__init__()
            self.network = nn.Sequential(
                # Couche d'entrée + première couche cachée
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.BatchNorm1d(64),
                nn.Dropout(0.3),
                
                # Deuxième couche cachée
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.BatchNorm1d(32),
                nn.Dropout(0.2),
                
                # Couche de sortie
                nn.Linear(32, 1),
                nn.Sigmoid()
            )
        
        def forward(self, x):
            return self.network(x)
    
    model = MLP(input_dim)
    
    print("Modèle : MLP (Multi-Layer Perceptron) - PyTorch")
    print(f"  Architecture : {input_dim} → 64 (ReLU) → 32 (ReLU) → 1 (Sigmoid)")
    print(f"  Optimiseur : Adam (lr={learning_rate})")
    print(f"  Loss : Binary Crossentropy")
    print(f"  Régularisation : BatchNorm + Dropout (0.3, 0.2)")
    
    return model


def train_ml_model(model, X_train, y_train):
    """
    Entraîne un modèle ML classique (sklearn).
    
    Parameters
    ----------
    model : sklearn estimator
    X_train : array-like
    y_train : array-like
    
    Returns
    -------
    Modèle entraîné.
    """
    print(f"\nEntraînement de {model.__class__.__name__}...")
    model.fit(X_train, y_train)
    print("  ✓ Entraînement terminé.")
    return model


def train_mlp(model, X_train, y_train, X_val=None, y_val=None,
              epochs=50, batch_size=256, class_weight=None):
    """
    Entraîne le modèle MLP avec PyTorch.
    
    Parameters
    ----------
    model : torch.nn.Module
    X_train, y_train : données d'entraînement
    X_val, y_val : données de validation (optionnel)
    epochs : int
    batch_size : int
    class_weight : dict, optional (non utilisé dans cette version)
    
    Returns
    -------
    tuple
        (model, history)
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    
    # Préparation des données
    X_train_tensor = torch.FloatTensor(X_train)
    y_train_tensor = torch.FloatTensor(y_train).unsqueeze(1)
    
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Configuration du dispositif (CPU)
    device = torch.device('cpu')
    model = model.to(device)
    
    # Fonction de perte et optimiseur
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Pour validation
    has_val = X_val is not None and y_val is not None
    if has_val:
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.FloatTensor(y_val).unsqueeze(1)
    
    # Historique d'entraînement
    history = {
        'loss': [],
        'val_loss': [],
        'auc': [],
        'val_auc': []
    }
    
    best_val_auc = 0
    patience = 5
    patience_counter = 0
    
    print(f"\nEntraînement du MLP ({epochs} epochs, batch_size={batch_size})...")
    
    for epoch in range(epochs):
        # Entraînement
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
            predicted = (outputs >= 0.5).float()
            train_correct += (predicted == batch_y).sum().item()
            train_total += batch_y.size(0)
        
        train_loss /= train_total
        train_auc = train_correct / train_total
        history['loss'].append(train_loss)
        history['auc'].append(train_auc)
        
        # Validation
        if has_val:
            model.eval()
            with torch.no_grad():
                val_outputs = model(X_val_tensor.to(device))
                val_loss = criterion(val_outputs, y_val_tensor.to(device)).item()
                val_predicted = (val_outputs >= 0.5).float()
                val_auc = (val_predicted == y_val_tensor.to(device)).sum().item() / len(y_val)
            
            history['val_loss'].append(val_loss)
            history['val_auc'].append(val_auc)
            
            # Early stopping
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"  Early stopping à l'epoch {epoch+1}")
                model.load_state_dict(best_model_state)
                break
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f}, AUC: {train_auc:.4f}, Val Loss: {val_loss:.4f}, Val AUC: {val_auc:.4f}")
        else:
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs} - Loss: {train_loss:.4f}, AUC: {train_auc:.4f}")
    
    print("  ✓ Entraînement terminé.")
    return model, history
