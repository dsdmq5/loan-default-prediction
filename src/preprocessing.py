"""
Module de prétraitement des données.
Gestion des valeurs manquantes, encodage et normalisation.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split


def handle_missing_values(df, strategy='median_mode'):
    """
    Gère les valeurs manquantes.
    - Variables numériques : imputation par la médiane
    - Variables catégorielles : imputation par le mode
    
    Parameters
    ----------
    df : pd.DataFrame
    strategy : str
        Stratégie d'imputation ('median_mode' par défaut)
    
    Returns
    -------
    pd.DataFrame
        DataFrame sans valeurs manquantes.
    """
    df_clean = df.copy()
    
    # Variables numériques → médiane
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
    
    # Variables catégorielles → mode
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if df_clean[col].isnull().sum() > 0:
            mode_val = df_clean[col].mode()[0]
            df_clean[col].fillna(mode_val, inplace=True)
    
    print(f"Valeurs manquantes restantes : {df_clean.isnull().sum().sum()}")
    return df_clean


def encode_categorical(df, method='mixed'):
    """
    Encode les variables catégorielles.
    - Variables binaires (2 catégories) : Label Encoding
    - Variables multi-catégories : One-Hot Encoding
    
    Parameters
    ----------
    df : pd.DataFrame
    method : str
        'mixed' (défaut), 'onehot', ou 'label'
    
    Returns
    -------
    pd.DataFrame
        DataFrame avec variables encodées.
    """
    df_encoded = df.copy()
    categorical_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()
    
    if method == 'mixed':
        label_encoded = []
        onehot_encoded = []
        
        for col in categorical_cols:
            n_unique = df_encoded[col].nunique()
            if n_unique == 2:
                # Label Encoding pour les variables binaires
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col])
                label_encoded.append(col)
            else:
                onehot_encoded.append(col)
        
        # One-Hot Encoding pour les variables multi-catégories
        if onehot_encoded:
            df_encoded = pd.get_dummies(df_encoded, columns=onehot_encoded, drop_first=True)
        
        print(f"Label Encoding appliqué à {len(label_encoded)} colonnes : {label_encoded}")
        print(f"One-Hot Encoding appliqué à {len(onehot_encoded)} colonnes")
    
    elif method == 'onehot':
        df_encoded = pd.get_dummies(df_encoded, columns=categorical_cols, drop_first=True)
        print(f"One-Hot Encoding appliqué à {len(categorical_cols)} colonnes")
    
    elif method == 'label':
        le = LabelEncoder()
        for col in categorical_cols:
            df_encoded[col] = le.fit_transform(df_encoded[col])
        print(f"Label Encoding appliqué à {len(categorical_cols)} colonnes")
    
    print(f"Nombre de features après encodage : {df_encoded.shape[1]}")
    return df_encoded


def normalize_features(X_train, X_test):
    """
    Normalise les features avec StandardScaler.
    Fit sur le train, transform sur train et test.
    
    Parameters
    ----------
    X_train : pd.DataFrame ou np.ndarray
    X_test : pd.DataFrame ou np.ndarray
    
    Returns
    -------
    tuple
        (X_train_scaled, X_test_scaled, scaler)
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Normalisation appliquée (StandardScaler)")
    print(f"  Train : mean ≈ {X_train_scaled.mean():.4f}, std ≈ {X_train_scaled.std():.4f}")
    return X_train_scaled, X_test_scaled, scaler


def split_data(df, target_col='TARGET', test_size=0.2, random_state=42):
    """
    Sépare les données en ensembles d'entraînement et de test.
    
    Parameters
    ----------
    df : pd.DataFrame
    target_col : str
        Nom de la colonne cible.
    test_size : float
        Proportion du jeu de test.
    random_state : int
        Graine aléatoire pour la reproductibilité.
    
    Returns
    -------
    tuple
        (X_train, X_test, y_train, y_test)
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Split des données (test_size={test_size}) :")
    print(f"  Train : {X_train.shape[0]} échantillons")
    print(f"  Test  : {X_test.shape[0]} échantillons")
    print(f"  Distribution TARGET (train) : {y_train.value_counts(normalize=True).to_dict()}")
    return X_train, X_test, y_train, y_test


def remove_high_missing_columns(df, threshold=0.5):
    """
    Supprime les colonnes ayant plus de `threshold` % de valeurs manquantes.
    
    Parameters
    ----------
    df : pd.DataFrame
    threshold : float
        Seuil de suppression (0.5 = 50% de valeurs manquantes).
    
    Returns
    -------
    pd.DataFrame
    """
    missing_pct = df.isnull().sum() / len(df)
    cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
    
    df_reduced = df.drop(columns=cols_to_drop)
    print(f"Colonnes supprimées (>{threshold*100:.0f}% manquantes) : {len(cols_to_drop)}")
    print(f"  Colonnes restantes : {df_reduced.shape[1]}")
    return df_reduced
