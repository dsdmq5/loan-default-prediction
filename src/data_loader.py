"""
Module de chargement des données.
Gère le téléchargement et le chargement du dataset Home Credit Default Risk.
"""

import os
import pandas as pd
import numpy as np


# Chemins par défaut
RAW_DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
PROCESSED_DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'processed')


def load_raw_data(filename='application_train.csv', data_dir=None):
    """
    Charge le fichier CSV brut du dataset Home Credit.
    
    Parameters
    ----------
    filename : str
        Nom du fichier CSV à charger.
    data_dir : str, optional
        Répertoire contenant les données. Par défaut : data/raw/
    
    Returns
    -------
    pd.DataFrame
        DataFrame contenant les données brutes.
    """
    if data_dir is None:
        data_dir = RAW_DATA_DIR
    
    filepath = os.path.join(data_dir, filename)
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Fichier non trouvé : {filepath}\n"
            f"Veuillez télécharger le dataset depuis :\n"
            f"https://www.kaggle.com/competitions/home-credit-default-risk/data\n"
            f"et placer les fichiers CSV dans le dossier : {data_dir}"
        )
    
    print(f"Chargement de {filename}...")
    df = pd.read_csv(filepath)
    print(f"  → {df.shape[0]} lignes, {df.shape[1]} colonnes chargées.")
    return df


def load_processed_data(filename='processed_data.csv', data_dir=None):
    """
    Charge les données prétraitées.
    
    Parameters
    ----------
    filename : str
        Nom du fichier prétraité.
    data_dir : str, optional
        Répertoire contenant les données prétraitées.
    
    Returns
    -------
    pd.DataFrame
    """
    if data_dir is None:
        data_dir = PROCESSED_DATA_DIR
    
    filepath = os.path.join(data_dir, filename)
    
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Données prétraitées non trouvées : {filepath}\n"
            f"Veuillez d'abord exécuter le notebook 02_Preprocessing.ipynb"
        )
    
    df = pd.read_csv(filepath)
    print(f"Données prétraitées chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes.")
    return df


def get_data_summary(df):
    """
    Affiche un résumé rapide du DataFrame.
    
    Parameters
    ----------
    df : pd.DataFrame
    """
    print("=" * 60)
    print("RÉSUMÉ DU DATASET")
    print("=" * 60)
    print(f"Dimensions : {df.shape[0]} lignes × {df.shape[1]} colonnes")
    print(f"\nTypes de données :")
    print(df.dtypes.value_counts())
    print(f"\nValeurs manquantes (top 10) :")
    missing = df.isnull().sum().sort_values(ascending=False)
    missing_pct = (missing / len(df) * 100).round(2)
    missing_df = pd.DataFrame({'Manquantes': missing, '%': missing_pct})
    print(missing_df[missing_df['Manquantes'] > 0].head(10))
    
    if 'TARGET' in df.columns:
        print(f"\nDistribution de la variable cible (TARGET) :")
        target_counts = df['TARGET'].value_counts()
        print(f"  0 (Remboursement normal) : {target_counts[0]} ({target_counts[0]/len(df)*100:.1f}%)")
        print(f"  1 (Défaut de paiement)   : {target_counts[1]} ({target_counts[1]/len(df)*100:.1f}%)")
    print("=" * 60)
