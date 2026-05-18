# Prédiction du Défaut de Remboursement de Prêt (Loan Default Prediction)

## ENSA Tanger · Année académique 2024–2025

### Membres du groupe
- Abdourhman Mohammed Alhendi
- Bekkari Amr
- Badr Ameur EL Idrissi

---

## Description du Projet

Ce projet vise à construire un système de scoring de crédit en comparant des modèles de Machine Learning classiques (Régression Logistique et Random Forest) à un modèle de Deep Learning (MLP), afin de prédire si un emprunteur va rembourser ou non son prêt.

## Structure du Projet

```
loan-default-prediction/
├── data/
│   ├── raw/                  # Données brutes (non versionnées)
│   └── processed/            # Données prétraitées
├── notebooks/
│   ├── 01_EDA.ipynb                    # Phase 1 : Exploration & Analyse
│   ├── 02_Preprocessing.ipynb          # Phase 1 : Prétraitement
│   ├── 03_Feature_Engineering.ipynb    # Phase 2 : Feature Engineering
│   ├── 04_ML_Models.ipynb              # Phase 3 : Modèles ML classiques
│   ├── 05_DL_Model.ipynb               # Phase 3 : Modèle Deep Learning (MLP)
│   └── 06_Evaluation.ipynb             # Phase 4 : Évaluation & Comparaison
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # Chargement des données
│   ├── preprocessing.py      # Fonctions de prétraitement
│   ├── feature_engineering.py # Création de variables dérivées
│   ├── models.py             # Définition des modèles
│   └── evaluation.py         # Métriques et visualisations
├── reports/
│   └── figures/              # Graphiques générés
├── requirements.txt
├── .gitignore
└── README.md
```

## Dataset

- **Principal** : [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/competitions/home-credit-default-risk)
  - ~300 000 demandes de prêt, 120+ variables
- **Alternatif** : [LendingClub Loan Data](https://www.kaggle.com/datasets/wordsforthewise/lending-club) — ~890 000 prêts, 74 variables

## Installation

```bash
pip install -r requirements.txt
```

## Méthodologie

| Phase | Étape | Outils |
|-------|-------|--------|
| Phase 1 | Exploration & Analyse (EDA) | Pandas, Matplotlib, Seaborn |
| Phase 1 | Prétraitement | Imputation, Encodage, Normalisation |
| Phase 2 | Feature Engineering | Ratios financiers (dette/revenu, crédit/revenu) |
| Phase 3 | Modèles ML | Régression Logistique, Random Forest |
| Phase 3 | Modèle DL | MLP (Keras/TensorFlow) [64 → 32 → 1] |
| Phase 4 | Évaluation | Accuracy, AUC-ROC, F1-score, Matrice de confusion |

## Technologies

- Python 3.10+
- Scikit-learn
- TensorFlow / Keras
- Pandas, NumPy, Matplotlib, Seaborn
- Jupyter Notebook / Google Colab
