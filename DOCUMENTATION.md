# 📚 Documentation Complète du Projet

# Prédiction du Défaut de Remboursement de Prêt
## (Loan Default Prediction)

**ENSA Tanger · Année académique 2024–2025**

**Membres du groupe** :
- Abdourhman Mohammed Alhendi
- Bekkari Amr
- Badr Ameur EL Idrissi

---

## 📑 Table des Matières

1. [Vue d'ensemble du projet](#1-vue-densemble-du-projet)
2. [Le Dataset Home Credit Default Risk](#2-le-dataset-home-credit-default-risk)
3. [Structure du projet](#3-structure-du-projet)
4. [Description détaillée de chaque fichier](#4-description-détaillée-de-chaque-fichier)
5. [Méthodologie complète](#5-méthodologie-complète)
6. [Comment exécuter le projet](#6-comment-exécuter-le-projet)
7. [Glossaire des termes techniques](#7-glossaire-des-termes-techniques)

---

## 1. Vue d'ensemble du projet

### 🎯 Objectif

Construire un système de **scoring de crédit** qui prédit si un emprunteur va **rembourser** ou **faire défaut** sur son prêt, en utilisant ses données socio-économiques et financières.

### ❓ Question centrale

> *Peut-on prédire avec précision si un emprunteur va rembourser ou non son prêt, en exploitant ses données socio-économiques et financières ?*

### 💡 Approche

Comparer **trois modèles** différents :

| Type | Modèle | Description |
|------|--------|-------------|
| ML Classique | **Régression Logistique** | Modèle linéaire simple et interprétable |
| ML Classique | **Random Forest** | Ensemble d'arbres de décision (non-linéaire) |
| Deep Learning | **MLP** (Multi-Layer Perceptron) | Réseau de neurones [64 → 32 → 1] |

### 📊 Métriques d'évaluation

Comme les classes sont déséquilibrées (~92% Normal vs ~8% Défaut), on utilise :
- **Accuracy** : Précision globale
- **F1-Score** : Compromis Précision/Rappel
- **AUC-ROC** : Capacité de discrimination (métrique principale)
- **Matrice de confusion** : Détails des erreurs

---

## 2. Le Dataset Home Credit Default Risk

### 📦 Source

Dataset : [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/competitions/home-credit-default-risk)

### 📁 Fichiers extraits dans `data/raw/`

| Fichier | Taille | Description |
|---------|--------|-------------|
| `application_train.csv` | 158 MB | **🎯 Fichier principal** : 307 511 demandes de prêt avec 122 colonnes (avec TARGET) |
| `application_test.csv` | ~25 MB | Données de test pour Kaggle (sans TARGET) — non utilisé |
| `bureau.csv` | ~170 MB | Crédits antérieurs déclarés au Bureau de Crédit |
| `bureau_balance.csv` | ~375 MB | Soldes mensuels des crédits Bureau |
| `previous_application.csv` | ~404 MB | Demandes de prêts précédentes chez Home Credit |
| `POS_CASH_balance.csv` | ~390 MB | Soldes mensuels des prêts POS et cash |
| `installments_payments.csv` | ~720 MB | Historique des paiements d'échéances |
| `credit_card_balance.csv` | ~430 MB | Soldes mensuels des cartes de crédit |
| `HomeCredit_columns_description.csv` | ~37 KB | Documentation des colonnes |
| `sample_submission.csv` | ~536 KB | Format de soumission Kaggle |

> **Note** : Pour ce projet, on utilise **uniquement `application_train.csv`** pour rester simple. Les autres fichiers contiennent des données complémentaires qui pourraient enrichir le modèle.

### 🎯 Variable cible : `TARGET`

| Valeur | Signification | Proportion |
|--------|---------------|------------|
| `0` | Remboursement normal | ~91.9% |
| `1` | Défaut de paiement | ~8.1% |

**⚠️ Déséquilibre des classes** : Ratio ~1:11, ce qui nécessite l'utilisation de `class_weight='balanced'` dans les modèles.

### 🔑 Features clés (colonnes importantes)

#### Informations financières
- `AMT_INCOME_TOTAL` : Revenu total du client
- `AMT_CREDIT` : Montant du crédit demandé
- `AMT_ANNUITY` : Annuité du prêt
- `AMT_GOODS_PRICE` : Prix du bien acheté

#### Informations démographiques
- `CODE_GENDER` : Genre (M/F)
- `DAYS_BIRTH` : Âge en jours (négatif)
- `CNT_FAM_MEMBERS` : Nombre de membres dans la famille
- `NAME_FAMILY_STATUS` : Situation familiale

#### Informations professionnelles
- `DAYS_EMPLOYED` : Ancienneté professionnelle en jours (négatif)
- `OCCUPATION_TYPE` : Type d'emploi
- `NAME_EDUCATION_TYPE` : Niveau d'éducation

#### Scores externes (très prédictifs)
- `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3` : Scores normalisés provenant de sources externes

#### Type de contrat
- `NAME_CONTRACT_TYPE` : Type de prêt (Cash loans / Revolving loans)
- `FLAG_OWN_CAR` : Possède une voiture (Y/N)
- `FLAG_OWN_REALTY` : Possède un bien immobilier (Y/N)

---

## 3. Structure du projet

```
loan-default-prediction/
│
├── 📁 data/
│   ├── 📁 raw/                          ← Données brutes (CSV de Kaggle)
│   │   ├── application_train.csv        ← Fichier principal (307k lignes)
│   │   ├── application_test.csv
│   │   ├── bureau.csv
│   │   ├── bureau_balance.csv
│   │   ├── credit_card_balance.csv
│   │   ├── installments_payments.csv
│   │   ├── POS_CASH_balance.csv
│   │   ├── previous_application.csv
│   │   ├── sample_submission.csv
│   │   └── HomeCredit_columns_description.csv
│   │
│   └── 📁 processed/                    ← Données prétraitées (générées)
│       ├── X_train.csv                  ← Features d'entraînement
│       ├── X_test.csv                   ← Features de test
│       ├── y_train.csv                  ← Target d'entraînement
│       ├── y_test.csv                   ← Target de test
│       ├── X_train_fe.csv               ← Avec Feature Engineering
│       ├── X_test_fe.csv                ← Avec Feature Engineering
│       ├── y_train_fe.csv
│       ├── y_test_fe.csv
│       ├── feature_names.csv            ← Noms des colonnes
│       ├── feature_names_fe.csv
│       ├── ml_results.pkl               ← Résultats des modèles ML
│       └── dl_results.pkl               ← Résultats du modèle DL
│
├── 📁 notebooks/                        ← Notebooks Jupyter par phase
│   ├── 01_EDA.ipynb                     ← Phase 1 : Exploration des données
│   ├── 02_Preprocessing.ipynb           ← Phase 1 : Prétraitement
│   ├── 03_Feature_Engineering.ipynb     ← Phase 2 : Création de variables
│   ├── 04_ML_Models.ipynb               ← Phase 3 : Modèles ML classiques
│   ├── 05_DL_Model.ipynb                ← Phase 3 : Modèle Deep Learning
│   └── 06_Evaluation.ipynb              ← Phase 4 : Comparaison finale
│
├── 📁 src/                              ← Code Python réutilisable
│   ├── __init__.py                      ← Marqueur de package Python
│   ├── data_loader.py                   ← Chargement des données
│   ├── preprocessing.py                 ← Fonctions de prétraitement
│   ├── feature_engineering.py           ← Création de ratios financiers
│   ├── models.py                        ← Définition des modèles ML/DL
│   └── evaluation.py                    ← Métriques et visualisations
│
├── 📁 reports/                          ← Rapports et graphiques
│   ├── final_metrics.csv                ← Tableau récapitulatif final
│   └── 📁 figures/                      ← Toutes les figures générées
│       ├── class_imbalance.png
│       ├── missing_values.png
│       ├── correlations_target.png
│       ├── correlation_heatmap.png
│       ├── numeric_distributions.png
│       ├── categorical_default_rates.png
│       ├── engineered_features.png
│       ├── feature_importance_rf.png
│       ├── cm_logistic_regression.png
│       ├── cm_random_forest.png
│       ├── cm_mlp.png
│       ├── confusion_matrices_comparison.png
│       ├── roc_ml_models.png
│       ├── roc_all_models.png
│       ├── precision_recall_curves.png
│       ├── metrics_comparison.png
│       ├── mlp_training_history.png
│       └── mlp_probability_distribution.png
│
├── 📁 models/                           ← Modèles entraînés sauvegardés
│   └── mlp_model.pth                    ← Modèle MLP (PyTorch)
│
├── 📄 README.md                         ← Documentation principale
├── 📄 DOCUMENTATION.md                  ← Ce fichier (documentation détaillée)
├── 📄 requirements.txt                  ← Dépendances Python
└── 📄 .gitignore                        ← Fichiers ignorés par Git
```

---

## 4. Description détaillée de chaque fichier

### 📂 Fichiers de configuration

#### `requirements.txt`
Liste les bibliothèques Python nécessaires :
```
numpy>=1.23.0          ← Calculs numériques
pandas>=1.5.0          ← Manipulation de données
matplotlib>=3.6.0      ← Graphiques de base
seaborn>=0.12.0        ← Graphiques statistiques
scikit-learn>=1.2.0    ← Modèles ML (Régression Logistique, Random Forest)
torch>=2.0.0           ← Deep Learning (MLP)
imbalanced-learn>=0.10.0 ← Gestion du déséquilibre
jupyter>=1.0.0         ← Notebooks
openpyxl>=3.0.0        ← Lecture Excel (optionnel)
```

#### `.gitignore`
Empêche Git de versionner :
- Les données brutes (trop volumineuses)
- Les fichiers Python compilés (`__pycache__`)
- Les modèles sauvegardés (`.h5`, `.pkl`)
- Les checkpoints Jupyter

#### `README.md`
Présentation rapide du projet (vue générale).

---

### 📂 Module `src/` — Code Python réutilisable

#### `src/__init__.py`
Marqueur Python pour faire de `src/` un package importable.

#### `src/data_loader.py`
**Rôle** : Chargement des données brutes et prétraitées.

**Fonctions principales** :
- `load_raw_data(filename)` : Charge un CSV depuis `data/raw/`
- `load_processed_data(filename)` : Charge depuis `data/processed/`
- `get_data_summary(df)` : Affiche un résumé du DataFrame (dimensions, types, manquantes, distribution TARGET)

**Exemple d'usage** :
```python
from src.data_loader import load_raw_data, get_data_summary
df = load_raw_data('application_train.csv')
get_data_summary(df)
```

#### `src/preprocessing.py`
**Rôle** : Prétraitement complet des données.

**Fonctions principales** :
- `remove_high_missing_columns(df, threshold=0.5)` : Supprime les colonnes avec >50% de valeurs manquantes
- `handle_missing_values(df)` : Imputation par médiane (numériques) ou mode (catégorielles)
- `encode_categorical(df, method='mixed')` : 
  - Label Encoding pour variables binaires (2 catégories)
  - One-Hot Encoding pour variables multi-catégories
- `normalize_features(X_train, X_test)` : StandardScaler (mean=0, std=1)
- `split_data(df, target_col='TARGET')` : Split train/test stratifié (80/20)

#### `src/feature_engineering.py`
**Rôle** : Création de variables dérivées.

**Variables créées** :

| Variable | Formule | Signification |
|----------|---------|---------------|
| `DEBT_INCOME_RATIO` | AMT_ANNUITY / AMT_INCOME_TOTAL | Charge de la dette par rapport au revenu |
| `CREDIT_INCOME_RATIO` | AMT_CREDIT / AMT_INCOME_TOTAL | Levier financier (combien de fois le revenu) |
| `ANNUITY_CREDIT_RATIO` | AMT_ANNUITY / AMT_CREDIT | Vitesse de remboursement |
| `INCOME_PER_PERSON` | AMT_INCOME_TOTAL / CNT_FAM_MEMBERS | Niveau de vie par personne |
| `EMPLOYED_YEARS_RATIO` | DAYS_EMPLOYED / DAYS_BIRTH | Stabilité professionnelle |
| `GOODS_CREDIT_RATIO` | AMT_GOODS_PRICE / AMT_CREDIT | Couverture du crédit par le bien |

**Fonctions** :
- `create_financial_ratios(df)` : Crée les 6 ratios ci-dessus
- `analyze_feature_importance(df)` : Affiche les corrélations avec TARGET

#### `src/models.py`
**Rôle** : Définition et entraînement des 3 modèles.

**Fonctions** :
- `build_logistic_regression()` : Régression Logistique avec class_weight='balanced'
- `build_random_forest(n_estimators=100)` : Random Forest avec 100 arbres
- `build_mlp(input_dim)` : MLP PyTorch [input → 64 → 32 → 1]
- `train_ml_model(model, X_train, y_train)` : Entraînement sklearn
- `train_mlp(model, X_train, y_train, X_val, y_val)` : Entraînement PyTorch avec Early Stopping

**Architecture du MLP** :
```
Input (n features)
   ↓
Linear(n → 64) + ReLU + BatchNorm + Dropout(0.3)
   ↓
Linear(64 → 32) + ReLU + BatchNorm + Dropout(0.2)
   ↓
Linear(32 → 1) + Sigmoid
   ↓
Probabilité de défaut [0, 1]
```

**Configuration MLP** :
- Optimiseur : Adam (lr=0.001)
- Loss : Binary Crossentropy
- Batch size : 256
- Epochs : 50 (avec Early Stopping patience=5)

#### `src/evaluation.py`
**Rôle** : Métriques et visualisations.

**Fonctions** :
- `evaluate_model(y_true, y_pred, y_proba, model_name)` : Calcule Accuracy, F1, AUC + classification_report
- `plot_confusion_matrix(...)` : Heatmap de la matrice de confusion
- `plot_roc_curves(results_dict)` : Courbes ROC comparatives
- `plot_metrics_comparison(metrics_list)` : Bar charts des métriques
- `plot_training_history(history)` : Courbes loss/AUC du MLP

---

### 📂 Notebooks `notebooks/` — Pipeline complet

#### 📓 `01_EDA.ipynb` — Exploration & Analyse

**Ce que fait le notebook** :

1. **Chargement** : Lit `application_train.csv` (307 511 lignes × 122 colonnes)
2. **Résumé** : Affiche les types, dimensions, valeurs manquantes
3. **Déséquilibre des classes** : Visualise la distribution de TARGET (camembert + bar chart)
4. **Valeurs manquantes** : Identifie les colonnes problématiques (top 30)
5. **Distributions** : Histogrammes des variables clés (revenu, crédit, âge, emploi) par TARGET
6. **Variables catégorielles** : Taux de défaut par genre, type de contrat, éducation, etc.
7. **Corrélations** :
   - Top 30 features les plus corrélées avec TARGET
   - Heatmap de corrélation entre variables clés (EXT_SOURCE_*, montants, dates)

**Outputs générés dans `reports/figures/`** :
- `class_imbalance.png`
- `missing_values.png`
- `numeric_distributions.png`
- `categorical_default_rates.png`
- `correlations_target.png`
- `correlation_heatmap.png`

**Conclusions clés** :
- Déséquilibre 1:11 → utiliser AUC-ROC et class_weight
- Variables EXT_SOURCE_1/2/3 très prédictives (corrélation négative)
- DAYS_EMPLOYED contient des valeurs aberrantes (365243)

#### 📓 `02_Preprocessing.ipynb` — Prétraitement

**Pipeline appliqué** :

1. **Suppression colonnes vides** : Supprime celles avec >50% de NaN
2. **Traitement DAYS_EMPLOYED** : 
   - Crée flag `DAYS_EMPLOYED_ANOMALY` pour les 365243
   - Remplace par NaN
3. **Suppression `SK_ID_CURR`** : Identifiant non prédictif
4. **Imputation** :
   - Variables numériques → médiane
   - Variables catégorielles → mode
5. **Encodage** :
   - Binaires (Y/N, M/F) → Label Encoding (0/1)
   - Multi-catégories → One-Hot Encoding (drop_first=True)
6. **Split** : 80% train / 20% test (stratifié sur TARGET)
7. **Normalisation** : StandardScaler (fit sur train, transform sur train+test)

**Outputs sauvegardés dans `data/processed/`** :
- `X_train.csv` (~246 000 × ~240 colonnes)
- `X_test.csv` (~61 500 × ~240 colonnes)
- `y_train.csv`, `y_test.csv`
- `feature_names.csv`

#### 📓 `03_Feature_Engineering.ipynb` — Création de variables

**Ce que fait le notebook** :

1. Charge les données **brutes** (avant encodage)
2. Crée **6 ratios financiers** (voir tableau ci-dessus)
3. Visualise les distributions des nouvelles variables par TARGET
4. Calcule les corrélations avec TARGET
5. Réapplique tout le pipeline de prétraitement
6. Sauvegarde les données enrichies

**Outputs sauvegardés dans `data/processed/`** :
- `X_train_fe.csv` (avec les 6 nouvelles features)
- `X_test_fe.csv`
- `y_train_fe.csv`, `y_test_fe.csv`
- `feature_names_fe.csv`

**Output figure** :
- `engineered_features.png` : Distributions des 6 ratios par TARGET

#### 📓 `04_ML_Models.ipynb` — Modèles ML classiques

**Ce que fait le notebook** :

1. Charge `X_train_fe.csv` et `X_test_fe.csv`
2. **Régression Logistique** :
   - Entraîne avec class_weight='balanced'
   - Prédit sur le test
   - Calcule Accuracy, F1, AUC-ROC
   - Affiche matrice de confusion
3. **Random Forest** :
   - Entraîne 100 arbres avec class_weight='balanced'
   - Prédit sur le test
   - Calcule métriques
   - Affiche matrice de confusion
4. **Importance des features** :
   - Top 20 features les plus importantes pour Random Forest
5. **Comparaison ML** :
   - Courbes ROC sur même graphique
   - Tableau comparatif

**Outputs** :
- `cm_logistic_regression.png`, `cm_random_forest.png`
- `feature_importance_rf.png`
- `roc_ml_models.png`
- `data/processed/ml_results.pkl` (sérialisation des résultats)

#### 📓 `05_DL_Model.ipynb` — Modèle Deep Learning

**Ce que fait le notebook** :

1. Charge les données prétraitées
2. Crée un ensemble de validation (15% du train)
3. Calcule `class_weight` pour gérer le déséquilibre
4. Construit le **MLP avec PyTorch** [input → 64 → 32 → 1]
5. **Entraînement** :
   - 50 epochs max
   - Batch size 256
   - Early Stopping (patience=5 sur val_auc)
6. Visualise les courbes d'entraînement (loss + AUC)
7. **Évaluation** :
   - Prédictions probabilistes
   - Matrice de confusion
   - Distribution des probabilités prédites
8. Sauvegarde le modèle PyTorch

**Outputs** :
- `mlp_training_history.png`
- `cm_mlp.png`
- `mlp_probability_distribution.png`
- `models/mlp_model.pth` (poids PyTorch)
- `data/processed/dl_results.pkl`

#### 📓 `06_Evaluation.ipynb` — Comparaison finale

**Ce que fait le notebook** :

1. Charge `ml_results.pkl` et `dl_results.pkl`
2. **Tableau comparatif** des 3 modèles (Accuracy, F1, AUC-ROC)
3. **Courbes ROC** des 3 modèles superposées
4. **Matrices de confusion** côte à côte
5. **Courbes Précision-Rappel** (utiles pour les classes déséquilibrées)
6. **Analyse comparative** ML vs Deep Learning
7. **Conclusions** et recommandations
8. Sauvegarde le rapport final dans `reports/final_metrics.csv`

**Outputs** :
- `metrics_comparison.png`
- `roc_all_models.png`
- `confusion_matrices_comparison.png`
- `precision_recall_curves.png`
- `reports/final_metrics.csv`

---

## 5. Méthodologie complète

### Phase 1 : EDA & Prétraitement

```
[Données brutes 307k × 122]
         ↓
[Suppression colonnes >50% NaN]
         ↓
[Traitement valeurs aberrantes (DAYS_EMPLOYED)]
         ↓
[Imputation médiane/mode]
         ↓
[Encodage Label + One-Hot]
         ↓
[Split 80/20 stratifié]
         ↓
[Normalisation StandardScaler]
         ↓
[Données prêtes ~246k × ~240]
```

### Phase 2 : Feature Engineering

```
6 nouvelles features créées :
  • DEBT_INCOME_RATIO
  • CREDIT_INCOME_RATIO
  • ANNUITY_CREDIT_RATIO
  • INCOME_PER_PERSON
  • EMPLOYED_YEARS_RATIO
  • GOODS_CREDIT_RATIO
```

### Phase 3 : Modélisation

```
┌─────────────────────────────────────────┐
│         3 modèles entraînés              │
├─────────────────────────────────────────┤
│  1. Régression Logistique  (sklearn)    │
│  2. Random Forest (100 arbres)          │
│  3. MLP [n→64→32→1] (PyTorch)           │
└─────────────────────────────────────────┘
```

### Phase 4 : Évaluation

```
Métriques calculées :
  ✓ Accuracy
  ✓ F1-Score
  ✓ AUC-ROC (principale)
  ✓ Matrice de confusion
  ✓ Courbes ROC
  ✓ Courbes Précision-Rappel
```

---

## 6. Comment exécuter le projet

### Prérequis

- **Python 3.10+** (testé avec Python 3.14)
- **pip** installé
- **8 GB RAM** minimum recommandé (les datasets sont volumineux)

### Installation

```bash
cd "c:\Users\asus\Downloads\ml dl\loan-default-prediction"
pip install -r requirements.txt
```

### Exécution des notebooks

```bash
jupyter notebook
```

Puis ouvrir et exécuter dans l'ordre :

| Ordre | Notebook | Durée approximative |
|-------|----------|---------------------|
| 1️⃣ | `01_EDA.ipynb` | ~2-3 min |
| 2️⃣ | `02_Preprocessing.ipynb` | ~3-5 min |
| 3️⃣ | `03_Feature_Engineering.ipynb` | ~3-5 min |
| 4️⃣ | `04_ML_Models.ipynb` | ~5-10 min (Random Forest est long) |
| 5️⃣ | `05_DL_Model.ipynb` | ~5-15 min (selon CPU) |
| 6️⃣ | `06_Evaluation.ipynb` | ~1-2 min |

### Pour chaque notebook

1. Cliquer sur la première cellule
2. Appuyer sur **Shift + Enter** pour exécuter
3. Continuer cellule par cellule, ou **Cell → Run All**

---

## 7. Glossaire des termes techniques

| Terme | Définition |
|-------|-----------|
| **AUC-ROC** | Area Under the ROC Curve — mesure la capacité du modèle à distinguer les classes (0.5=aléatoire, 1.0=parfait) |
| **F1-Score** | Moyenne harmonique entre Précision et Rappel (entre 0 et 1) |
| **Accuracy** | Proportion de bonnes prédictions (peut être trompeuse sur classes déséquilibrées) |
| **Précision** | TP / (TP + FP) — Parmi les prédictions positives, combien sont correctes ? |
| **Rappel (Recall)** | TP / (TP + FN) — Parmi les vrais positifs, combien sont détectés ? |
| **Matrice de confusion** | Tableau 2×2 montrant TP, TN, FP, FN |
| **TP / TN / FP / FN** | True Positive / True Negative / False Positive / False Negative |
| **One-Hot Encoding** | Transforme une variable catégorielle en plusieurs colonnes binaires |
| **Label Encoding** | Transforme une variable binaire en 0/1 |
| **StandardScaler** | Normalisation : `(x - mean) / std` → mean=0, std=1 |
| **class_weight='balanced'** | Pondère automatiquement les classes inversement à leur fréquence |
| **Stratified split** | Split qui préserve la proportion des classes dans train et test |
| **Early Stopping** | Arrête l'entraînement si la métrique de validation ne s'améliore plus |
| **Dropout** | Désactive aléatoirement des neurones pour éviter l'overfitting |
| **Batch Normalization** | Normalise les activations entre les couches pour stabiliser l'entraînement |
| **ReLU** | Rectified Linear Unit : `max(0, x)` |
| **Sigmoid** | Fonction qui mappe vers [0, 1] : `1 / (1 + e^-x)` |
| **Binary Crossentropy** | Loss adaptée à la classification binaire |
| **Adam** | Optimiseur adaptatif (combine Momentum et RMSprop) |
| **Epoch** | Un passage complet sur le dataset d'entraînement |
| **Batch** | Sous-ensemble du dataset utilisé pour une mise à jour des poids |
| **MLP** | Multi-Layer Perceptron — réseau de neurones feedforward |
| **EDA** | Exploratory Data Analysis (Analyse Exploratoire des Données) |
| **TARGET** | Variable cible à prédire (0=normal, 1=défaut) |
| **Imputation** | Remplacer les valeurs manquantes par une valeur estimée |

---

## 📊 Tableau récapitulatif final attendu

Après exécution complète, on obtient un tableau du type :

| Modèle | Accuracy | F1-Score | AUC-ROC |
|--------|----------|----------|---------|
| Régression Logistique | ~0.69 | ~0.20 | ~0.74 |
| Random Forest | ~0.92 | ~0.05 | ~0.73 |
| MLP (Deep Learning) | ~0.69 | ~0.21 | ~0.74 |

> *Les valeurs exactes dépendent de la graine aléatoire et des hyperparamètres.*

### Interprétation

- **Accuracy élevée du Random Forest** : Trompeuse à cause du déséquilibre (prédit toujours "Normal")
- **AUC-ROC similaires** : Les 3 modèles ont des capacités de discrimination comparables
- **F1-Score faible** : Difficile de bien prédire la classe minoritaire (défauts)
- **Conclusion** : Pour des données tabulaires structurées comme ici, le Deep Learning n'apporte **pas d'avantage significatif** par rapport aux modèles ML classiques.

---

## 🎓 Apports pédagogiques

Ce projet permet d'apprendre :

✅ Le pipeline complet d'un projet de Machine Learning supervisé  
✅ Le prétraitement de données réelles (manquantes, aberrantes, encodage)  
✅ Le Feature Engineering et son impact  
✅ Les modèles ML classiques (Régression Logistique, Random Forest)  
✅ Les modèles Deep Learning (MLP avec PyTorch)  
✅ La gestion du déséquilibre des classes  
✅ Les métriques d'évaluation adaptées (AUC-ROC, F1)  
✅ La comparaison rigoureuse de modèles  
✅ La visualisation des résultats avec matplotlib/seaborn  
✅ L'organisation modulaire d'un projet Python  

---

## 📝 Livrables

1. **Code source documenté** : 6 notebooks Jupyter + module `src/`
2. **Données prétraitées** : Sauvegardées dans `data/processed/`
3. **Modèles entraînés** : Sauvegardés dans `models/`
4. **Visualisations** : 18+ figures dans `reports/figures/`
5. **Rapport final** : `reports/final_metrics.csv`
6. **Documentation** : Ce fichier + `README.md`

---

**Date** : 2025-2026  
**Encadrement** : ENSA Tanger  
**Cours** : Machine Learning & Deep Learning
