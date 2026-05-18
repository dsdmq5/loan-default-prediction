"""
Module de Feature Engineering.
Création de variables dérivées (ratios financiers).
"""

import pandas as pd
import numpy as np


def create_financial_ratios(df):
    """
    Crée des ratios financiers dérivés à partir des variables existantes.
    
    Ratios créés :
    - DEBT_INCOME_RATIO : ratio dette/revenu (annuité / revenu)
    - CREDIT_INCOME_RATIO : ratio crédit/revenu (montant crédit / revenu)
    - ANNUITY_CREDIT_RATIO : ratio annuité/crédit
    - INCOME_PER_PERSON : revenu par membre du foyer
    - EMPLOYED_YEARS_RATIO : proportion de la vie passée en emploi
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame contenant les colonnes du dataset Home Credit.
    
    Returns
    -------
    pd.DataFrame
        DataFrame enrichi avec les nouvelles variables.
    """
    df_feat = df.copy()
    
    # Ratio dette/revenu (annuité / revenu total)
    if 'AMT_ANNUITY' in df_feat.columns and 'AMT_INCOME_TOTAL' in df_feat.columns:
        df_feat['DEBT_INCOME_RATIO'] = (
            df_feat['AMT_ANNUITY'] / df_feat['AMT_INCOME_TOTAL']
        ).replace([np.inf, -np.inf], np.nan)
        print("  ✓ DEBT_INCOME_RATIO créé (annuité / revenu)")
    
    # Ratio crédit/revenu
    if 'AMT_CREDIT' in df_feat.columns and 'AMT_INCOME_TOTAL' in df_feat.columns:
        df_feat['CREDIT_INCOME_RATIO'] = (
            df_feat['AMT_CREDIT'] / df_feat['AMT_INCOME_TOTAL']
        ).replace([np.inf, -np.inf], np.nan)
        print("  ✓ CREDIT_INCOME_RATIO créé (crédit / revenu)")
    
    # Ratio annuité/crédit
    if 'AMT_ANNUITY' in df_feat.columns and 'AMT_CREDIT' in df_feat.columns:
        df_feat['ANNUITY_CREDIT_RATIO'] = (
            df_feat['AMT_ANNUITY'] / df_feat['AMT_CREDIT']
        ).replace([np.inf, -np.inf], np.nan)
        print("  ✓ ANNUITY_CREDIT_RATIO créé (annuité / crédit)")
    
    # Revenu par personne du foyer
    if 'AMT_INCOME_TOTAL' in df_feat.columns and 'CNT_FAM_MEMBERS' in df_feat.columns:
        df_feat['INCOME_PER_PERSON'] = (
            df_feat['AMT_INCOME_TOTAL'] / df_feat['CNT_FAM_MEMBERS']
        ).replace([np.inf, -np.inf], np.nan)
        print("  ✓ INCOME_PER_PERSON créé (revenu / membres famille)")
    
    # Proportion de la vie en emploi
    if 'DAYS_EMPLOYED' in df_feat.columns and 'DAYS_BIRTH' in df_feat.columns:
        # DAYS_EMPLOYED et DAYS_BIRTH sont négatifs dans le dataset
        df_feat['EMPLOYED_YEARS_RATIO'] = (
            df_feat['DAYS_EMPLOYED'] / df_feat['DAYS_BIRTH']
        ).replace([np.inf, -np.inf], np.nan)
        print("  ✓ EMPLOYED_YEARS_RATIO créé (jours emploi / jours vie)")
    
    # Montant des biens par rapport au crédit
    if 'AMT_GOODS_PRICE' in df_feat.columns and 'AMT_CREDIT' in df_feat.columns:
        df_feat['GOODS_CREDIT_RATIO'] = (
            df_feat['AMT_GOODS_PRICE'] / df_feat['AMT_CREDIT']
        ).replace([np.inf, -np.inf], np.nan)
        print("  ✓ GOODS_CREDIT_RATIO créé (prix biens / crédit)")
    
    new_cols = [c for c in df_feat.columns if c not in df.columns]
    print(f"\n→ {len(new_cols)} nouvelles variables créées : {new_cols}")
    return df_feat


def analyze_feature_importance(df, target_col='TARGET', top_n=20):
    """
    Analyse la corrélation des features avec la variable cible.
    
    Parameters
    ----------
    df : pd.DataFrame
    target_col : str
    top_n : int
        Nombre de features à afficher.
    
    Returns
    -------
    pd.Series
        Corrélations triées par valeur absolue.
    """
    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr()[target_col].drop(target_col)
    correlations_abs = correlations.abs().sort_values(ascending=False)
    
    print(f"Top {top_n} features corrélées avec {target_col} :")
    print("-" * 50)
    for feat, corr in correlations_abs.head(top_n).items():
        sign = "+" if correlations[feat] > 0 else "-"
        print(f"  {sign} {feat:40s} : {correlations[feat]:+.4f}")
    
    return correlations.reindex(correlations_abs.index)
