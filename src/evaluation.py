"""
Module d'évaluation des modèles.
Métriques, visualisations et comparaison ML vs DL.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve
)


def evaluate_model(y_true, y_pred, y_proba, model_name="Modèle"):
    """
    Évalue un modèle avec les métriques standards.
    
    Parameters
    ----------
    y_true : array-like
        Labels réels.
    y_pred : array-like
        Prédictions binaires.
    y_proba : array-like
        Probabilités prédites (classe positive).
    model_name : str
        Nom du modèle pour l'affichage.
    
    Returns
    -------
    dict
        Dictionnaire des métriques.
    """
    metrics = {
        'model': model_name,
        'accuracy': accuracy_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'auc_roc': roc_auc_score(y_true, y_proba),
    }
    
    print(f"\n{'='*50}")
    print(f"  ÉVALUATION : {model_name}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  F1-Score  : {metrics['f1_score']:.4f}")
    print(f"  AUC-ROC   : {metrics['auc_roc']:.4f}")
    print(f"\n  Rapport de classification :")
    print(classification_report(y_true, y_pred, target_names=['Normal (0)', 'Défaut (1)']))
    
    return metrics


def plot_confusion_matrix(y_true, y_pred, model_name="Modèle", save_path=None):
    """
    Affiche la matrice de confusion.
    
    Parameters
    ----------
    y_true : array-like
    y_pred : array-like
    model_name : str
    save_path : str, optional
        Chemin pour sauvegarder la figure.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal (0)', 'Défaut (1)'],
                yticklabels=['Normal (0)', 'Défaut (1)'])
    plt.title(f'Matrice de Confusion — {model_name}')
    plt.ylabel('Valeur Réelle')
    plt.xlabel('Valeur Prédite')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_roc_curves(results_dict, save_path=None):
    """
    Trace les courbes ROC de tous les modèles sur un même graphique.
    
    Parameters
    ----------
    results_dict : dict
        {model_name: {'y_true': ..., 'y_proba': ...}}
    save_path : str, optional
    """
    plt.figure(figsize=(10, 8))
    
    colors = ['#2196F3', '#4CAF50', '#FF5722', '#9C27B0']
    
    for i, (name, data) in enumerate(results_dict.items()):
        fpr, tpr, _ = roc_curve(data['y_true'], data['y_proba'])
        auc = roc_auc_score(data['y_true'], data['y_proba'])
        plt.plot(fpr, tpr, color=colors[i % len(colors)],
                 linewidth=2, label=f'{name} (AUC = {auc:.4f})')
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Aléatoire (AUC = 0.5)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taux de Faux Positifs (FPR)', fontsize=12)
    plt.ylabel('Taux de Vrais Positifs (TPR)', fontsize=12)
    plt.title('Courbes ROC — Comparaison des Modèles', fontsize=14)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_metrics_comparison(metrics_list, save_path=None):
    """
    Affiche un graphique comparatif des métriques pour tous les modèles.
    
    Parameters
    ----------
    metrics_list : list of dict
        Liste de dictionnaires de métriques (sortie de evaluate_model).
    save_path : str, optional
    """
    df_metrics = pd.DataFrame(metrics_list)
    df_metrics = df_metrics.set_index('model')
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    metrics_to_plot = ['accuracy', 'f1_score', 'auc_roc']
    titles = ['Accuracy', 'F1-Score', 'AUC-ROC']
    colors = ['#2196F3', '#4CAF50', '#FF5722']
    
    for ax, metric, title, color in zip(axes, metrics_to_plot, titles, colors):
        bars = ax.bar(df_metrics.index, df_metrics[metric], color=color, alpha=0.8)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.set_ylabel('Score')
        ax.grid(True, alpha=0.3, axis='y')
        
        # Ajouter les valeurs sur les barres
        for bar, val in zip(bars, df_metrics[metric]):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10)
        
        ax.tick_params(axis='x', rotation=15)
    
    plt.suptitle('Comparaison des Modèles — ML vs Deep Learning', fontsize=16, y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    
    # Afficher le tableau récapitulatif
    print("\n" + "="*60)
    print("TABLEAU RÉCAPITULATIF")
    print("="*60)
    print(df_metrics.round(4).to_string())
    print("="*60)
    
    return df_metrics


def plot_training_history(history, save_path=None):
    """
    Trace les courbes d'entraînement du MLP (loss et AUC).
    
    Parameters
    ----------
    history : keras History object
    save_path : str, optional
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Train Loss', linewidth=2)
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0].set_title('Évolution de la Loss', fontsize=13)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Binary Crossentropy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # AUC
    axes[1].plot(history.history['auc'], label='Train AUC', linewidth=2)
    if 'val_auc' in history.history:
        axes[1].plot(history.history['val_auc'], label='Val AUC', linewidth=2)
    axes[1].set_title('Évolution de l\'AUC', fontsize=13)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('AUC-ROC')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Courbes d\'Entraînement — MLP', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
