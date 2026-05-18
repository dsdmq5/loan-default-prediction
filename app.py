"""
Interface Streamlit pour la prédiction du défaut de remboursement.
Compare les 3 modèles : Régression Logistique, Random Forest, MLP.

Lancer avec : streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import torch
import torch.nn as nn

# Configuration
st.set_page_config(
    page_title="Prédiction Défaut de Prêt",
    page_icon="💰",
    layout="wide"
)

# CSS personnalisé
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        font-weight: bold;
        margin-bottom: 0;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-top: 0;
    }
    .result-box {
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        font-size: 1.3rem;
        font-weight: bold;
        margin: 10px 0;
    }
    .approved {
        background-color: #C8E6C9;
        color: #1B5E20;
        border: 2px solid #4CAF50;
    }
    .rejected {
        background-color: #FFCDD2;
        color: #B71C1C;
        border: 2px solid #F44336;
    }
    .warning {
        background-color: #FFF9C4;
        color: #F57F17;
        border: 2px solid #FFC107;
    }
    .model-box {
        padding: 15px;
        border-radius: 10px;
        background-color: #F5F5F5;
        margin: 10px 0;
        border-left: 4px solid #1E88E5;
    }
</style>
""", unsafe_allow_html=True)

# Définition du MLP (doit correspondre au modèle entraîné)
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


# En-tête
st.markdown('<p class="main-header">💰 Prédiction du Défaut de Remboursement</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Comparaison ML vs Deep Learning · ENSA Tanger</p>', unsafe_allow_html=True)
st.markdown("---")

# Charger les modèles
@st.cache_resource
def load_models():
    if not os.path.exists('models/all_models.pkl'):
        return None
    artifacts = joblib.load('models/all_models.pkl')
    
    # Reconstruire le MLP
    mlp_model = MLP(artifacts['mlp_input_dim'])
    mlp_model.load_state_dict(artifacts['mlp_state_dict'])
    mlp_model.eval()
    artifacts['mlp_model'] = mlp_model
    
    return artifacts

artifacts = load_models()

if artifacts is None:
    st.error("⚠️ Les modèles ne sont pas encore entraînés !")
    st.info("Lance d'abord : `python train_simple_model.py` dans le terminal")
    st.stop()

lr_model = artifacts['lr_model']
rf_model = artifacts['rf_model']
mlp_model = artifacts['mlp_model']
scaler = artifacts['scaler']
label_encoders = artifacts['label_encoders']
feature_order = artifacts['feature_order']
categorical_values = artifacts['categorical_values']
metrics = artifacts['metrics']

# Sidebar
with st.sidebar:
    st.header("📖 À propos")
    st.markdown("""
    Cette application compare **3 modèles** entraînés sur 
    **307 511 demandes de prêt** :
    
    1. 📈 **Régression Logistique** (ML classique)
    2. 🌳 **Random Forest** (ML ensembliste)
    3. 🧠 **MLP** (Deep Learning - PyTorch)
    """)
    
    st.markdown("---")
    st.header("📊 Performances des modèles")
    
    df_metrics = pd.DataFrame(metrics).T
    df_metrics = df_metrics[['accuracy', 'f1_score', 'auc_roc']].round(4)
    df_metrics.columns = ['Accuracy', 'F1', 'AUC-ROC']
    st.dataframe(df_metrics, use_container_width=True)
    
    # Mettre en avant le meilleur AUC
    best_model = max(metrics.items(), key=lambda x: x[1]['auc_roc'])
    st.success(f"🏆 Meilleur AUC : **{best_model[0]}** ({best_model[1]['auc_roc']:.4f})")
    
    st.markdown("---")
    st.header("👥 Équipe")
    st.markdown("""
    - Abdourhman Mohammed Alhendi
    - Bekkari Amr
    - Badr Ameur EL Idrissi
    
    *ENSA Tanger · 2024-2025*
    """)

# Sélection du modèle
st.header("🤖 Choix du Modèle")

model_choice = st.radio(
    "Quel modèle utiliser ?",
    options=["🔄 Comparer les 3 modèles", "📈 Régression Logistique", "🌳 Random Forest", "🧠 MLP (Deep Learning)"],
    horizontal=True,
    help="Compare les prédictions des 3 modèles ou utilise un seul modèle"
)

st.markdown("---")

# Formulaire
st.header("📋 Informations du Client")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Informations personnelles")
    
    gender = st.selectbox(
        "Genre",
        options=categorical_values.get('CODE_GENDER', ['M', 'F']),
    )
    
    age = st.slider("Âge", 18, 80, 35)
    
    family_status = st.selectbox(
        "Statut familial",
        options=categorical_values.get('NAME_FAMILY_STATUS', ['Married']),
    )
    
    children = st.number_input("Nombre d'enfants", 0, 20, 0)
    
    family_members = st.number_input("Membres de la famille", 1, 20, 2)

with col2:
    st.subheader("💵 Informations financières")
    
    income = st.number_input(
        "Revenu annuel (€)",
        10000, 10000000, 150000, 10000,
    )
    
    credit = st.number_input(
        "Montant du crédit (€)",
        10000, 10000000, 500000, 10000,
    )
    
    annuity = st.number_input(
        "Mensualité annuelle (€)",
        1000, 1000000, 25000, 1000,
    )
    
    goods_price = st.number_input(
        "Prix du bien (€)",
        10000, 10000000, 450000, 10000,
    )
    
    income_type = st.selectbox(
        "Type de revenu",
        options=categorical_values.get('NAME_INCOME_TYPE', ['Working']),
    )

with col3:
    st.subheader("🏢 Profession & Patrimoine")
    
    employed_years = st.slider("Années d'ancienneté", 0, 50, 5)
    
    education = st.selectbox(
        "Niveau d'éducation",
        options=categorical_values.get('NAME_EDUCATION_TYPE', ['Higher education']),
    )
    
    housing = st.selectbox(
        "Type de logement",
        options=categorical_values.get('NAME_HOUSING_TYPE', ['House / apartment']),
    )
    
    contract_type = st.selectbox(
        "Type de contrat",
        options=categorical_values.get('NAME_CONTRACT_TYPE', ['Cash loans']),
    )
    
    own_car = st.selectbox(
        "Possède une voiture ?",
        options=categorical_values.get('FLAG_OWN_CAR', ['Y', 'N']),
    )
    
    own_realty = st.selectbox(
        "Possède un bien immobilier ?",
        options=categorical_values.get('FLAG_OWN_REALTY', ['Y', 'N']),
    )

# Section avancée
with st.expander("🔬 Scores externes (avancé)"):
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        ext_source_1 = st.slider("EXT_SOURCE_1", 0.0, 1.0, 0.5, 0.01)
    with col_b:
        ext_source_2 = st.slider("EXT_SOURCE_2", 0.0, 1.0, 0.5, 0.01)
    with col_c:
        ext_source_3 = st.slider("EXT_SOURCE_3", 0.0, 1.0, 0.5, 0.01)

st.markdown("---")

# Bouton de prédiction
col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])
with col_btn2:
    predict_button = st.button("🔮 PRÉDIRE", use_container_width=True, type="primary")


# Fonction d'aide pour la décision
def get_decision(proba_default):
    if proba_default < 30:
        return "approved", "✅ FAIBLE RISQUE", "Le prêt peut être accordé"
    elif proba_default < 50:
        return "warning", "⚠️ RISQUE MODÉRÉ", "À étudier au cas par cas"
    else:
        return "rejected", "❌ RISQUE ÉLEVÉ", "Le prêt est déconseillé"


def predict_with_model(model_name, X_input):
    """Fait une prédiction avec le modèle choisi."""
    if model_name == "Régression Logistique":
        proba = lr_model.predict_proba(X_input)[0]
        return proba[1] * 100
    elif model_name == "Random Forest":
        proba = rf_model.predict_proba(X_input)[0]
        return proba[1] * 100
    elif model_name == "MLP (Deep Learning)":
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_input)
            proba = mlp_model(X_tensor).item()
        return proba * 100


# Faire la prédiction
if predict_button:
    # Construire les données
    input_data = {
        'AMT_INCOME_TOTAL': income,
        'AMT_CREDIT': credit,
        'AMT_ANNUITY': annuity,
        'AMT_GOODS_PRICE': goods_price,
        'CODE_GENDER': gender,
        'DAYS_BIRTH': -age * 365,
        'CNT_CHILDREN': children,
        'CNT_FAM_MEMBERS': family_members,
        'DAYS_EMPLOYED': -employed_years * 365 if employed_years > 0 else 0,
        'NAME_EDUCATION_TYPE': education,
        'NAME_FAMILY_STATUS': family_status,
        'NAME_HOUSING_TYPE': housing,
        'NAME_INCOME_TYPE': income_type,
        'NAME_CONTRACT_TYPE': contract_type,
        'FLAG_OWN_CAR': own_car,
        'FLAG_OWN_REALTY': own_realty,
        'EXT_SOURCE_1': ext_source_1,
        'EXT_SOURCE_2': ext_source_2,
        'EXT_SOURCE_3': ext_source_3,
    }
    
    # DataFrame
    df_input = pd.DataFrame([input_data])
    
    # Encoder
    for col, le in label_encoders.items():
        try:
            df_input[col] = le.transform(df_input[col].astype(str))
        except ValueError:
            df_input[col] = 0
    
    # Réordonner
    df_input = df_input[feature_order]
    
    # Normaliser
    X_input = scaler.transform(df_input)
    
    # PRÉDICTIONS
    st.markdown("---")
    st.header("🎯 Résultat de la Prédiction")
    
    if "Comparer" in model_choice:
        # Comparer les 3 modèles
        st.markdown("### 🔄 Comparaison des 3 Modèles")
        
        cols = st.columns(3)
        models_to_predict = [
            ("Régression Logistique", "📈"),
            ("Random Forest", "🌳"),
            ("MLP (Deep Learning)", "🧠"),
        ]
        
        all_probas = {}
        
        for col, (model_name, icon) in zip(cols, models_to_predict):
            with col:
                proba_default = predict_with_model(model_name, X_input)
                all_probas[model_name] = proba_default
                
                style, decision, message = get_decision(proba_default)
                
                st.markdown(f"#### {icon} {model_name}")
                st.markdown(f"""
                <div class="result-box {style}">
                    {decision}<br>
                    <span style="font-size: 0.9rem; font-weight: normal;">{message}</span>
                </div>
                """, unsafe_allow_html=True)
                
                st.metric("Probabilité de défaut", f"{proba_default:.1f}%")
                st.progress(proba_default / 100)
                
                # Métriques du modèle
                m = metrics[model_name]
                st.markdown(f"""
                <div class="model-box">
                    <small>
                    📊 <b>Performance globale</b><br>
                    AUC-ROC: <b>{m['auc_roc']:.4f}</b><br>
                    Accuracy: {m['accuracy']:.4f}<br>
                    F1-Score: {m['f1_score']:.4f}
                    </small>
                </div>
                """, unsafe_allow_html=True)
        
        # Consensus
        st.markdown("### 🎯 Consensus")
        avg_proba = np.mean(list(all_probas.values()))
        consensus_style, consensus_decision, consensus_message = get_decision(avg_proba)
        
        col_c1, col_c2 = st.columns([1, 1])
        with col_c1:
            st.markdown(f"""
            <div class="result-box {consensus_style}" style="font-size: 1.5rem;">
                {consensus_decision}<br>
                <span style="font-size: 1rem; font-weight: normal;">Probabilité moyenne : {avg_proba:.1f}%</span>
            </div>
            """, unsafe_allow_html=True)
        
        with col_c2:
            # Tableau comparatif
            df_compare = pd.DataFrame({
                'Modèle': list(all_probas.keys()),
                'Probabilité de défaut': [f"{p:.1f}%" for p in all_probas.values()],
                'Décision': [get_decision(p)[1].split()[1] for p in all_probas.values()]
            })
            st.dataframe(df_compare, use_container_width=True, hide_index=True)
        
        # Graphique
        st.markdown("### 📊 Visualisation")
        df_chart = pd.DataFrame({
            'Modèle': list(all_probas.keys()),
            'Probabilité (%)': list(all_probas.values())
        })
        st.bar_chart(df_chart.set_index('Modèle'), height=300)
    
    else:
        # Un seul modèle
        model_name = model_choice.split(" ", 1)[1]
        if "Régression" in model_name:
            model_name = "Régression Logistique"
        elif "Random" in model_name:
            model_name = "Random Forest"
        elif "MLP" in model_name:
            model_name = "MLP (Deep Learning)"
        
        proba_default = predict_with_model(model_name, X_input)
        proba_repay = 100 - proba_default
        
        col_r1, col_r2 = st.columns(2)
        
        with col_r1:
            style, decision, message = get_decision(proba_default)
            st.markdown(f"#### Modèle utilisé : **{model_name}**")
            st.markdown(f"""
            <div class="result-box {style}" style="font-size: 1.8rem;">
                {decision}<br>
                <span style="font-size: 1rem; font-weight: normal;">{message}</span>
            </div>
            """, unsafe_allow_html=True)
        
        with col_r2:
            st.metric(
                "Probabilité de défaut",
                f"{proba_default:.1f}%",
                delta=f"{proba_default - 8.1:.1f}% vs moyenne",
                delta_color="inverse"
            )
            st.metric("Probabilité de remboursement", f"{proba_repay:.1f}%")
        
        st.progress(proba_default / 100)
    
    # Analyse
    st.markdown("### 💡 Analyse du Profil")
    
    col_a1, col_a2 = st.columns(2)
    debt_ratio = annuity / income
    
    with col_a1:
        st.markdown("**Indicateurs positifs ✅**")
        positives = []
        if income >= 200000:
            positives.append(f"💰 Revenu confortable ({income:,}€)")
        if employed_years >= 5:
            positives.append(f"👔 Bonne ancienneté ({employed_years} ans)")
        if own_realty == 'Y':
            positives.append("🏠 Possède un bien immobilier")
        if education in ['Higher education', 'Academic degree']:
            positives.append(f"🎓 {education}")
        if debt_ratio < 0.3:
            positives.append(f"📉 Faible ratio dette/revenu ({debt_ratio:.1%})")
        
        if positives:
            for p in positives:
                st.markdown(f"- {p}")
        else:
            st.markdown("- Aucun indicateur positif fort")
    
    with col_a2:
        st.markdown("**Points d'attention ⚠️**")
        warnings = []
        if income < 100000:
            warnings.append(f"💸 Revenu faible ({income:,}€)")
        if employed_years < 2:
            warnings.append(f"👔 Faible ancienneté ({employed_years} ans)")
        if debt_ratio >= 0.4:
            warnings.append(f"📈 Ratio dette/revenu élevé ({debt_ratio:.1%})")
        if credit / income > 5:
            warnings.append(f"🏦 Crédit élevé ({credit/income:.1f}× le revenu)")
        if children >= 3:
            warnings.append(f"👨‍👩‍👧‍👦 Famille nombreuse ({children} enfants)")
        
        if warnings:
            for w in warnings:
                st.markdown(f"- {w}")
        else:
            st.markdown("- Aucun point d'attention majeur")
    
    # Données saisies
    with st.expander("📄 Voir les données saisies"):
        st.json(input_data)

# Footer
st.markdown("---")
st.markdown(
    "<p style='text-align: center; color: gray;'>"
    "🎓 Projet Académique ENSA Tanger · Machine Learning & Deep Learning · 2024-2025"
    "</p>",
    unsafe_allow_html=True
)
