import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
from datasets import load_dataset

st.set_page_config(page_title="News Classifier", layout="wide")

@st.cache_resource
def load_model():
    model = AutoModelForSequenceClassification.from_pretrained("./model_from_colab")
    tokenizer = AutoTokenizer.from_pretrained("./model_from_colab")
    classifier = pipeline("text-classification", model=model, tokenizer=tokenizer, device=-1)
    return classifier, model, tokenizer

@st.cache_data
def load_test_data():
    ds = load_dataset("SetFit/ag_news", split="test[:1000]")
    return pd.DataFrame(ds)

@st.cache_data
def compute_metrics(_classifier, _tokenizer, _model, df):
    texts = df['text'].tolist()
    true_labels = df['label'].tolist()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _model.to(device)
    
    predictions = []
    probas = []
    
    for text in texts:
        inputs = _tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
        with torch.no_grad():
            outputs = _model(**inputs)
            logits = outputs.logits
            proba = torch.softmax(logits, dim=1).cpu().numpy()[0]
            pred = np.argmax(proba)
            predictions.append(pred)
            probas.append(proba)
    
    probas = np.array(probas)
    
    accuracy = accuracy_score(true_labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(true_labels, predictions, average='weighted')
    
    true_labels_bin = np.eye(4)[true_labels]
    auc_roc = roc_auc_score(true_labels_bin, probas, average='weighted', multi_class='ovr')
    
    cm = confusion_matrix(true_labels, predictions)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc_roc': auc_roc,
        'confusion_matrix': cm,
        'predictions': predictions,
        'true_labels': true_labels
    }

st.title("🗞️ News Article Classifier")
st.markdown("Classification automatique d'articles en 4 catégories: World, Sports, Business, Sci/Tech")

classifier, model, tokenizer = load_model()

tab1, tab2, tab3 = st.tabs(["📊 Évaluation", "🔮 Prédiction", "📈 Métriques détaillées"])

with tab1:
    st.header("Évaluation du modèle")
    
    if st.button("Calculer les métriques"):
        with st.spinner("Chargement des données de test..."):
            df_test = load_test_data()
        
        with st.spinner("Calcul des métriques..."):
            metrics = compute_metrics(classifier, tokenizer, model, df_test)
        
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Accuracy", f"{metrics['accuracy']:.4f}")
        col2.metric("Precision", f"{metrics['precision']:.4f}")
        col3.metric("Recall", f"{metrics['recall']:.4f}")
        col4.metric("F1-Score", f"{metrics['f1']:.4f}")
        col5.metric("AUC-ROC", f"{metrics['auc_roc']:.4f}")
        
        st.subheader("Matrice de confusion")
        fig_cm = px.imshow(metrics['confusion_matrix'],
                          labels=dict(x="Prédiction", y="Réel", color="Count"),
                          x=['World', 'Sports', 'Business', 'Sci/Tech'],
                          y=['World', 'Sports', 'Business', 'Sci/Tech'],
                          color_continuous_scale='Blues',
                          text_auto=True)
        st.plotly_chart(fig_cm, use_container_width=True)
        
        st.subheader("Comparaison des métriques")
        metrics_df = pd.DataFrame({
            'Métrique': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
            'Score': [metrics['accuracy'], metrics['precision'], metrics['recall'], 
                     metrics['f1'], metrics['auc_roc']]
        })
        
        fig_bar = px.bar(metrics_df, x='Métrique', y='Score', 
                        color='Score', 
                        color_continuous_scale='Viridis',
                        range_y=[0, 1])
        st.plotly_chart(fig_bar, use_container_width=True)

with tab2:
    st.header("Tester le modèle")
    
    text_input = st.text_area("Entrez un article:", 
                              "Tech giant announces breakthrough in quantum computing",
                              height=150)
    
    if st.button("Classifier"):
        result = classifier(text_input)[0]
        label_id = int(result['label'].split('_')[-1])
        categories = ['World', 'Sports', 'Business', 'Sci/Tech']
        
        st.success(f"Catégorie prédite: **{categories[label_id]}**")
        st.info(f"Confiance: **{result['score']:.2%}**")
        
        all_results = classifier(text_input, top_k=4)
        probs = [(categories[int(r['label'].split('_')[-1])], r['score']) for r in all_results]
        
        fig_probs = go.Figure(data=[
            go.Bar(x=[p[1] for p in probs], y=[p[0] for p in probs], orientation='h')
        ])
        fig_probs.update_layout(title="Probabilités par catégorie", 
                               xaxis_title="Probabilité", 
                               yaxis_title="Catégorie")
        st.plotly_chart(fig_probs, use_container_width=True)

with tab3:
    st.header("Analyse détaillée")
    
    st.subheader("Architecture du modèle")
    st.code(str(model), language='python')
    
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    
    col1, col2 = st.columns(2)
    col1.metric("Paramètres totaux", f"{total:,}")
    col2.metric("Paramètres entraînables", f"{trainable:,} ({trainable/total*100:.1f}%)")
    
    st.subheader("Configuration du modèle")
    st.json({
        "num_labels": model.config.num_labels,
        "hidden_size": model.config.hidden_size,
        "num_attention_heads": model.config.num_attention_heads,
        "num_hidden_layers": model.config.num_hidden_layers
    })

st.sidebar.title("À propos")
st.sidebar.info("""
**Modèle**: BERT fine-tuné
**Dataset**: SetFit/ag_news
**Classes**: 
- 0: World
- 1: Sports
- 2: Business
- 3: Sci/Tech
""")
