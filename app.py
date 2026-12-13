"""Interactive evaluation dashboard for two breast cancer classifiers."""
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from model import evaluate_models

st.set_page_config(page_title='Model Evaluation Dashboard', layout='wide')


@st.cache_data
def load_results():
    return evaluate_models()


st.title('Model Evaluation Dashboard')
st.caption('Breast Cancer Wisconsin Diagnostic Dataset | Educational use only')
st.write('The real-world dataset contains 569 samples and 30 features: '
         '357 benign (62.7%) and 212 malignant (37.3%). The moderate imbalance '
         'makes accuracy alone insufficient. Both models use balanced class weights, '
         'a stratified 80/20 split, and malignant as the positive class.')
results = load_results()
metrics = ['Precision', 'Recall', 'F1-score', 'ROC-AUC']
selected = st.selectbox('Select classifier for model card and confusion matrix', list(results))
r = results[selected]
st.subheader(f'Model card: {selected}')
st.caption('Binary classification | Held-out test set | Default decision threshold')
for column, metric in zip(st.columns(4), metrics):
    column.metric(metric, f'{r[metric]:.3f}')

left, right = st.columns(2)
with left:
    st.subheader('Confusion matrix')
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(r['matrix'], annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'], ax=ax)
    ax.set(xlabel='Predicted class', ylabel='Actual class')
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
with right:
    st.subheader('ROC curves')
    chosen = st.multiselect('Models to compare', list(results), default=list(results))
    fig, ax = plt.subplots(figsize=(5, 4))
    for name in chosen:
        item = results[name]
        ax.plot(item['fpr'], item['tpr'], label=f"{name} (AUC={item['ROC-AUC']:.3f})")
    ax.plot([0, 1], [0, 1], '--', color='gray', label='Random baseline')
    ax.set(xlabel='False positive rate', ylabel='True positive rate',
           xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(fontsize=8)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.subheader('Metrics comparison')
table = pd.DataFrame.from_dict({name: {m: r[m] for m in metrics}
                                for name, r in results.items()}, orient='index')
st.dataframe(table.style.format('{:.4f}'), use_container_width=True)
st.subheader('Brief analysis')
best = max(results, key=lambda name: (results[name]['Recall'], results[name]['F1-score']))
other = next(name for name in results if name != best)
st.write(f"For a screening-oriented example, {best} is preferred on this test split "
         f"using recall first and F1-score as a tie-breaker. Its recall is "
         f"{results[best]['Recall']:.3f} versus {results[other]['Recall']:.3f}. "
         "Higher recall reduces missed malignant cases; precision reflects how often "
         "positive predictions are correct. F1 balances these metrics, while ROC-AUC "
         "measures ranking performance across thresholds. This small test split does "
         "not establish clinical suitability.")
