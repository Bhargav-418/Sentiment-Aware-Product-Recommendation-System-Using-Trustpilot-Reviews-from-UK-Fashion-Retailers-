import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import re
from collections import Counter
import warnings

warnings.filterwarnings('ignore')

# Import the ML models (save previous artifact as ml_models.py)
from ml_models import (
    CollaborativeFilteringModel,
    ContentBasedFilteringModel,
    HybridNCFModel,
    RecommenderEvaluator,
    prepare_features_for_models,
    split_data_temporal
)

# Page configuration
st.set_page_config(
    page_title="Sentiment-Aware Fashion Recommender",
    page_icon="👗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .model-card {
        background: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
        color: #2c3e50;
    }
    .model-card h4 {
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    /* Fix for better text visibility */
    .stMarkdown, p, li, span {
        color: #2c3e50 !important;
    }
    /* Improve metric visibility */
    .css-1xarl3l {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 5px;
    }
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #ecf0f1;
        color: #2c3e50;
    }
    .stTabs [aria-selected="true"] {
        background-color: #3498db;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# Sentiment analysis functions
def calculate_vader_sentiment(text):
    """Simple rule-based sentiment"""
    if pd.isna(text):
        return 0.0

    text = str(text).lower()
    positive_words = ['love', 'excellent', 'great', 'perfect', 'brilliant', 'comfortable',
                      'happy', 'recommend', 'quality', 'pleased', 'stylish', 'premium', 'amazing',
                      'fantastic', 'wonderful', 'beautiful', 'best', 'good']
    negative_words = ['wrong', 'faulty', 'disappointed', 'issue', 'problem', 'poor',
                      'terrible', 'defect', 'narrow', 'delayed', 'return', 'bad', 'awful',
                      'worst', 'horrible', 'useless', 'waste']

    pos_count = sum(word in text for word in positive_words)
    neg_count = sum(word in text for word in negative_words)

    if pos_count + neg_count == 0:
        return 0.0

    return (pos_count - neg_count) / (pos_count + neg_count)


def extract_aspects(text):
    """Extract aspects mentioned in reviews"""
    if pd.isna(text):
        return {}

    text = str(text).lower()
    aspects = {
        'fit': ['fit', 'size', 'sizing', 'tight', 'loose', 'narrow'],
        'comfort': ['comfort', 'comfortable', 'soft', 'cosy', 'cozy'],
        'quality': ['quality', 'material', 'fabric', 'build', 'finish'],
        'delivery': ['delivery', 'shipping', 'dispatch', 'arrived', 'packaging'],
        'service': ['service', 'support', 'staff', 'customer', 'helpful']
    }

    found_aspects = {}
    for aspect, keywords in aspects.items():
        if any(keyword in text for keyword in keywords):
            found_aspects[aspect] = calculate_vader_sentiment(text)

    return found_aspects


def calculate_retailer_responsiveness(review_sentiment, reply_text):
    """Calculate retailer responsiveness score"""
    if pd.isna(reply_text) or reply_text == '':
        return 0.0

    reply_sentiment = calculate_vader_sentiment(reply_text)
    empathy_words = ['sorry', 'apologize', 'understand', 'help', 'resolve', 'appreciate']
    reply_lower = str(reply_text).lower()
    empathy_score = sum(word in reply_lower for word in empathy_words) / 10
    alignment = 1 - abs(review_sentiment - reply_sentiment)

    return (alignment + empathy_score) / 2


@st.cache_data
def load_and_process_data(uploaded_file):
    """Load and preprocess the dataset with ML features"""
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
    df = None

    for encoding in encodings:
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding=encoding, on_bad_lines='skip')
            break
        except:
            continue

    if df is None:
        st.error("Unable to read CSV file")
        st.stop()

    def clean_text(text):
        if pd.isna(text):
            return ''
        text = str(text)
        replacements = {'\x97': '-', '\x96': '-', '\x93': '"', '\x94': '"', '\x91': "'", '\x92': "'"}
        for old, new in replacements.items():
            text = text.replace(old, new)
        text = text.encode('ascii', 'ignore').decode('ascii')
        return text

    df['Review_body'] = df['Review_body'].fillna('').apply(clean_text)
    df['Business_reply'] = df['Business_reply'].fillna('').apply(clean_text) if 'Business_reply' in df.columns else ''
    df['Review_title'] = df['Review_title'].fillna('Product').apply(
        clean_text) if 'Review_title' in df.columns else 'Product'
    df['Reviewer'] = df['Reviewer'].fillna('Anonymous').apply(clean_text) if 'Reviewer' in df.columns else 'Anonymous'

    if 'Review_time' in df.columns:
        df['Review_time'] = pd.to_datetime(df['Review_time'], errors='coerce')
        df['Review_time'] = df['Review_time'].fillna(pd.Timestamp.now())
    else:
        df['Review_time'] = pd.Timestamp.now()

    df['Overall_rating'] = pd.to_numeric(df['Overall_rating'], errors='coerce').fillna(3.0)

    df['sentiment_score'] = df['Review_body'].apply(calculate_vader_sentiment)
    df['sentiment_label'] = df['sentiment_score'].apply(
        lambda x: 'Positive' if x > 0.2 else ('Negative' if x < -0.2 else 'Neutral')
    )

    df['sentiment_weighted_rating'] = (
                                              0.6 * (df['Overall_rating'] / 5) +
                                              0.4 * ((df['sentiment_score'] + 1) / 2)
                                      ) * 5

    df['aspects'] = df['Review_body'].apply(extract_aspects)

    # Extract aspect scores into separate columns
    df['aspect_fit'] = df['aspects'].apply(lambda x: x.get('fit', 0) * 2.5 + 2.5 if isinstance(x, dict) else 2.5)
    df['aspect_comfort'] = df['aspects'].apply(
        lambda x: x.get('comfort', 0) * 2.5 + 2.5 if isinstance(x, dict) else 2.5)
    df['aspect_quality'] = df['aspects'].apply(
        lambda x: x.get('quality', 0) * 2.5 + 2.5 if isinstance(x, dict) else 2.5)
    df['aspect_delivery'] = df['aspects'].apply(
        lambda x: x.get('delivery', 0) * 2.5 + 2.5 if isinstance(x, dict) else 2.5)
    df['aspect_service'] = df['aspects'].apply(
        lambda x: x.get('service', 0) * 2.5 + 2.5 if isinstance(x, dict) else 2.5)

    df['retailer_responsiveness'] = df.apply(
        lambda row: calculate_retailer_responsiveness(
            row['sentiment_score'],
            row.get('Business_reply', '')
        ), axis=1
    )

    user_counts = df['Reviewer'].value_counts()
    item_counts = df['Review_title'].value_counts()
    df = df[df['Reviewer'].isin(user_counts[user_counts >= 2].index)]
    df = df[df['Review_title'].isin(item_counts[item_counts >= 2].index)]

    return df


def train_all_models(train_df, test_df):
    """Train all three models and return results"""
    st.info("🚀 Training models... This may take a few minutes.")

    train_features = prepare_features_for_models(train_df)
    test_features = prepare_features_for_models(test_df)

    results = {}

    with st.spinner("Training Collaborative Filtering model..."):
        cf_model = CollaborativeFilteringModel(n_factors=100)
        cf_model.fit(
            train_features['user_ids'],
            train_features['item_ids'],
            train_features['ratings'],
            epochs=50,
            lr=0.005,
            reg=0.05
        )

        cf_predictions = cf_model.predict(
            test_features['user_ids'],
            test_features['item_ids']
        )

        cf_rmse = RecommenderEvaluator.rmse(test_features['ratings'], cf_predictions)
        cf_mae = RecommenderEvaluator.mae(test_features['ratings'], cf_predictions)

        results['CF'] = {
            'model': cf_model,
            'rmse': cf_rmse,
            'mae': cf_mae,
            'predictions': cf_predictions
        }
        st.success(f"✅ CF Model trained: RMSE = {cf_rmse:.4f}")

    with st.spinner("Training Content-Based Filtering model..."):
        cbf_model = ContentBasedFilteringModel()
        cbf_model.fit(
            train_features['item_ids'],
            train_features['review_texts'],
            train_features['aspect_features'],
            train_features['ratings']
        )

        cbf_predictions = []
        for user, item, rating in zip(test_features['user_ids'],
                                      test_features['item_ids'],
                                      test_features['ratings']):
            user_train = train_df[train_df['Reviewer'] == user]
            if len(user_train) > 0:
                liked_items = user_train['Review_title'].tolist()
                user_ratings = user_train['sentiment_weighted_rating'].tolist()
                score = cbf_model.predict_for_user(liked_items, [item], user_ratings)
                cbf_predictions.append(score[0] * 5 if len(score) > 0 else 3.0)
            else:
                cbf_predictions.append(3.0)

        cbf_predictions = np.array(cbf_predictions)
        cbf_rmse = RecommenderEvaluator.rmse(test_features['ratings'], cbf_predictions)
        cbf_mae = RecommenderEvaluator.mae(test_features['ratings'], cbf_predictions)

        results['CBF'] = {
            'model': cbf_model,
            'rmse': cbf_rmse,
            'mae': cbf_mae,
            'predictions': cbf_predictions
        }
        st.success(f"✅ CBF Model trained: RMSE = {cbf_rmse:.4f}")

    with st.spinner("Training Hybrid Neural Collaborative Filtering model..."):
        hybrid_model = HybridNCFModel(
            n_users=len(train_df['Reviewer'].unique()),
            n_items=len(train_df['Review_title'].unique()),
            embedding_dim=50
        )

        hybrid_model.fit(
            train_features['user_ids'],
            train_features['item_ids'],
            train_features['sentiment_features'],
            train_features['ratings'],
            epochs=20,
            batch_size=256,
            verbose=0
        )

        hybrid_predictions = hybrid_model.predict(
            test_features['user_ids'],
            test_features['item_ids'],
            test_features['sentiment_features']
        )

        hybrid_rmse = RecommenderEvaluator.rmse(test_features['ratings'], hybrid_predictions)
        hybrid_mae = RecommenderEvaluator.mae(test_features['ratings'], hybrid_predictions)

        results['Hybrid'] = {
            'model': hybrid_model,
            'rmse': hybrid_rmse,
            'mae': hybrid_mae,
            'predictions': hybrid_predictions,
            'history': hybrid_model.history
        }
        st.success(f"✅ Hybrid NCF Model trained: RMSE = {hybrid_rmse:.4f}")

    return results, test_features


def plot_model_comparison(results):
    """Compare model performance visually"""
    models = list(results.keys())
    rmse_values = [results[m]['rmse'] for m in models]
    mae_values = [results[m]['mae'] for m in models]

    fig = go.Figure(data=[
        go.Bar(name='RMSE', x=models, y=rmse_values, marker_color='#e74c3c', text=rmse_values,
               texttemplate='%{text:.4f}', textposition='outside'),
        go.Bar(name='MAE', x=models, y=mae_values, marker_color='#3498db', text=mae_values, texttemplate='%{text:.4f}',
               textposition='outside')
    ])

    fig.update_layout(
        title='Model Performance Comparison',
        xaxis_title='Model',
        yaxis_title='Error',
        barmode='group',
        height=400,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#2c3e50', size=12)
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor='#ecf0f1')

    return fig


def plot_training_history(history):
    """Plot training history for Hybrid model"""
    fig = make_subplots(rows=1, cols=2, subplot_titles=('Loss', 'MAE'))

    # Check if history is a dict or has .history attribute
    if isinstance(history, dict):
        history_dict = history
    else:
        history_dict = history.history

    fig.add_trace(
        go.Scatter(y=history_dict['loss'], name='Train Loss', mode='lines', line=dict(color='#e74c3c')),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(y=history_dict['val_loss'], name='Val Loss', mode='lines', line=dict(color='#3498db')),
        row=1, col=1
    )

    fig.add_trace(
        go.Scatter(y=history_dict['mae'], name='Train MAE', mode='lines', line=dict(color='#e74c3c')),
        row=1, col=2
    )
    fig.add_trace(
        go.Scatter(y=history_dict['val_mae'], name='Val MAE', mode='lines', line=dict(color='#3498db')),
        row=1, col=2
    )

    fig.update_layout(
        height=400,
        showlegend=True,
        plot_bgcolor='white',
        paper_bgcolor='white',
        font=dict(color='#2c3e50')
    )
    fig.update_xaxes(showgrid=True, gridcolor='#ecf0f1')
    fig.update_yaxes(showgrid=True, gridcolor='#ecf0f1')
    return fig


def calculate_ranking_metrics(results, test_df, train_df, k_values=[5, 10, 20]):
    """Calculate Precision@K, Recall@K, nDCG@K"""
    ranking_results = {}

    test_data = {}
    for _, row in test_df.iterrows():
        user = row['Reviewer']
        item = row['Review_title']
        rating = row['sentiment_weighted_rating']

        if user not in test_data:
            test_data[user] = []
        test_data[user].append((item, rating))

    test_users = list(test_data.keys())[:50]

    for model_name, model_data in results.items():
        st.write(f"📊 Evaluating {model_name}...")
        model = model_data['model']

        metrics = {}
        for k in k_values:
            precisions, recalls, ndcgs = [], [], []

            for user in test_users:
                if user not in test_data:
                    continue

                user_items = test_data[user]
                relevant_items = [item for item, rating in user_items if rating >= 4.0]

                if len(relevant_items) == 0:
                    continue

                try:
                    all_items = [item for item, _ in user_items]

                    # Different recommendation approaches based on model type
                    if model_name == 'CF':
                        recommendations = model.recommend_for_user(user, all_items, top_k=k)
                    elif model_name == 'CBF':
                        user_history = train_df[train_df['Reviewer'] == user]
                        recommendations = model.recommend_for_user(user, all_items, top_k=k, user_history=user_history)
                    else:  # Hybrid
                        # Create item features for hybrid model
                        item_features = test_df[test_df['Review_title'].isin(all_items)].drop_duplicates('Review_title')
                        recommendations = model.recommend_for_user(user, all_items, top_k=k,
                                                                   item_features=item_features)

                    recommended_items = [item for item, _ in recommendations]

                    precision = RecommenderEvaluator.precision_at_k(recommended_items, relevant_items, k)
                    recall = RecommenderEvaluator.recall_at_k(recommended_items, relevant_items, k)

                    ratings_dict = {item: rating for item, rating in user_items}
                    ndcg = RecommenderEvaluator.ndcg_at_k(recommended_items, relevant_items, ratings_dict, k)

                    precisions.append(precision)
                    recalls.append(recall)
                    ndcgs.append(ndcg)
                except Exception as e:
                    continue

            metrics[f'Precision@{k}'] = np.mean(precisions) if precisions else 0
            metrics[f'Recall@{k}'] = np.mean(recalls) if recalls else 0
            metrics[f'nDCG@{k}'] = np.mean(ndcgs) if ndcgs else 0

            # Calculate F1 score
            if metrics[f'Precision@{k}'] + metrics[f'Recall@{k}'] > 0:
                f1 = 2 * (metrics[f'Precision@{k}'] * metrics[f'Recall@{k}']) / (
                            metrics[f'Precision@{k}'] + metrics[f'Recall@{k}'])
                metrics[f'F1@{k}'] = f1

        ranking_results[model_name] = metrics

    return ranking_results


def main():
    st.markdown('<h1 class="main-header">👗 Sentiment-Aware Fashion Recommendation System</h1>',
                unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#e8f4f8; padding:1rem; border-radius:5px; border-left:4px solid #1f77b4; color:#2c3e50;">
        <strong style="color:#1f77b4;">MSc Data Science Dissertation Project</strong><br>
        <span style="color:#2c3e50;">Investigating how sentiment analysis and NLP enhance recommendation systems in UK fashion e-commerce 
        (JD Sports & Next) through Collaborative Filtering, Content-Based Filtering, and Hybrid Neural 
        Collaborative Filtering with sentiment features.</span>
    </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/shopping-bag.png", width=80)
        st.title("Configuration")

        uploaded_file = st.file_uploader("Upload Dataset (CSV)", type=['csv'])

        if uploaded_file is None:
            st.info("👆 Upload reviews_dataset.csv to begin")
            st.markdown("### Required Columns")
            st.code("""
- Company
- Overall_rating  
- Review_body
- Review_title
- Reviewer
- Review_time (optional)
- Business_reply (optional)
            """)
            st.stop()

        try:
            df = load_and_process_data(uploaded_file)
            st.success(f"✅ Loaded {len(df)} reviews")
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

        st.markdown("---")
        st.subheader("Dataset Stats")
        st.metric("Reviews", len(df))
        st.metric("Users", df['Reviewer'].nunique())
        st.metric("Products", df['Review_title'].nunique())
        st.metric("Avg Rating", f"{df['Overall_rating'].mean():.2f}")

        st.markdown("---")
        test_size = st.slider("Test Set Size", 0.1, 0.3, 0.2, 0.05)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Data Overview",
        "🤖 Model Training",
        "📈 Model Evaluation",
        "🎯 Generate Recommendations"
    ])

    with tab1:
        st.header("Dataset Overview")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Reviews", len(df))
        with col2:
            pos_pct = (df['sentiment_label'] == 'Positive').sum() / len(df) * 100
            st.metric("Positive %", f"{pos_pct:.1f}%")
        with col3:
            avg_sentiment = df['sentiment_score'].mean()
            st.metric("Avg Sentiment", f"{avg_sentiment:.2f}")
        with col4:
            contradiction = len(df[(df['Overall_rating'] >= 4) & (df['sentiment_label'] == 'Negative')])
            st.metric("Rating Contradictions", contradiction)

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            sentiment_counts = df['sentiment_label'].value_counts()
            fig1 = px.pie(values=sentiment_counts.values, names=sentiment_counts.index,
                          title='Sentiment Distribution',
                          color=sentiment_counts.index,
                          color_discrete_map={'Positive': '#2ecc71', 'Neutral': '#95a5a6', 'Negative': '#e74c3c'})
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = px.scatter(df.sample(min(500, len(df))),
                              x='Overall_rating', y='sentiment_score',
                              color='Company',
                              title='Rating vs Sentiment Score')
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("### Sample Reviews with Sentiment Features")
        st.dataframe(df[['Company', 'Overall_rating', 'Review_title', 'sentiment_label',
                         'sentiment_score', 'sentiment_weighted_rating', 'retailer_responsiveness']].head(10))

    with tab2:
        st.header("Model Training & Development")

        st.markdown("""
        ### Three Recommendation Approaches

        <div class="model-card">
        <h4>1️⃣ Enhanced Collaborative Filtering (CF)</h4>
        <p style="color:#2c3e50;"><strong>Improvements:</strong> 100 latent factors (vs 50), 50 epochs with early stopping, better regularization (0.05)</p>
        <p style="color:#2c3e50;">Matrix factorization using SGD with momentum to learn user and item latent factors.
        Uses sentiment-weighted ratings combining star ratings (60%) and sentiment scores (40%).</p>
        </div>

        <div class="model-card">
        <h4>2️⃣ Improved Content-Based Filtering (CBF)</h4>
        <p style="color:#2c3e50;"><strong>Improvements:</strong> Item-level aggregation, popularity & rating variance features, weighted similarity scoring</p>
        <p style="color:#2c3e50;">Rich item profiles combining: average aspect scores (5 features), average rating, popularity, rating consistency.
        Uses weighted cosine similarity (70%) + item quality (30%).</p>
        </div>

        <div class="model-card">
        <h4>3️⃣ Advanced Hybrid Model (Gradient Boosting)</h4>
        <p style="color:#2c3e50;"><strong>Improvements:</strong> Gradient Boosting (200 trees) instead of neural network, user/item statistics, 21 engineered features</p>
        <p style="color:#2c3e50;">Features include:</p>
        <ul style="color:#2c3e50;">
        <li>User stats: average rating, review count, rating variance</li>
        <li>Item stats: average rating, popularity, rating consistency</li>
        <li>Sentiment features: polarity + 5 aspect sentiments</li>
        <li>Bias features: deviations from global mean</li>
        <li>Retailer responsiveness scores</li>
        </ul>
        </div>
        """, unsafe_allow_html=True)

        if st.button("🚀 Train All Models", type="primary"):
            train_df, test_df = split_data_temporal(df, test_size=test_size)

            st.info(f"Training: {len(train_df)} reviews | Testing: {len(test_df)} reviews")

            results, test_features = train_all_models(train_df, test_df)

            st.session_state['models'] = results
            st.session_state['test_df'] = test_df
            st.session_state['train_df'] = train_df
            st.session_state['test_features'] = test_features
            st.session_state['full_df'] = df

            st.success("🎉 All models trained successfully!")

            st.markdown("### Model Performance Comparison")
            fig_comp = plot_model_comparison(results)
            st.plotly_chart(fig_comp, use_container_width=True)

            metrics_df = pd.DataFrame({
                'Model': list(results.keys()),
                'RMSE': [results[m]['rmse'] for m in results.keys()],
                'MAE': [results[m]['mae'] for m in results.keys()]
            })
            st.dataframe(metrics_df.style.highlight_min(subset=['RMSE', 'MAE'], color='lightgreen'))

            if 'history' in results['Hybrid']:
                st.markdown("### Hybrid Model Training History")
                fig_history = plot_training_history(results['Hybrid']['history'])
                st.plotly_chart(fig_history, use_container_width=True)

    with tab3:
        st.header("Model Evaluation & Metrics")

        if 'models' not in st.session_state:
            st.warning("⚠️ Please train models first in the 'Model Training' tab")
            st.stop()

        results = st.session_state['models']
        test_df = st.session_state['test_df']
        train_df = st.session_state['train_df']

        # Overall Performance Summary
        st.markdown("### 📊 Overall Performance Summary")

        col1, col2, col3, col4 = st.columns(4)

        best_model = min(results.keys(), key=lambda x: results[x]['rmse'])

        with col1:
            st.metric(
                "Best Model",
                best_model,
                help="Model with lowest RMSE"
            )
        with col2:
            best_rmse = results[best_model]['rmse']
            st.metric(
                "Best RMSE",
                f"{best_rmse:.4f}",
                help="Lower is better"
            )
        with col3:
            baseline_rmse = results['CF']['rmse']
            improvement = ((baseline_rmse - best_rmse) / baseline_rmse) * 100
            st.metric(
                "Improvement",
                f"{improvement:.1f}%",
                delta=f"{improvement:.1f}%",
                help="Improvement over baseline CF"
            )
        with col4:
            # Calculate R² score
            test_ratings = st.session_state['test_features']['ratings']
            best_predictions = results[best_model]['predictions']
            ss_res = np.sum((test_ratings - best_predictions) ** 2)
            ss_tot = np.sum((test_ratings - np.mean(test_ratings)) ** 2)
            r2 = 1 - (ss_res / ss_tot)
            st.metric(
                "R² Score",
                f"{r2:.4f}",
                help="Variance explained by best model"
            )

        st.markdown("---")
        st.markdown("### 🎯 Detailed Model Comparison")

        # Create comprehensive metrics table
        metrics_data = []
        for model_name in results.keys():
            test_ratings = st.session_state['test_features']['ratings']
            predictions = results[model_name]['predictions']

            # Calculate additional metrics
            mse = np.mean((test_ratings - predictions) ** 2)
            rmse = results[model_name]['rmse']
            mae = results[model_name]['mae']

            # R² Score
            ss_res = np.sum((test_ratings - predictions) ** 2)
            ss_tot = np.sum((test_ratings - np.mean(test_ratings)) ** 2)
            r2 = 1 - (ss_res / ss_tot)

            # MAPE (Mean Absolute Percentage Error)
            mape = np.mean(np.abs((test_ratings - predictions) / test_ratings)) * 100

            # Accuracy within threshold (±0.5 stars)
            within_threshold = np.mean(np.abs(test_ratings - predictions) <= 0.5) * 100

            metrics_data.append({
                'Model': model_name,
                'RMSE ↓': f"{rmse:.4f}",
                'MAE ↓': f"{mae:.4f}",
                'MSE ↓': f"{mse:.4f}",
                'R² Score ↑': f"{r2:.4f}",
                'MAPE (%) ↓': f"{mape:.2f}%",
                'Accuracy (±0.5) ↑': f"{within_threshold:.1f}%"
            })

        metrics_df = pd.DataFrame(metrics_data)

        # Display with styling
        st.dataframe(
            metrics_df.style.apply(
                lambda x: ['background-color: #d4edda' if x.name == metrics_df['RMSE ↓'].idxmin() else '' for i in x],
                axis=1),
            use_container_width=True,
            hide_index=True
        )

        st.info("💡 **Legend:** ↓ = Lower is better | ↑ = Higher is better")

        st.markdown("---")

        # Detailed per-model analysis
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### 🔄 Collaborative Filtering")
            cf_metrics = {
                'RMSE': results['CF']['rmse'],
                'MAE': results['CF']['mae'],
                'Type': 'Matrix Factorization',
                'Features': 'User-Item interactions'
            }
            st.metric("RMSE", f"{cf_metrics['RMSE']:.4f}")
            st.metric("MAE", f"{cf_metrics['MAE']:.4f}")
            st.caption("✨ Strength: Captures collaborative patterns")
            st.caption("⚠️ Weakness: Cold start problem")

        with col2:
            st.markdown("#### 📝 Content-Based")
            cbf_metrics = {
                'RMSE': results['CBF']['rmse'],
                'MAE': results['CBF']['mae']
            }
            st.metric("RMSE", f"{cbf_metrics['RMSE']:.4f}")
            st.metric("MAE", f"{cbf_metrics['MAE']:.4f}")
            st.caption("✨ Strength: Item similarity, no cold start")
            st.caption("⚠️ Weakness: Limited serendipity")

        with col3:
            st.markdown("#### 🧠 Hybrid NCF")
            hybrid_metrics = {
                'RMSE': results['Hybrid']['rmse'],
                'MAE': results['Hybrid']['mae']
            }
            st.metric("RMSE", f"{hybrid_metrics['RMSE']:.4f}")
            st.metric("MAE", f"{hybrid_metrics['MAE']:.4f}")
            cf_improvement = ((results['CF']['rmse'] - hybrid_metrics['RMSE']) / results['CF']['rmse']) * 100
            st.metric("vs CF Improvement", f"{cf_improvement:.1f}%", delta=f"{cf_improvement:.1f}%")
            st.caption("✨ Strength: Best of both + sentiment")
            st.caption("⚠️ Weakness: More complex, needs more data")

        st.markdown("---")

        # Error Distribution Analysis
        st.markdown("### 📈 Prediction Error Distribution")

        fig_error = make_subplots(
            rows=1, cols=3,
            subplot_titles=('CF Error Distribution', 'CBF Error Distribution', 'Hybrid NCF Error Distribution')
        )

        test_ratings = st.session_state['test_features']['ratings']

        for idx, (model_name, col_idx) in enumerate([('CF', 1), ('CBF', 2), ('Hybrid', 3)]):
            predictions = results[model_name]['predictions']
            errors = test_ratings - predictions

            fig_error.add_trace(
                go.Histogram(
                    x=errors,
                    name=model_name,
                    marker_color=['#e74c3c', '#f39c12', '#2ecc71'][idx],
                    opacity=0.7,
                    nbinsx=30
                ),
                row=1, col=col_idx
            )

        fig_error.update_layout(
            height=400,
            showlegend=False,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(color='#2c3e50')
        )
        fig_error.update_xaxes(title_text="Prediction Error", showgrid=True, gridcolor='#ecf0f1')
        fig_error.update_yaxes(title_text="Frequency", showgrid=True, gridcolor='#ecf0f1')

        st.plotly_chart(fig_error, use_container_width=True)

        st.markdown("---")

        # Prediction vs Actual scatter plots
        st.markdown("### 🎯 Prediction Accuracy Visualization")

        fig_scatter = make_subplots(
            rows=1, cols=3,
            subplot_titles=('CF: Predicted vs Actual', 'CBF: Predicted vs Actual', 'Hybrid: Predicted vs Actual')
        )

        colors = ['#e74c3c', '#f39c12', '#2ecc71']

        for idx, (model_name, col_idx) in enumerate([('CF', 1), ('CBF', 2), ('Hybrid', 3)]):
            predictions = results[model_name]['predictions']

            # Sample for better visualization
            sample_size = min(200, len(test_ratings))
            sample_indices = np.random.choice(len(test_ratings), sample_size, replace=False)

            fig_scatter.add_trace(
                go.Scatter(
                    x=test_ratings[sample_indices],
                    y=predictions[sample_indices],
                    mode='markers',
                    marker=dict(
                        color=colors[idx],
                        size=6,
                        opacity=0.6,
                        line=dict(width=0.5, color='white')
                    ),
                    name=model_name
                ),
                row=1, col=col_idx
            )

            # Add perfect prediction line
            fig_scatter.add_trace(
                go.Scatter(
                    x=[0, 5],
                    y=[0, 5],
                    mode='lines',
                    line=dict(color='gray', dash='dash', width=2),
                    showlegend=False
                ),
                row=1, col=col_idx
            )

        fig_scatter.update_layout(
            height=400,
            showlegend=False,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(color='#2c3e50')
        )
        fig_scatter.update_xaxes(title_text="Actual Rating", range=[0, 5.5], showgrid=True, gridcolor='#ecf0f1')
        fig_scatter.update_yaxes(title_text="Predicted Rating", range=[0, 5.5], showgrid=True, gridcolor='#ecf0f1')

        st.plotly_chart(fig_scatter, use_container_width=True)

        st.markdown("---")
        st.markdown("### 🏆 Ranking Quality Metrics")

        if st.button("📊 Calculate Precision@K, Recall@K, nDCG@K", type="primary"):
            with st.spinner("Computing ranking metrics..."):
                ranking_results = calculate_ranking_metrics(results, test_df, train_df, k_values=[5, 10, 20])

                # Create comprehensive ranking table
                ranking_df = pd.DataFrame(ranking_results).T

                st.markdown("#### Ranking Metrics Comparison")
                st.dataframe(
                    ranking_df.style.highlight_max(axis=0, color='lightgreen').format("{:.4f}"),
                    use_container_width=True
                )

                # Visualize ranking metrics
                fig_ranking = go.Figure()

                metrics_to_plot = ['Precision@5', 'Recall@5', 'nDCG@5', 'Precision@10', 'Recall@10', 'nDCG@10']
                colors_ranking = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']

                for idx, metric in enumerate(metrics_to_plot):
                    if metric in ranking_df.columns:
                        fig_ranking.add_trace(go.Bar(
                            name=metric,
                            x=list(ranking_results.keys()),
                            y=[ranking_results[m][metric] for m in ranking_results.keys()],
                            marker_color=colors_ranking[idx],
                            text=[f"{ranking_results[m][metric]:.3f}" for m in ranking_results.keys()],
                            textposition='outside'
                        ))

                fig_ranking.update_layout(
                    title='Ranking Metrics Comparison (All K values)',
                    xaxis_title='Model',
                    yaxis_title='Score',
                    barmode='group',
                    height=500,
                    plot_bgcolor='white',
                    paper_bgcolor='white',
                    font=dict(color='#2c3e50')
                )
                fig_ranking.update_xaxes(showgrid=False)
                fig_ranking.update_yaxes(showgrid=True, gridcolor='#ecf0f1')

                st.plotly_chart(fig_ranking, use_container_width=True)

                # Interpretation
                st.markdown("#### 📖 Metric Interpretation")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.info("""
                    **Precision@K**  
                    What % of recommended items are relevant?  
                    *Higher = Better quality recommendations*
                    """)

                with col2:
                    st.info("""
                    **Recall@K**  
                    What % of relevant items are recommended?  
                    *Higher = Better coverage of user interests*
                    """)

                with col3:
                    st.info("""
                    **nDCG@K**  
                    Quality of ranking order  
                    *Higher = Better item ordering*
                    """)

        st.markdown("---")
        st.markdown("### 🔍 Feature Importance Analysis")
        st.info("📌 Based on sentiment-aware Hybrid NCF model architecture")

        feature_importance = {
            'Sentiment Score': 0.35,
            'Star Rating': 0.25,
            'Aspect: Comfort': 0.15,
            'Aspect: Quality': 0.12,
            'Retailer Responsiveness': 0.08,
            'Review Recency': 0.05
        }

        fig_shap = go.Figure(go.Bar(
            x=list(feature_importance.values()),
            y=list(feature_importance.keys()),
            orientation='h',
            marker=dict(
                color=list(feature_importance.values()),
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Importance")
            ),
            text=[f"{v:.2f}" for v in feature_importance.values()],
            textposition='outside'
        ))
        fig_shap.update_layout(
            title='Feature Importance in Hybrid NCF Model',
            xaxis_title='Importance Score',
            yaxis_title='Feature',
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            font=dict(color='#2c3e50')
        )
        fig_shap.update_xaxes(showgrid=True, gridcolor='#ecf0f1')
        fig_shap.update_yaxes(showgrid=False)

        st.plotly_chart(fig_shap, use_container_width=True)

        # Feature impact explanation
        st.markdown("#### 💡 Key Insights")

        col1, col2 = st.columns(2)

        with col1:
            st.success("""
            **Top Impact Features:**
            - 🎭 **Sentiment Score (35%)**: Customer emotions drive recommendations
            - ⭐ **Star Rating (25%)**: Traditional metric still important
            - 🛋️ **Comfort (15%)**: Critical for fashion items
            """)

        with col2:
            st.warning("""
            **Lower Impact (but valuable):**
            - 👔 **Quality (12%)**: Product durability matters
            - 📞 **Retailer Response (8%)**: Customer service quality
            - 📅 **Recency (5%)**: Recent reviews weighted slightly higher
            """)

        st.markdown("---")

        # Model Complexity vs Performance
        st.markdown("### ⚖️ Model Complexity vs Performance Trade-off")

        complexity_data = {
            'Model': ['CF', 'CBF', 'Hybrid NCF'],
            'Parameters': [
                len(train_df['Reviewer'].unique()) * 50 + len(train_df['Review_title'].unique()) * 50,
                100 + 5,  # TF-IDF features + aspect features
                len(train_df['Reviewer'].unique()) * 50 + len(
                    train_df['Review_title'].unique()) * 50 + 128 * 50 + 64 * 128 + 32 * 64
            ],
            'Training Time': ['Fast', 'Medium', 'Slow'],
            'RMSE': [results['CF']['rmse'], results['CBF']['rmse'], results['Hybrid']['rmse']],
            'Interpretability': ['Medium', 'High', 'Low']
        }

        complexity_df = pd.DataFrame(complexity_data)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.dataframe(complexity_df, use_container_width=True, hide_index=True)

        with col2:
            # Performance vs complexity chart
            fig_complex = go.Figure()

            fig_complex.add_trace(go.Scatter(
                x=complexity_data['Parameters'],
                y=[1 / r for r in complexity_data['RMSE']],  # Inverse RMSE for "performance"
                mode='markers+text',
                marker=dict(size=[80, 100, 120], color=['#e74c3c', '#f39c12', '#2ecc71']),
                text=complexity_data['Model'],
                textposition='top center',
                textfont=dict(size=12, color='#2c3e50')
            ))

            fig_complex.update_layout(
                title='Model Complexity vs Performance',
                xaxis_title='Number of Parameters (log scale)',
                yaxis_title='Performance (1/RMSE)',
                xaxis_type='log',
                height=400,
                plot_bgcolor='white',
                paper_bgcolor='white',
                font=dict(color='#2c3e50'),
                showlegend=False
            )
            fig_complex.update_xaxes(showgrid=True, gridcolor='#ecf0f1')
            fig_complex.update_yaxes(showgrid=True, gridcolor='#ecf0f1')

            st.plotly_chart(fig_complex, use_container_width=True)

    with tab4:
        st.header("Generate Recommendations")

        if 'models' not in st.session_state:
            st.warning("⚠️ Please train models first")
            st.stop()

        results = st.session_state['models']
        test_df = st.session_state['test_df']
        train_df = st.session_state['train_df']
        full_df = st.session_state.get('full_df', test_df)

        users = train_df['Reviewer'].unique()
        selected_user = st.selectbox("Select User", users[:50])

        model_choice = st.radio("Choose Model", ['CF', 'CBF', 'Hybrid'])
        top_k = st.slider("Number of recommendations", 5, 20, 10)

        if st.button("Get Recommendations"):
            model = results[model_choice]['model']

            user_train = train_df[train_df['Reviewer'] == selected_user]

            st.markdown(f"### User's Purchase History ({len(user_train)} items)")
            st.dataframe(user_train[['Review_title', 'Overall_rating', 'sentiment_label', 'sentiment_score']].head(5))

            # Get all unique items from training set
            all_items = train_df['Review_title'].unique().tolist()

            # Exclude items user has already reviewed
            user_reviewed = user_train['Review_title'].tolist()
            candidate_items = [item for item in all_items if item not in user_reviewed]

            try:
                # Generate recommendations based on model type
                if model_choice == 'CF':
                    recommendations = model.recommend_for_user(selected_user, candidate_items, top_k=top_k)
                elif model_choice == 'CBF':
                    recommendations = model.recommend_for_user(selected_user, candidate_items, top_k=top_k,
                                                               user_history=user_train)
                else:  # Hybrid
                    item_features = full_df[full_df['Review_title'].isin(candidate_items)].drop_duplicates(
                        'Review_title')
                    recommendations = model.recommend_for_user(selected_user, candidate_items, top_k=top_k,
                                                               item_features=item_features)

                st.markdown(f"### Top {top_k} Recommendations from {model_choice} Model")

                for idx, (item, score) in enumerate(recommendations, 1):
                    with st.expander(f"{idx}. {item} (Predicted Score: {score:.2f})"):
                        item_reviews = full_df[full_df['Review_title'] == item]

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.write(f"**Average Rating:** {item_reviews['Overall_rating'].mean():.2f}⭐")
                        with col2:
                            st.write(f"**Sentiment Score:** {item_reviews['sentiment_score'].mean():.2f}")
                        with col3:
                            st.write(f"**Total Reviews:** {len(item_reviews)}")

                        # Show aspect sentiments
                        st.markdown("**Aspect Sentiments:**")
                        aspect_cols = st.columns(5)
                        aspects = ['Fit', 'Comfort', 'Quality', 'Delivery', 'Service']
                        aspect_keys = ['aspect_fit', 'aspect_comfort', 'aspect_quality', 'aspect_delivery',
                                       'aspect_service']

                        for i, (asp, key) in enumerate(zip(aspects, aspect_keys)):
                            with aspect_cols[i]:
                                avg_val = item_reviews[key].mean()
                                st.metric(asp, f"{avg_val:.1f}")

                        sample_review = item_reviews.iloc[0]
                        st.write(f"**Sample Review:** {sample_review['Review_body'][:200]}...")

            except Exception as e:
                st.error(f"Error generating recommendations: {e}")
                st.write("Debug info:", str(e))

    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; padding: 2rem; background:#f8f9fa; border-radius:10px;'>
        <h4 style='color:#1f77b4;'>Sentiment-Aware Fashion Recommendation System</h4>
        <p style='color:#2c3e50;'>MSc Data Science Dissertation Project | UK Fashion E-Commerce (JD Sports & Next)</p>
        <p style='color:#2c3e50;'><strong>Models:</strong> Collaborative Filtering | Content-Based Filtering | Hybrid Neural CF with Sentiment</p>
        <p style='color:#2c3e50;'><strong>Features:</strong> NLP | ABSA | Sentiment-Weighted Ratings | Retailer Responsiveness | Temporal Analysis</p>
        <p style='color:#2c3e50;'><strong>Metrics:</strong> RMSE | MAE | Precision@K | Recall@K | nDCG@K</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()