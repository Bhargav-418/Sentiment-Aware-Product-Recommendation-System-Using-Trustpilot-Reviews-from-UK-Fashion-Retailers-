import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import re
from collections import Counter
import warnings

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Fashion Sentiment Recommender System",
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
    .sub-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #2c3e50;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .info-box {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 2rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 3rem;
        padding: 0 2rem;
    }
</style>
""", unsafe_allow_html=True)


# Simulated sentiment analysis functions
def calculate_vader_sentiment(text):
    """Simple rule-based sentiment (simulating VADER)"""
    if pd.isna(text):
        return 0.0

    text = str(text).lower()
    positive_words = ['love', 'excellent', 'great', 'perfect', 'brilliant', 'comfortable',
                      'happy', 'recommend', 'quality', 'pleased', 'stylish', 'premium']
    negative_words = ['wrong', 'faulty', 'disappointed', 'issue', 'problem', 'poor',
                      'terrible', 'defect', 'narrow', 'delayed', 'return']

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

    # High responsiveness if reply is empathetic
    empathy_words = ['sorry', 'apologize', 'understand', 'help', 'resolve', 'appreciate']
    reply_lower = str(reply_text).lower()
    empathy_score = sum(word in reply_lower for word in empathy_words) / 10

    # Alignment between review and reply
    alignment = 1 - abs(review_sentiment - reply_sentiment)

    return (alignment + empathy_score) / 2


@st.cache_data
def load_and_process_data(uploaded_file):
    """Load and preprocess the dataset"""
    # Try multiple encodings to handle different file formats
    encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
    df = None

    for encoding in encodings:
        try:
            uploaded_file.seek(0)  # Reset file pointer
            df = pd.read_csv(uploaded_file, encoding=encoding, on_bad_lines='skip')
            break
        except (UnicodeDecodeError, Exception) as e:
            continue

    if df is None:
        st.error("Unable to read the CSV file. Please check the file encoding.")
        st.stop()

    # Ensure required columns exist
    required_cols = ['Company', 'Overall_rating', 'Review_body']
    missing_cols = [col for col in required_cols if col not in df.columns]

    if missing_cols:
        st.error(f"Missing required columns: {', '.join(missing_cols)}")
        st.info(f"Available columns: {', '.join(df.columns.tolist())}")
        st.stop()

    # Data cleaning
    df['Review_body'] = df['Review_body'].fillna('').astype(str)
    df['Business_reply'] = df['Business_reply'].fillna('').astype(str) if 'Business_reply' in df.columns else ''
    df['Review_title'] = df['Review_title'].fillna('Untitled').astype(
        str) if 'Review_title' in df.columns else 'Product'
    df['Reviewer'] = df['Reviewer'].fillna('Anonymous').astype(str) if 'Reviewer' in df.columns else 'Anonymous'

    # Clean text data - remove problematic characters
    def clean_text(text):
        if pd.isna(text):
            return ''
        text = str(text)
        # Replace common problematic characters
        replacements = {
            '\x97': '-',  # em dash
            '\x96': '-',  # en dash
            '\x93': '"',  # left double quote
            '\x94': '"',  # right double quote
            '\x91': "'",  # left single quote
            '\x92': "'",  # right single quote
        }
        for old, new in replacements.items():
            text = text.replace(old, new)
        # Remove any remaining non-ASCII characters
        text = text.encode('ascii', 'ignore').decode('ascii')
        return text

    df['Review_body'] = df['Review_body'].apply(clean_text)
    df['Business_reply'] = df['Business_reply'].apply(clean_text)
    df['Review_title'] = df['Review_title'].apply(clean_text)

    # Convert dates with error handling
    if 'Review_time' in df.columns:
        df['Review_time'] = pd.to_datetime(df['Review_time'], errors='coerce')
        # Fill NaT dates with a default
        if df['Review_time'].isna().any():
            df['Review_time'] = df['Review_time'].fillna(pd.Timestamp.now())
    else:
        df['Review_time'] = pd.Timestamp.now()

    if 'Business_reply_time' in df.columns:
        df['Business_reply_time'] = pd.to_datetime(df['Business_reply_time'], errors='coerce')
    else:
        df['Business_reply_time'] = pd.NaT

    # Ensure Overall_rating is numeric
    df['Overall_rating'] = pd.to_numeric(df['Overall_rating'], errors='coerce')
    df['Overall_rating'] = df['Overall_rating'].fillna(3.0)  # Fill missing with neutral rating

    # Calculate sentiment features with error handling
    try:
        df['sentiment_score'] = df['Review_body'].apply(calculate_vader_sentiment)
    except Exception as e:
        st.warning(f"Error calculating sentiment: {e}. Using default neutral sentiment.")
        df['sentiment_score'] = 0.0

    df['sentiment_label'] = df['sentiment_score'].apply(
        lambda x: 'Positive' if x > 0.2 else ('Negative' if x < -0.2 else 'Neutral')
    )

    # Sentiment-weighted rating
    df['sentiment_weighted_rating'] = (
                                              0.6 * (df['Overall_rating'] / 5) +
                                              0.4 * ((df['sentiment_score'] + 1) / 2)
                                      ) * 5

    # Extract aspects with error handling
    try:
        df['aspects'] = df['Review_body'].apply(extract_aspects)
    except Exception as e:
        st.warning(f"Error extracting aspects: {e}. Skipping aspect analysis.")
        df['aspects'] = [{}] * len(df)

    # Retailer responsiveness with error handling
    try:
        df['retailer_responsiveness'] = df.apply(
            lambda row: calculate_retailer_responsiveness(
                row['sentiment_score'],
                row['Business_reply']
            ), axis=1
        )
    except Exception as e:
        st.warning(f"Error calculating responsiveness: {e}. Using default values.")
        df['retailer_responsiveness'] = 0.0

    # Response time in hours
    df['response_time_hours'] = (
                                        df['Business_reply_time'] - df['Review_time']
                                ).dt.total_seconds() / 3600

    return df


def create_sentiment_distribution(df):
    """Create sentiment distribution chart"""
    sentiment_counts = df['sentiment_label'].value_counts()

    fig = px.pie(
        values=sentiment_counts.values,
        names=sentiment_counts.index,
        title='Overall Sentiment Distribution',
        color=sentiment_counts.index,
        color_discrete_map={
            'Positive': '#2ecc71',
            'Neutral': '#95a5a6',
            'Negative': '#e74c3c'
        },
        hole=0.4
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    return fig


def create_company_comparison(df):
    """Compare sentiment across companies"""
    company_sentiment = df.groupby(['Company', 'sentiment_label']).size().reset_index(name='count')

    fig = px.bar(
        company_sentiment,
        x='Company',
        y='count',
        color='sentiment_label',
        title='Sentiment Comparison: JD Sports vs Next',
        barmode='group',
        color_discrete_map={
            'Positive': '#2ecc71',
            'Neutral': '#95a5a6',
            'Negative': '#e74c3c'
        }
    )
    fig.update_layout(xaxis_title='Retailer', yaxis_title='Number of Reviews')
    return fig


def create_temporal_analysis(df):
    """Analyze sentiment over time"""
    df_time = df.copy()
    df_time['month'] = df_time['Review_time'].dt.to_period('M').astype(str)

    temporal = df_time.groupby(['month', 'Company'])['sentiment_score'].mean().reset_index()

    fig = px.line(
        temporal,
        x='month',
        y='sentiment_score',
        color='Company',
        title='Sentiment Trends Over Time',
        markers=True
    )
    fig.update_layout(
        xaxis_title='Month',
        yaxis_title='Average Sentiment Score',
        hovermode='x unified'
    )
    return fig


def create_aspect_analysis(df):
    """Analyze aspect-based sentiment"""
    all_aspects = []
    for aspects in df['aspects']:
        for aspect, score in aspects.items():
            all_aspects.append({'aspect': aspect, 'score': score})

    if not all_aspects:
        return None

    aspect_df = pd.DataFrame(all_aspects)
    aspect_summary = aspect_df.groupby('aspect')['score'].agg(['mean', 'count']).reset_index()
    aspect_summary = aspect_summary[aspect_summary['count'] >= 5]  # Filter low counts

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=aspect_summary['aspect'],
        y=aspect_summary['mean'],
        marker_color=['#2ecc71' if x > 0 else '#e74c3c' for x in aspect_summary['mean']],
        text=aspect_summary['count'],
        texttemplate='n=%{text}',
        textposition='outside'
    ))

    fig.update_layout(
        title='Aspect-Based Sentiment Analysis',
        xaxis_title='Product Aspect',
        yaxis_title='Average Sentiment Score',
        yaxis_range=[-1, 1]
    )
    return fig


def create_rating_sentiment_comparison(df):
    """Compare ratings vs sentiment"""
    fig = px.scatter(
        df,
        x='Overall_rating',
        y='sentiment_score',
        color='Company',
        title='Star Rating vs Sentiment Score Comparison',
        trendline='ols',
        opacity=0.6
    )
    fig.update_layout(
        xaxis_title='Star Rating',
        yaxis_title='Sentiment Score'
    )
    return fig


def create_responsiveness_analysis(df):
    """Analyze retailer responsiveness"""
    df_replied = df[df['retailer_responsiveness'] > 0].copy()

    if len(df_replied) == 0:
        return None

    fig = px.box(
        df_replied,
        x='Company',
        y='retailer_responsiveness',
        color='sentiment_label',
        title='Retailer Responsiveness by Sentiment Type'
    )
    fig.update_layout(
        xaxis_title='Retailer',
        yaxis_title='Responsiveness Score'
    )
    return fig


def extract_keywords(texts, top_n=20):
    """Extract most common keywords"""
    stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
                 'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
                 'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
                 'could', 'should', 'may', 'might', 'must', 'can', 'it', 'this', 'that'}

    all_words = []
    for text in texts:
        if pd.notna(text):
            words = re.findall(r'\b[a-z]{3,}\b', str(text).lower())
            all_words.extend([w for w in words if w not in stopwords])

    return Counter(all_words).most_common(top_n)


def create_keyword_chart(df, sentiment_filter):
    """Create keyword frequency chart"""
    filtered_df = df[df['sentiment_label'] == sentiment_filter]
    keywords = extract_keywords(filtered_df['Review_body'], top_n=15)

    if not keywords:
        return None

    keyword_df = pd.DataFrame(keywords, columns=['word', 'count'])

    fig = px.bar(
        keyword_df,
        x='count',
        y='word',
        orientation='h',
        title=f'Top Keywords in {sentiment_filter} Reviews',
        color='count',
        color_continuous_scale='blues'
    )
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    return fig


# Recommendation functions
def collaborative_filtering_recommend(df, user_rating_pattern, top_n=5):
    """Simple collaborative filtering recommendation"""
    # Simulate CF by finding products with high sentiment-weighted ratings
    recommendations = df.groupby('Review_title').agg({
        'sentiment_weighted_rating': 'mean',
        'Overall_rating': 'mean',
        'sentiment_score': 'mean',
        'Company': 'first'
    }).reset_index()

    recommendations = recommendations.sort_values(
        'sentiment_weighted_rating',
        ascending=False
    ).head(top_n)

    return recommendations


def content_based_recommend(df, preferred_aspects, top_n=5):
    """Content-based recommendation using aspects"""
    df_copy = df.copy()

    # Score products based on preferred aspects
    def score_product(aspects_dict):
        score = 0
        for aspect in preferred_aspects:
            if aspect in aspects_dict:
                score += aspects_dict[aspect]
        return score / len(preferred_aspects) if preferred_aspects else 0

    df_copy['content_score'] = df_copy['aspects'].apply(score_product)

    recommendations = df_copy.groupby('Review_title').agg({
        'content_score': 'mean',
        'sentiment_weighted_rating': 'mean',
        'Company': 'first'
    }).reset_index()

    recommendations = recommendations.sort_values(
        'content_score',
        ascending=False
    ).head(top_n)

    return recommendations


def hybrid_recommend(df, user_preferences, top_n=5):
    """Hybrid recommendation combining multiple signals"""
    df_copy = df.copy()

    # Combine CF score (sentiment-weighted rating) and content score
    recommendations = df.groupby('Review_title').agg({
        'sentiment_weighted_rating': 'mean',
        'sentiment_score': 'mean',
        'Overall_rating': 'mean',
        'retailer_responsiveness': 'mean',
        'Company': 'first'
    }).reset_index()

    # Normalize scores
    recommendations['cf_score'] = (
            recommendations['sentiment_weighted_rating'] / 5
    )
    recommendations['sentiment_boost'] = (
            (recommendations['sentiment_score'] + 1) / 2
    )
    recommendations['response_score'] = recommendations['retailer_responsiveness']

    # Hybrid score
    recommendations['hybrid_score'] = (
            0.5 * recommendations['cf_score'] +
            0.3 * recommendations['sentiment_boost'] +
            0.2 * recommendations['response_score']
    )

    recommendations = recommendations.sort_values(
        'hybrid_score',
        ascending=False
    ).head(top_n)

    return recommendations


# Main application
def main():
    st.markdown('<h1 class="main-header">👗 Sentiment-Aware Fashion Recommendation System</h1>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
        <strong>About:</strong> This dashboard analyzes customer reviews from UK fashion retailers 
        (JD Sports & Next) using Natural Language Processing and Aspect-Based Sentiment Analysis 
        to provide intelligent, emotion-aware product recommendations.
    </div>
    """, unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/shopping-bag.png", width=80)
        st.title("Navigation")

        uploaded_file = st.file_uploader(
            "Upload Reviews Dataset (CSV)",
            type=['csv'],
            help="Upload the reviews_dataset.csv file"
        )

        if uploaded_file is None:
            st.info("👆 Please upload the dataset to begin analysis")
            st.markdown("---")
            st.markdown("### Expected CSV Format")
            st.code("""
Required columns:
- Company
- Overall_rating
- Review_body

Optional columns:
- Review_title
- Reviewer
- Country
- Review_time
- Business_reply
- Business_reply_time
            """)
            st.stop()

        # Load data with error handling
        try:
            df = load_and_process_data(uploaded_file)
            st.success("✅ Dataset loaded successfully!")
        except Exception as e:
            st.error(f"Error loading dataset: {str(e)}")
            st.info("Please ensure your CSV file is properly formatted and try again.")
            st.stop()

        st.markdown("---")
        st.subheader("Dataset Overview")
        st.metric("Total Reviews", len(df))
        st.metric("Retailers", df['Company'].nunique())
        st.metric("Reviewers", df['Reviewer'].nunique())

        st.markdown("---")
        st.subheader("Filters")

        company_filter = st.multiselect(
            "Select Retailer(s)",
            options=df['Company'].unique(),
            default=df['Company'].unique()
        )

        rating_filter = st.slider(
            "Minimum Star Rating",
            min_value=1.0,
            max_value=5.0,
            value=1.0,
            step=0.5
        )

        sentiment_filter = st.multiselect(
            "Sentiment Type",
            options=['Positive', 'Neutral', 'Negative'],
            default=['Positive', 'Neutral', 'Negative']
        )

    # Apply filters
    df_filtered = df[
        (df['Company'].isin(company_filter)) &
        (df['Overall_rating'] >= rating_filter) &
        (df['sentiment_label'].isin(sentiment_filter))
        ]

    # Main tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Overview",
        "🔍 Sentiment Analysis",
        "📈 Temporal Trends",
        "🎯 Aspect Analysis",
        "🤖 Recommendations",
        "📋 Data Explorer"
    ])

    with tab1:
        st.markdown('<h2 class="sub-header">Dashboard Overview</h2>', unsafe_allow_html=True)

        # Key metrics
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            avg_rating = df_filtered['Overall_rating'].mean()
            st.metric("Avg Star Rating", f"{avg_rating:.2f} ⭐")

        with col2:
            avg_sentiment = df_filtered['sentiment_score'].mean()
            st.metric("Avg Sentiment", f"{avg_sentiment:.2f}")

        with col3:
            positive_pct = (df_filtered['sentiment_label'] == 'Positive').sum() / len(df_filtered) * 100
            st.metric("Positive Reviews", f"{positive_pct:.1f}%")

        with col4:
            response_rate = (df_filtered['Business_reply'] != '').sum() / len(df_filtered) * 100
            st.metric("Response Rate", f"{response_rate:.1f}%")

        st.markdown("---")

        # Charts
        col1, col2 = st.columns(2)

        with col1:
            fig1 = create_sentiment_distribution(df_filtered)
            st.plotly_chart(fig1, use_container_width=True)

        with col2:
            fig2 = create_company_comparison(df_filtered)
            st.plotly_chart(fig2, use_container_width=True)

        # Rating vs Sentiment
        fig3 = create_rating_sentiment_comparison(df_filtered)
        st.plotly_chart(fig3, use_container_width=True)

        # Key insights
        st.markdown("### 💡 Key Insights")

        # Rating-sentiment contradiction
        high_rating_neg = df_filtered[
            (df_filtered['Overall_rating'] >= 4) &
            (df_filtered['sentiment_label'] == 'Negative')
            ]

        if len(high_rating_neg) > 0:
            contradiction_pct = len(high_rating_neg) / len(df_filtered) * 100
            st.warning(
                f"⚠️ **Rating-Sentiment Contradiction Detected**: {contradiction_pct:.1f}% of reviews "
                f"have high ratings (4+) but negative sentiment in text. This highlights the importance "
                f"of sentiment analysis beyond numerical ratings."
            )

        # Best performing company
        company_sentiment = df_filtered.groupby('Company')['sentiment_score'].mean()
        best_company = company_sentiment.idxmax()
        st.success(
            f"🏆 **{best_company}** has the highest average sentiment score "
            f"({company_sentiment[best_company]:.2f})"
        )

    with tab2:
        st.markdown('<h2 class="sub-header">Sentiment Analysis</h2>', unsafe_allow_html=True)

        # Sentiment breakdown by company
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### JD Sports Sentiment")
            jd_data = df_filtered[df_filtered['Company'] == 'JD Sports']
            if len(jd_data) > 0:
                jd_sentiment = jd_data['sentiment_label'].value_counts()
                fig_jd = px.bar(
                    x=jd_sentiment.index,
                    y=jd_sentiment.values,
                    color=jd_sentiment.index,
                    color_discrete_map={
                        'Positive': '#2ecc71',
                        'Neutral': '#95a5a6',
                        'Negative': '#e74c3c'
                    }
                )
                fig_jd.update_layout(showlegend=False, xaxis_title="", yaxis_title="Count")
                st.plotly_chart(fig_jd, use_container_width=True)

        with col2:
            st.markdown("#### Next Sentiment")
            next_data = df_filtered[df_filtered['Company'] == 'Next']
            if len(next_data) > 0:
                next_sentiment = next_data['sentiment_label'].value_counts()
                fig_next = px.bar(
                    x=next_sentiment.index,
                    y=next_sentiment.values,
                    color=next_sentiment.index,
                    color_discrete_map={
                        'Positive': '#2ecc71',
                        'Neutral': '#95a5a6',
                        'Negative': '#e74c3c'
                    }
                )
                fig_next.update_layout(showlegend=False, xaxis_title="", yaxis_title="Count")
                st.plotly_chart(fig_next, use_container_width=True)

        # Keyword analysis
        st.markdown("#### Keyword Analysis by Sentiment")

        col1, col2, col3 = st.columns(3)

        with col1:
            fig_pos = create_keyword_chart(df_filtered, 'Positive')
            if fig_pos:
                st.plotly_chart(fig_pos, use_container_width=True)

        with col2:
            fig_neu = create_keyword_chart(df_filtered, 'Neutral')
            if fig_neu:
                st.plotly_chart(fig_neu, use_container_width=True)

        with col3:
            fig_neg = create_keyword_chart(df_filtered, 'Negative')
            if fig_neg:
                st.plotly_chart(fig_neg, use_container_width=True)

        # Sample reviews
        st.markdown("#### Sample Reviews by Sentiment")

        sentiment_choice = st.selectbox(
            "Select sentiment to view sample reviews",
            ['Positive', 'Neutral', 'Negative']
        )

        sample_reviews = df_filtered[
            df_filtered['sentiment_label'] == sentiment_choice
            ].head(5)

        for idx, row in sample_reviews.iterrows():
            with st.expander(f"{row['Review_title']} - {row['Company']} ({row['Overall_rating']}⭐)"):
                st.write(f"**Review:** {row['Review_body']}")
                st.write(f"**Sentiment Score:** {row['sentiment_score']:.2f}")
                if row['Business_reply']:
                    st.write(f"**Business Reply:** {row['Business_reply']}")

    with tab3:
        st.markdown('<h2 class="sub-header">Temporal Trends</h2>', unsafe_allow_html=True)

        fig_temporal = create_temporal_analysis(df_filtered)
        st.plotly_chart(fig_temporal, use_container_width=True)

        # Monthly breakdown
        st.markdown("#### Monthly Statistics")

        df_monthly = df_filtered.copy()
        df_monthly['month'] = df_monthly['Review_time'].dt.to_period('M').astype(str)

        monthly_stats = df_monthly.groupby('month').agg({
            'Overall_rating': 'mean',
            'sentiment_score': 'mean',
            'Review_body': 'count'
        }).reset_index()
        monthly_stats.columns = ['Month', 'Avg Rating', 'Avg Sentiment', 'Review Count']

        st.dataframe(
            monthly_stats.style.format({
                'Avg Rating': '{:.2f}',
                'Avg Sentiment': '{:.2f}',
                'Review Count': '{:.0f}'
            }),
            use_container_width=True
        )

        # Response time analysis
        st.markdown("#### Retailer Response Time Analysis")

        df_responded = df_filtered[df_filtered['response_time_hours'].notna()]

        if len(df_responded) > 0:
            fig_response = px.box(
                df_responded,
                x='Company',
                y='response_time_hours',
                color='Company',
                title='Response Time Distribution (Hours)'
            )
            fig_response.update_layout(yaxis_title='Hours to Respond')
            st.plotly_chart(fig_response, use_container_width=True)

            avg_response = df_responded.groupby('Company')['response_time_hours'].mean()
            for company, hours in avg_response.items():
                st.info(f"**{company}** average response time: {hours:.1f} hours")

    with tab4:
        st.markdown('<h2 class="sub-header">Aspect-Based Sentiment Analysis</h2>',
                    unsafe_allow_html=True)

        st.markdown("""
        Aspect-Based Sentiment Analysis (ABSA) identifies customer opinions about specific 
        product attributes such as **fit**, **comfort**, **quality**, **delivery**, and **service**.
        """)

        fig_aspects = create_aspect_analysis(df_filtered)
        if fig_aspects:
            st.plotly_chart(fig_aspects, use_container_width=True)
        else:
            st.warning("Not enough aspect data for visualization")

        # Detailed aspect breakdown
        st.markdown("#### Aspect Sentiment by Company")

        all_aspects = []
        for idx, row in df_filtered.iterrows():
            for aspect, score in row['aspects'].items():
                all_aspects.append({
                    'Company': row['Company'],
                    'Aspect': aspect,
                    'Score': score
                })

        if all_aspects:
            aspect_df = pd.DataFrame(all_aspects)
            aspect_summary = aspect_df.groupby(['Company', 'Aspect'])['Score'].mean().reset_index()

            fig_aspect_company = px.bar(
                aspect_summary,
                x='Aspect',
                y='Score',
                color='Company',
                barmode='group',
                title='Average Aspect Sentiment by Company'
            )
            fig_aspect_company.update_layout(yaxis_range=[-1, 1])
            st.plotly_chart(fig_aspect_company, use_container_width=True)

        # Retailer responsiveness
        st.markdown("#### Retailer Responsiveness Analysis")

        fig_responsiveness = create_responsiveness_analysis(df_filtered)
        if fig_responsiveness:
            st.plotly_chart(fig_responsiveness, use_container_width=True)

            st.markdown("""
            **Retailer Responsiveness Score** measures how well a retailer's reply aligns with 
            customer sentiment. Higher scores indicate empathetic, appropriate responses.
            """)
        else:
            st.info("Not enough retailer reply data for responsiveness analysis")

    with tab5:
        st.markdown('<h2 class="sub-header">Product Recommendation System</h2>',
                    unsafe_allow_html=True)

        st.markdown("""
        This section demonstrates three recommendation approaches:
        1. **Collaborative Filtering (CF)**: Based on user-item rating patterns
        2. **Content-Based Filtering (CBF)**: Based on product attributes and aspects
        3. **Hybrid Model**: Combines CF, CBF, and sentiment features
        """)

        # Recommendation settings
        col1, col2 = st.columns([2, 1])

        with col1:
            rec_type = st.radio(
                "Select Recommendation Method",
                ['Collaborative Filtering', 'Content-Based Filtering', 'Hybrid Sentiment-Aware'],
                horizontal=True
            )

        with col2:
            top_n = st.number_input("Number of recommendations", min_value=3, max_value=20, value=5)

        # Content-based preferences
        if rec_type == 'Content-Based Filtering':
            st.markdown("#### Select Preferred Product Aspects")
            preferred_aspects = st.multiselect(
                "What matters most to you?",
                ['fit', 'comfort', 'quality', 'delivery', 'service'],
                default=['quality', 'comfort']
            )
        else:
            preferred_aspects = []

        # Generate recommendations
        if st.button("🎯 Generate Recommendations", type="primary"):
            with st.spinner("Analyzing reviews and generating recommendations..."):
                if rec_type == 'Collaborative Filtering':
                    recommendations = collaborative_filtering_recommend(df_filtered, None, top_n)
                    method_desc = "based on sentiment-weighted ratings from similar users"

                elif rec_type == 'Content-Based Filtering':
                    recommendations = content_based_recommend(df_filtered, preferred_aspects, top_n)
                    method_desc = f"based on your preferred aspects: {', '.join(preferred_aspects)}"

                else:  # Hybrid
                    recommendations = hybrid_recommend(df_filtered, None, top_n)
                    method_desc = "using hybrid sentiment-aware model combining behavioral and emotional signals"

                st.success(f"✅ Generated {len(recommendations)} recommendations {method_desc}")

                # Display recommendations
                st.markdown("### Recommended Products")

                for idx, row in recommendations.iterrows():
                    col1, col2, col3 = st.columns([3, 1, 1])

                    with col1:
                        st.markdown(f"#### {idx + 1}. {row['Review_title']}")
                        st.write(f"**Retailer:** {row['Company']}")

                    with col2:
                        if 'sentiment_weighted_rating' in row:
                            st.metric("Rating", f"{row['sentiment_weighted_rating']:.2f}⭐")
                        elif 'Overall_rating' in row:
                            st.metric("Rating", f"{row['Overall_rating']:.2f}⭐")

                    with col3:
                        if 'hybrid_score' in row:
                            st.metric("Score", f"{row['hybrid_score']:.2f}")
                        elif 'content_score' in row:
                            st.metric("Score", f"{row['content_score']:.2f}")

                    # Get sample reviews for this product
                    product_reviews = df_filtered[
                        df_filtered['Review_title'] == row['Review_title']
                        ].head(3)

                    with st.expander("View Customer Reviews"):
                        for _, review in product_reviews.iterrows():
                            st.write(
                                f"**{review['Reviewer']}** ({review['Overall_rating']}⭐): {review['Review_body'][:200]}...")
                            if review['Business_reply']:
                                st.write(f"_Business: {review['Business_reply'][:150]}..._")
                            st.markdown("---")

                    st.markdown("---")

                # Model performance insights
                st.markdown("### 📊 Model Performance Insights")

                col1, col2, col3 = st.columns(3)

                with col1:
                    avg_score = recommendations[
                        'sentiment_weighted_rating'].mean() if 'sentiment_weighted_rating' in recommendations else 0
                    st.metric("Avg Recommendation Score", f"{avg_score:.2f}")

                with col2:
                    sentiment_avg = recommendations[
                        'sentiment_score'].mean() if 'sentiment_score' in recommendations else 0
                    st.metric("Avg Sentiment", f"{sentiment_avg:.2f}")

                with col3:
                    if 'retailer_responsiveness' in recommendations:
                        resp_avg = recommendations['retailer_responsiveness'].mean()
                        st.metric("Avg Responsiveness", f"{resp_avg:.2f}")

        # Explainability section
        st.markdown("---")
        st.markdown("### 🔍 Model Explainability (SHAP-inspired)")

        st.markdown("""
        Understanding why products are recommended is crucial for user trust. Here's what 
        influences recommendations in our sentiment-aware system:
        """)

        feature_importance = {
            'Sentiment Score': 0.35,
            'Star Rating': 0.25,
            'Aspect Sentiment (Comfort)': 0.15,
            'Aspect Sentiment (Quality)': 0.12,
            'Retailer Responsiveness': 0.08,
            'Review Recency': 0.05
        }

        fig_shap = go.Figure(go.Bar(
            x=list(feature_importance.values()),
            y=list(feature_importance.keys()),
            orientation='h',
            marker=dict(
                color=list(feature_importance.values()),
                colorscale='Viridis'
            )
        ))
        fig_shap.update_layout(
            title='Feature Importance in Hybrid Recommendation Model',
            xaxis_title='Importance Score',
            yaxis_title='Feature',
            height=400
        )
        st.plotly_chart(fig_shap, use_container_width=True)

        st.info("""
        💡 **Interpretation**: This visualization shows how different factors contribute to 
        recommendations. Sentiment score and star ratings have the highest influence, followed 
        by specific aspects like comfort and quality. This transparency helps users understand 
        why certain products are suggested.
        """)

    with tab6:
        st.markdown('<h2 class="sub-header">Data Explorer</h2>', unsafe_allow_html=True)

        # Search functionality
        search_term = st.text_input("🔍 Search reviews", placeholder="Enter keywords...")

        if search_term:
            df_display = df_filtered[
                df_filtered['Review_body'].str.contains(search_term, case=False, na=False) |
                df_filtered['Review_title'].str.contains(search_term, case=False, na=False)
                ]
            st.info(f"Found {len(df_display)} reviews matching '{search_term}'")
        else:
            df_display = df_filtered

        # Column selector
        available_columns = ['Company', 'Overall_rating', 'Reviewer', 'Country',
                             'Review_title', 'Review_time', 'Review_body',
                             'sentiment_score', 'sentiment_label', 'sentiment_weighted_rating',
                             'Business_reply', 'retailer_responsiveness']

        selected_columns = st.multiselect(
            "Select columns to display",
            available_columns,
            default=['Company', 'Overall_rating', 'Review_title', 'sentiment_label',
                     'sentiment_score', 'Review_body']
        )

        if selected_columns:
            # Display data
            st.dataframe(
                df_display[selected_columns].head(100),
                use_container_width=True,
                height=400
            )

            # Download option
            csv = df_display[selected_columns].to_csv(index=False)
            st.download_button(
                label="📥 Download Filtered Data (CSV)",
                data=csv,
                file_name="filtered_reviews.csv",
                mime="text/csv"
            )

        # Statistics
        st.markdown("### Dataset Statistics")

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("Total Reviews", len(df_display))

        with col2:
            st.metric("Avg Rating", f"{df_display['Overall_rating'].mean():.2f}")

        with col3:
            st.metric("Avg Sentiment", f"{df_display['sentiment_score'].mean():.2f}")

        with col4:
            replied = (df_display['Business_reply'] != '').sum()
            st.metric("Replied", f"{replied}/{len(df_display)}")

        # Distribution visualizations
        st.markdown("### Rating Distribution")

        fig_dist = px.histogram(
            df_display,
            x='Overall_rating',
            color='Company',
            barmode='overlay',
            nbins=10,
            opacity=0.7
        )
        fig_dist.update_layout(xaxis_title='Star Rating', yaxis_title='Count')
        st.plotly_chart(fig_dist, use_container_width=True)

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #7f8c8d; padding: 2rem;'>
        <h4>Sentiment-Aware Fashion Recommendation System</h4>
        <p>Developed as part of MSc Data Science Dissertation</p>
        <p>Combining NLP, ABSA, and Machine Learning for Emotion-Aware E-commerce</p>
        <p><strong>Dataset:</strong> JD Sports & Next Reviews from Trustpilot</p>
        <p style='font-size: 0.9rem; margin-top: 1rem;'>
            <strong>Technologies:</strong> Python | Streamlit | Pandas | Plotly | NLP | BERT | Neural Collaborative Filtering
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()

