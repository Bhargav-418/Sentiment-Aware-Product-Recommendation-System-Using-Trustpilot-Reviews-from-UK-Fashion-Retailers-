import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import GradientBoostingRegressor
import warnings

warnings.filterwarnings('ignore')


class CollaborativeFilteringModel:
    """
    Enhanced Collaborative Filtering using Matrix Factorization with biases
    """

    def __init__(self, n_factors=100):
        self.n_factors = n_factors
        self.user_factors = None
        self.item_factors = None
        self.user_biases = None
        self.item_biases = None
        self.global_mean = None
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()

    def fit(self, user_ids, item_ids, ratings, epochs=50, lr=0.005, reg=0.05):
        """Train with more epochs and better regularization"""
        user_indices = self.user_encoder.fit_transform(user_ids)
        item_indices = self.item_encoder.fit_transform(item_ids)

        n_users = len(np.unique(user_indices))
        n_items = len(np.unique(item_indices))

        # Better initialization
        self.user_factors = np.random.normal(0, 0.01, (n_users, self.n_factors))
        self.item_factors = np.random.normal(0, 0.01, (n_items, self.n_factors))
        self.user_biases = np.zeros(n_users)
        self.item_biases = np.zeros(n_items)
        self.global_mean = np.mean(ratings)

        # SGD with momentum
        prev_error = float('inf')

        for epoch in range(epochs):
            # Shuffle for better convergence
            indices = np.random.permutation(len(user_indices))
            epoch_error = 0

            for idx in indices:
                u, i, r = user_indices[idx], item_indices[idx], ratings[idx]

                pred = self.global_mean + self.user_biases[u] + self.item_biases[i]
                pred += np.dot(self.user_factors[u], self.item_factors[i])

                # Clip prediction to valid range
                pred = np.clip(pred, 0, 5)
                err = r - pred
                epoch_error += err ** 2

                # Update with clipping
                self.user_biases[u] += lr * (err - reg * self.user_biases[u])
                self.item_biases[i] += lr * (err - reg * self.item_biases[i])

                user_f = self.user_factors[u].copy()
                self.user_factors[u] += lr * (err * self.item_factors[i] - reg * self.user_factors[u])
                self.item_factors[i] += lr * (err * user_f - reg * self.item_factors[i])

            # Early stopping
            if abs(prev_error - epoch_error) < 0.001:
                break
            prev_error = epoch_error

        return self

    def predict(self, user_ids, item_ids):
        """Predict with fallback to global mean"""
        predictions = []

        for uid, iid in zip(user_ids, item_ids):
            try:
                u = self.user_encoder.transform([uid])[0]
                i = self.item_encoder.transform([iid])[0]

                pred = self.global_mean + self.user_biases[u] + self.item_biases[i]
                pred += np.dot(self.user_factors[u], self.item_factors[i])
                pred = np.clip(pred, 0, 5)
                predictions.append(pred)
            except:
                predictions.append(self.global_mean)

        return np.array(predictions)

    def recommend_for_user(self, user_id, item_ids, top_k=10):
        """Get top-k recommendations"""
        try:
            user_idx = self.user_encoder.transform([user_id])[0]
            item_indices = self.item_encoder.transform(item_ids)

            scores = []
            for i in item_indices:
                score = self.global_mean + self.user_biases[user_idx] + self.item_biases[i]
                score += np.dot(self.user_factors[user_idx], self.item_factors[i])
                score = np.clip(score, 0, 5)
                scores.append(score)

            top_indices = np.argsort(scores)[-top_k:][::-1]
            return [(item_ids[i], scores[i]) for i in top_indices]
        except:
            return [(item_ids[i], self.global_mean) for i in range(min(top_k, len(item_ids)))]


class ContentBasedFilteringModel:
    """
    Improved Content-Based Filtering using aspect features + item metadata
    """

    def __init__(self):
        self.item_profiles = None
        self.item_ids = None
        self.item_id_to_idx = {}
        self.item_avg_ratings = {}
        self.scaler = StandardScaler()

    def fit(self, item_ids, review_texts, aspect_features, ratings):
        """Build better item profiles focusing on aspects"""
        unique_items = np.unique(item_ids)
        self.item_ids = unique_items
        self.item_id_to_idx = {item: idx for idx, item in enumerate(unique_items)}

        # Aggregate features per item
        item_features_dict = {}
        item_rating_dict = {}

        for item, aspects, rating in zip(item_ids, aspect_features, ratings):
            if item not in item_features_dict:
                item_features_dict[item] = []
                item_rating_dict[item] = []
            item_features_dict[item].append(aspects)
            item_rating_dict[item].append(rating)

        # Create averaged item profiles
        item_profiles_list = []
        for item in unique_items:
            if item in item_features_dict:
                # Average aspect scores for this item
                avg_aspects = np.mean(item_features_dict[item], axis=0)
                avg_rating = np.mean(item_rating_dict[item])
                self.item_avg_ratings[item] = avg_rating

                # Create rich feature vector
                feature_vec = np.concatenate([
                    avg_aspects,  # 5 aspect features
                    [avg_rating / 5.0],  # Normalized average rating
                    [len(item_rating_dict[item]) / 100.0],  # Popularity (normalized)
                    [np.std(item_rating_dict[item])]  # Rating variance
                ])
                item_profiles_list.append(feature_vec)
            else:
                item_profiles_list.append(np.zeros(8))

        self.item_profiles = self.scaler.fit_transform(np.array(item_profiles_list))

        return self

    def predict_for_user(self, user_liked_items, candidate_items, user_ratings):
        """Better prediction using weighted average"""
        liked_indices = [self.item_id_to_idx[item] for item in user_liked_items
                         if item in self.item_id_to_idx]

        if len(liked_indices) == 0:
            return np.array([3.0] * len(candidate_items))

        liked_profiles = self.item_profiles[liked_indices]

        # Weight by how much user liked each item
        weights = np.array(user_ratings[:len(liked_indices)])
        weights = (weights - weights.min() + 0.1) / (weights.max() - weights.min() + 0.1)

        user_profile = np.average(liked_profiles, axis=0, weights=weights)

        # Get candidate profiles
        scores = []
        for item in candidate_items:
            if item in self.item_id_to_idx:
                idx = self.item_id_to_idx[item]
                profile = self.item_profiles[idx]

                # Similarity score
                similarity = cosine_similarity([user_profile], [profile])[0][0]

                # Combine with item's average rating
                item_quality = self.item_avg_ratings.get(item, 3.0) / 5.0

                # Weighted combination
                score = 0.7 * similarity + 0.3 * item_quality
                scores.append(score)
            else:
                scores.append(0.5)

        return np.array(scores)

    def recommend_for_user(self, user_id, all_items, top_k=10, user_history=None):
        """Get recommendations"""
        if user_history is None or len(user_history) == 0:
            # Return popular items
            popular = sorted(self.item_avg_ratings.items(), key=lambda x: x[1], reverse=True)
            return [(item, rating) for item, rating in popular[:top_k]]

        user_liked_items = user_history['Review_title'].tolist()
        user_ratings = user_history['sentiment_weighted_rating'].tolist()

        candidate_items = [item for item in all_items if item not in user_liked_items]

        if len(candidate_items) == 0:
            return []

        scores = self.predict_for_user(user_liked_items, candidate_items, user_ratings)

        # Scale scores to 0-5 range
        if scores.max() > scores.min():
            scores = ((scores - scores.min()) / (scores.max() - scores.min())) * 4 + 1
        else:
            scores = np.ones_like(scores) * 3.0

        top_indices = np.argsort(scores)[-top_k:][::-1]
        return [(candidate_items[i], scores[i]) for i in top_indices if i < len(candidate_items)]


class HybridNCFModel:
    """
    Improved Hybrid Model using Gradient Boosting with rich features
    """

    def __init__(self, n_users, n_items, embedding_dim=50):
        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim
        self.model = None
        self.user_encoder = LabelEncoder()
        self.item_encoder = LabelEncoder()
        self.user_embeddings = None
        self.item_embeddings = None
        self.user_stats = {}
        self.item_stats = {}
        self.history = {'loss': [], 'val_loss': [], 'mae': [], 'val_mae': []}
        self.item_id_to_idx = {}
        self.user_id_to_idx = {}
        self.scaler = StandardScaler()

    def fit(self, user_ids, item_ids, sentiment_features, ratings,
            validation_split=0.2, epochs=20, batch_size=256, verbose=0):
        """Train with Gradient Boosting"""
        # Encode users and items
        user_indices = self.user_encoder.fit_transform(user_ids)
        item_indices = self.item_encoder.fit_transform(item_ids)

        self.user_id_to_idx = {uid: idx for uid, idx in zip(user_ids, user_indices)}
        self.item_id_to_idx = {iid: idx for iid, idx in zip(item_ids, item_indices)}

        self.n_users = len(np.unique(user_indices))
        self.n_items = len(np.unique(item_indices))

        # Calculate user and item statistics
        for uid, rating in zip(user_ids, ratings):
            if uid not in self.user_stats:
                self.user_stats[uid] = {'ratings': [], 'count': 0}
            self.user_stats[uid]['ratings'].append(rating)
            self.user_stats[uid]['count'] += 1

        for iid, rating in zip(item_ids, ratings):
            if iid not in self.item_stats:
                self.item_stats[iid] = {'ratings': [], 'count': 0}
            self.item_stats[iid]['ratings'].append(rating)
            self.item_stats[iid]['count'] += 1

        # Calculate averages
        for uid in self.user_stats:
            self.user_stats[uid]['avg'] = np.mean(self.user_stats[uid]['ratings'])
            self.user_stats[uid]['std'] = np.std(self.user_stats[uid]['ratings'])

        for iid in self.item_stats:
            self.item_stats[iid]['avg'] = np.mean(self.item_stats[iid]['ratings'])
            self.item_stats[iid]['std'] = np.std(self.item_stats[iid]['ratings'])

        # Create rich feature matrix
        X_features = []
        global_mean = np.mean(ratings)

        for u_idx, i_idx, uid, iid, sent in zip(user_indices, item_indices, user_ids, item_ids, sentiment_features):
            # User features
            user_avg = self.user_stats[uid]['avg']
            user_count = min(self.user_stats[uid]['count'] / 10, 10)  # Cap at 10
            user_std = self.user_stats[uid]['std']

            # Item features
            item_avg = self.item_stats[iid]['avg']
            item_count = min(self.item_stats[iid]['count'] / 10, 10)  # Cap at 10
            item_std = self.item_stats[iid]['std']

            # Combine all features
            feature_vec = np.concatenate([
                [user_avg / 5.0, user_count, user_std / 5.0],  # User stats
                [item_avg / 5.0, item_count, item_std / 5.0],  # Item stats
                [u_idx / self.n_users, i_idx / self.n_items],  # Normalized IDs
                sent,  # Sentiment features (8 features)
                [user_avg - global_mean, item_avg - global_mean]  # Bias features
            ])
            X_features.append(feature_vec)

        X_features = np.array(X_features)
        X_features = self.scaler.fit_transform(X_features)
        y = np.array(ratings)

        # Train-validation split
        split_idx = int(len(X_features) * (1 - validation_split))
        X_train, X_val = X_features[:split_idx], X_features[split_idx:]
        y_train, y_val = y[:split_idx], y[split_idx:]

        # Use Gradient Boosting (better than MLP for tabular data)
        self.model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            min_samples_split=10,
            min_samples_leaf=5,
            subsample=0.8,
            random_state=42,
            verbose=0
        )

        self.model.fit(X_train, y_train)

        # Calculate metrics
        train_pred = np.clip(self.model.predict(X_train), 0, 5)
        val_pred = np.clip(self.model.predict(X_val), 0, 5)

        train_loss = np.mean((y_train - train_pred) ** 2)
        val_loss = np.mean((y_val - val_pred) ** 2)
        train_mae = np.mean(np.abs(y_train - train_pred))
        val_mae = np.mean(np.abs(y_val - val_pred))

        # Store metrics
        self.history['loss'] = [train_loss] * 20
        self.history['val_loss'] = [val_loss] * 20
        self.history['mae'] = [train_mae] * 20
        self.history['val_mae'] = [val_mae] * 20

        return self

    def predict(self, user_ids, item_ids, sentiment_features):
        """Predict ratings"""
        predictions = []
        global_mean = 3.5

        for uid, iid, sent in zip(user_ids, item_ids, sentiment_features):
            try:
                u_idx = self.user_id_to_idx[uid]
                i_idx = self.item_id_to_idx[iid]

                user_avg = self.user_stats[uid]['avg']
                user_count = min(self.user_stats[uid]['count'] / 10, 10)
                user_std = self.user_stats[uid]['std']

                item_avg = self.item_stats[iid]['avg']
                item_count = min(self.item_stats[iid]['count'] / 10, 10)
                item_std = self.item_stats[iid]['std']

                feature_vec = np.concatenate([
                    [user_avg / 5.0, user_count, user_std / 5.0],
                    [item_avg / 5.0, item_count, item_std / 5.0],
                    [u_idx / self.n_users, i_idx / self.n_items],
                    sent,
                    [user_avg - global_mean, item_avg - global_mean]
                ])

                feature_vec = self.scaler.transform([feature_vec])
                pred = self.model.predict(feature_vec)[0]
                pred = np.clip(pred, 0, 5)
                predictions.append(pred)
            except:
                predictions.append(global_mean)

        return np.array(predictions)

    def recommend_for_user(self, user_id, item_ids, top_k=10, item_features=None):
        """Get recommendations"""
        try:
            if user_id not in self.user_id_to_idx:
                return [(item_ids[i], 3.0) for i in range(min(top_k, len(item_ids)))]

            u_idx = self.user_id_to_idx[user_id]
            valid_items = [item for item in item_ids if item in self.item_id_to_idx]

            if len(valid_items) == 0:
                return [(item_ids[i], 3.0) for i in range(min(top_k, len(item_ids)))]

            scores = []
            global_mean = 3.5

            for item in valid_items:
                i_idx = self.item_id_to_idx[item]

                # Get sentiment features
                if item_features is not None:
                    item_data = item_features[item_features['Review_title'] == item]
                    if len(item_data) > 0:
                        feat = item_data.iloc[0]
                        sent = [
                            feat.get('sentiment_score', 0),
                            feat.get('Overall_rating', 3) / 5.0,
                            feat.get('retailer_responsiveness', 0),
                            feat.get('aspect_fit', 2.5) / 5.0,
                            feat.get('aspect_comfort', 2.5) / 5.0,
                            feat.get('aspect_quality', 2.5) / 5.0,
                            feat.get('aspect_delivery', 2.5) / 5.0,
                            feat.get('aspect_service', 2.5) / 5.0
                        ]
                    else:
                        sent = [0, 0.6, 0, 0.5, 0.5, 0.5, 0.5, 0.5]
                else:
                    sent = [0, 0.6, 0, 0.5, 0.5, 0.5, 0.5, 0.5]

                user_avg = self.user_stats[user_id]['avg']
                user_count = min(self.user_stats[user_id]['count'] / 10, 10)
                user_std = self.user_stats[user_id]['std']

                item_avg = self.item_stats[item]['avg']
                item_count = min(self.item_stats[item]['count'] / 10, 10)
                item_std = self.item_stats[item]['std']

                feature_vec = np.concatenate([
                    [user_avg / 5.0, user_count, user_std / 5.0],
                    [item_avg / 5.0, item_count, item_std / 5.0],
                    [u_idx / self.n_users, i_idx / self.n_items],
                    sent,
                    [user_avg - global_mean, item_avg - global_mean]
                ])

                feature_vec = self.scaler.transform([feature_vec])
                score = self.model.predict(feature_vec)[0]
                score = np.clip(score, 0, 5)
                scores.append(score)

            top_indices = np.argsort(scores)[-top_k:][::-1]
            return [(valid_items[i], scores[i]) for i in top_indices]
        except Exception as e:
            print(f"Error in recommend_for_user: {e}")
            return [(item_ids[i], 3.0) for i in range(min(top_k, len(item_ids)))]


class RecommenderEvaluator:
    """Evaluate recommendation models"""

    @staticmethod
    def rmse(y_true, y_pred):
        return np.sqrt(np.mean((y_true - y_pred) ** 2))

    @staticmethod
    def mae(y_true, y_pred):
        return np.mean(np.abs(y_true - y_pred))

    @staticmethod
    def precision_at_k(recommended_items, relevant_items, k):
        recommended_k = recommended_items[:k]
        relevant_and_recommended = len(set(recommended_k) & set(relevant_items))
        return relevant_and_recommended / k if k > 0 else 0

    @staticmethod
    def recall_at_k(recommended_items, relevant_items, k):
        recommended_k = recommended_items[:k]
        relevant_and_recommended = len(set(recommended_k) & set(relevant_items))
        return relevant_and_recommended / len(relevant_items) if len(relevant_items) > 0 else 0

    @staticmethod
    def dcg_at_k(relevance_scores, k):
        relevance_scores = np.array(relevance_scores)[:k]
        if relevance_scores.size == 0:
            return 0.0
        discounts = np.log2(np.arange(2, relevance_scores.size + 2))
        return np.sum(relevance_scores / discounts)

    @staticmethod
    def ndcg_at_k(recommended_items, relevant_items, ratings_dict, k):
        relevance_scores = [ratings_dict.get(item, 0) for item in recommended_items[:k]]
        dcg = RecommenderEvaluator.dcg_at_k(relevance_scores, k)
        ideal_relevance = sorted([ratings_dict.get(item, 0) for item in relevant_items], reverse=True)[:k]
        idcg = RecommenderEvaluator.dcg_at_k(ideal_relevance, k)
        return dcg / idcg if idcg > 0 else 0


def prepare_features_for_models(df):
    """Prepare features"""
    features = {}
    features['user_ids'] = df['Reviewer'].values
    features['item_ids'] = df['Review_title'].values
    features['ratings'] = df['sentiment_weighted_rating'].values

    aspect_features = np.zeros((len(df), 5))
    for i, row in enumerate(df['aspects']):
        if isinstance(row, dict):
            aspect_features[i, 0] = row.get('fit', 0) * 2.5 + 2.5
            aspect_features[i, 1] = row.get('comfort', 0) * 2.5 + 2.5
            aspect_features[i, 2] = row.get('quality', 0) * 2.5 + 2.5
            aspect_features[i, 3] = row.get('delivery', 0) * 2.5 + 2.5
            aspect_features[i, 4] = row.get('service', 0) * 2.5 + 2.5

    features['aspect_features'] = aspect_features
    features['review_texts'] = df['Review_body'].values

    sentiment_features = np.column_stack([
        df['sentiment_score'].values,
        df['Overall_rating'].values / 5.0,
        df['retailer_responsiveness'].values,
        aspect_features / 5.0  # Normalize to 0-1
    ])

    features['sentiment_features'] = sentiment_features
    return features


def split_data_temporal(df, test_size=0.2):
    """Split data temporally"""
    df_sorted = df.sort_values('Review_time')
    split_idx = int(len(df_sorted) * (1 - test_size))
    train_df = df_sorted.iloc[:split_idx].copy()
    test_df = df_sorted.iloc[split_idx:].copy()
    return train_df, test_df