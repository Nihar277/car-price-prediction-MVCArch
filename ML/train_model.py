# car_recommendation_model_fixed.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import json
from typing import List, Dict

class CarRecommendationSystem:
    def __init__(self):
        # scaler for numeric features
        self.scaler = StandardScaler()
        # ordinal encoder for categorical features (handles unknowns)
        self.cat_encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
        # feature weights (you can tune these)
        self.feature_weights = {
            'price_match': 0.35,
            'user_similarity': 0.35,
            'feature_score': 0.15,
            'value_score': 0.10,
            'bonus': 0.05
        }
        self.feature_columns = None
        self.categorical_features = ['Fuel_Type', 'Transmission', 'Body_Type', 'Brand']
        self.fitted = False

    # ---------- Preprocessing helpers ----------
    @staticmethod
    def _to_yesno_binary(series):
        """Convert various Yes/No-like values to 1/0."""
        return series.fillna('No').astype(str).str.strip().str.lower().map(
            {'yes': 1, 'y': 1, 'true': 1, '1': 1, 'no': 0, 'n': 0, 'false': 0, '0': 0}
        ).fillna(0).astype(int)

    def prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prepare and clean the dataset (returns copy)."""
        data = df.copy()

        # Normalize column names (strip)
        data.columns = [c.strip() for c in data.columns]

        # Ensure numeric columns
        for col in ['Mileage_Kmpl', 'Engine_CC', 'Price_INR', 'Year', 'Seating_Capacity', 'Fuel_Tank_Ltr', 'Airbags']:
            if col in data.columns:
                data[col] = pd.to_numeric(data[col], errors='coerce')

        # Fill numeric missing values with sensible stats
        if 'Mileage_Kmpl' in data.columns:
            data['Mileage_Kmpl'].fillna(data['Mileage_Kmpl'].median(), inplace=True)
        if 'Engine_CC' in data.columns:
            data['Engine_CC'].fillna(data['Engine_CC'].median(), inplace=True)
        if 'Seating_Capacity' in data.columns:
            data['Seating_Capacity'].fillna(data['Seating_Capacity'].median(), inplace=True)
        if 'Airbags' in data.columns:
            # some rows may have 0 or NaN; fill with 0
            data['Airbags'].fillna(0, inplace=True)
            data['Airbags'] = data['Airbags'].astype(int)

        # Standardize Yes/No feature columns to 1/0
        bool_cols = []
        for col in ['ABS', 'Sunroof', 'Touchscreen', 'Rear_Camera', 'Parking_Sensors', 'Alloy_Wheels', 'Music_System']:
            if col in data.columns:
                bool_cols.append(col)
                data[col + '_bin'] = self._to_yesno_binary(data[col])
        # Keep list for later reference
        self._bool_cols_bin = [c + '_bin' for c in bool_cols]

        # Compute feature_score as weighted sum (airbags more important)
        # weights are configurable — adjust as needed
        # feature vector uses Airbags + binaries
        fs = np.zeros(len(data), dtype=float)
        if 'Airbags' in data.columns:
            fs += data['Airbags'].fillna(0).astype(int) * 2  # airbags weight 2
        for bcol in self._bool_cols_bin:
            fs += data[bcol].fillna(0).astype(int) * 1

        # Put into dataframe
        data['feature_score_raw'] = fs
        # Min-max normalize feature score to [0,1] (avoid divide by zero)
        min_fs = data['feature_score_raw'].min()
        max_fs = data['feature_score_raw'].max()
        if pd.isna(min_fs) or pd.isna(max_fs) or max_fs == min_fs:
            data['feature_score'] = 0.0
        else:
            data['feature_score'] = (data['feature_score_raw'] - min_fs) / (max_fs - min_fs)

        # Price normalization for value score
        price_min = data['Price_INR'].min()
        price_max = data['Price_INR'].max()
        if pd.isna(price_min) or pd.isna(price_max) or price_max == price_min:
            data['price_norm'] = 0.5
        else:
            data['price_norm'] = (data['Price_INR'] - price_min) / (price_max - price_min)

        # Safer value_score: higher if feature_score high and price_norm low
        data['value_score'] = data['feature_score'] * (1 - data['price_norm'])

        # Keep only needed columns for recommendation pipeline (but keep original for output)
        # We'll build the feature matrix later including encodings
        self.raw_columns = data.columns.tolist()
        return data

    def encode_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Fit/transform categorical features using OrdinalEncoder (handles unknowns)."""
        # Fill missing with string 'missing' to avoid NaN issues for encoder
        cat_df = data[self.categorical_features].fillna('missing').astype(str)

        # Fit encoder if not fitted
        if not self.fitted:
            self.cat_encoder.fit(cat_df.values)
        encoded = self.cat_encoder.transform(cat_df.values)
        # create encoded column names
        for i, col in enumerate(self.categorical_features):
            data[f'{col}_encoded'] = encoded[:, i].astype(float)
        return data

    def create_feature_matrix(self, data: pd.DataFrame) -> np.ndarray:
        """Create and scale the numeric feature matrix used for similarity."""
        # Define columns used in similarity vector
        feature_columns = [
            'Price_INR', 'Engine_CC', 'Mileage_Kmpl', 'Year',
            'Seating_Capacity', 'feature_score', 'value_score'
        ]
        # add encoded categorical columns
        for c in self.categorical_features:
            feature_columns.append(f'{c}_encoded')

        # Save columns for constructing user vectors later
        self.feature_columns = feature_columns

        # Fill any remaining NaNs with zeros
        feature_matrix = data[feature_columns].fillna(0).values.astype(float)

        # Fit scaler on whole dataset
        self.scaler.fit(feature_matrix)
        feature_matrix_scaled = self.scaler.transform(feature_matrix)

        return feature_matrix_scaled

    # ---------- Scoring helpers ----------
    def calculate_price_match_score(self, car_price: float, budget: float, tolerance: float = 0.15) -> float:
        """Return price match score in [0,1]."""
        if budget <= 0 or pd.isna(budget) or pd.isna(car_price):
            return 0.0
        # If within budget, near budget is slightly preferred
        if car_price <= budget:
            # closeness to budget: 1 for car_price == budget, slightly less if much lower
            return 0.9 + 0.1 * (car_price / budget)  # ranges roughly 0.9..1.0 (encourages closer to budget)
        else:
            over = (car_price - budget) / budget
            if over <= tolerance:
                # small penalty for small overages
                return max(0.0, 0.9 - (over / tolerance) * 0.9)
            else:
                return 0.0

    # ---------- Train / Save / Load ----------
    def train(self, csv_path: str):
        """Train the recommendation system on CSV data path."""
        df = pd.read_csv(csv_path)
        self.data = self.prepare_data(df)
        self.data = self.encode_features(self.data)
        self.feature_matrix = self.create_feature_matrix(self.data)
        # Precompute similarity matrix among cars (may be useful)
        self.similarity_matrix = cosine_similarity(self.feature_matrix)
        self.fitted = True

        print(f"Model trained on {len(self.data)} cars")
        print(f"Unique brands: {self.data['Brand'].nunique() if 'Brand' in self.data.columns else 'N/A'}")
        if 'Price_INR' in self.data.columns:
            print(f"Price range: ₹{int(self.data['Price_INR'].min()):,} - ₹{int(self.data['Price_INR'].max()):,}")

        return self

    def save_model(self, path='car_recommendation_model_fixed.pkl'):
        """Save the necessary objects for inference."""
        model_data = {
            'data': self.data,
            'feature_matrix': self.feature_matrix,
            'similarity_matrix': self.similarity_matrix,
            'scaler': self.scaler,
            'cat_encoder': self.cat_encoder,
            'feature_weights': self.feature_weights,
            'feature_columns': self.feature_columns,
            'bool_cols_bin': self._bool_cols_bin
        }
        with open(path, 'wb') as f:
            pickle.dump(model_data, f)
        print(f"Model saved to {path}")

    def load_model(self, path='car_recommendation_model_fixed.pkl'):
        """Load model for inference."""
        with open(path, 'rb') as f:
            model_data = pickle.load(f)
        self.data = model_data['data']
        self.feature_matrix = model_data['feature_matrix']
        self.similarity_matrix = model_data['similarity_matrix']
        self.scaler = model_data['scaler']
        self.cat_encoder = model_data['cat_encoder']
        self.feature_weights = model_data['feature_weights']
        self.feature_columns = model_data['feature_columns']
        self._bool_cols_bin = model_data.get('bool_cols_bin', [])
        self.fitted = True
        print(f"Model loaded from {path}")
        return self

    # ---------- Recommendation ----------
    def _build_user_vector(self, requirements: Dict) -> np.ndarray:
        """Create the scaled feature vector for the user's requirements."""
        if not self.fitted:
            raise RuntimeError("Model not trained/loaded. Call train() or load_model().")

        # Build raw dict for every feature column
        raw = {}
        # numeric features
        raw['Price_INR'] = float(requirements.get('budget', 0))
        raw['Engine_CC'] = float(requirements.get('engine_cc', 0))
        raw['Mileage_Kmpl'] = float(requirements.get('min_mileage', self.data['Mileage_Kmpl'].median() if 'Mileage_Kmpl' in self.data else 0))
        raw['Year'] = float(requirements.get('year', self.data['Year'].min() if 'Year' in self.data else 0))
        raw['Seating_Capacity'] = float(requirements.get('seating_capacity', 5))

        # feature_score and value_score: we don't know exact car's features; approximate:
        # if required_features provided, compute approximate feature_score_raw using known weights
        approx_fs = 0.0
        approx_airbags = float(requirements.get('approx_airbags', 2))
        approx_fs += approx_airbags * 2
        for feature in ['Sunroof', 'Touchscreen', 'Rear_Camera', 'Parking_Sensors', 'Alloy_Wheels', 'Music_System', 'ABS']:
            if feature in requirements.get('required_features', []):
                approx_fs += 1
        # Convert approx_fs to normalized roughly using dataset's raw min/max if available
        if 'feature_score_raw' in self.data.columns:
            min_fs = self.data['feature_score_raw'].min()
            max_fs = self.data['feature_score_raw'].max()
            if pd.isna(min_fs) or pd.isna(max_fs) or max_fs == min_fs:
                raw['feature_score'] = 0.0
            else:
                raw['feature_score'] = (approx_fs - min_fs) / (max_fs - min_fs)
                raw['feature_score'] = float(np.clip(raw['feature_score'], 0.0, 1.0))
        else:
            raw['feature_score'] = float(np.clip(approx_fs / 10.0, 0.0, 1.0))

        # value_score approximated: high feature_score + lower budget -> higher
        # map budget into price_norm using dataset min/max
        if 'Price_INR' in self.data.columns:
            pmin = self.data['Price_INR'].min()
            pmax = self.data['Price_INR'].max()
            if pd.isna(pmin) or pd.isna(pmax) or pmax == pmin:
                price_norm = 0.5
            else:
                price_norm = (raw['Price_INR'] - pmin) / (pmax - pmin)
                price_norm = float(np.clip(price_norm, 0.0, 1.0))
        else:
            price_norm = 0.5
        raw['value_score'] = raw['feature_score'] * (1 - price_norm)

        # categorical encodings (Brand, Fuel_Type, Transmission, Body_Type)
        for c in self.categorical_features:
            val = requirements.get(c.lower(), requirements.get(c, None))
            if val is None:
                # if user didn't provide brand etc., pick 'missing' which we used during training
                val = 'missing'
            raw[f'{c}_encoded'] = None  # placeholder

        # Build DataFrame single-row for encoder
        cat_vals = []
        for c in self.categorical_features:
            # match training transform input shape
            v = requirements.get(c.lower(), requirements.get(c, None))
            if v is None:
                v = 'missing'
            cat_vals.append([str(v)])

        # transform with encoder (handles unknowns -> -1)
        encoded = self.cat_encoder.transform(pd.DataFrame({c: [requirements.get(c.lower(), requirements.get(c, 'missing'))] for c in self.categorical_features}).values)
        for i, c in enumerate(self.categorical_features):
            raw[f'{c}_encoded'] = float(encoded[0, i])

        # Build array in same order as self.feature_columns
        vec = [raw.get(col, 0.0) for col in self.feature_columns]
        # scale
        vec_scaled = self.scaler.transform([vec])[0]
        return vec_scaled

    def recommend(self, user_requirements: Dict, top_n: int = 3):
        """Return top N recommendations based on requirements dict."""
        if not self.fitted:
            raise RuntimeError("Model not trained/loaded. Call train() or load_model().")

        # Make a copy for filtering
        filtered = self.data.copy()

        # Basic required filters (case-insensitive where appropriate)
        # Year filter
        if 'year' in user_requirements:
            filtered = filtered[filtered['Year'] >= int(user_requirements['year'])]

        # Fuel type filter
        if 'fuel_type' in user_requirements:
            ft = str(user_requirements['fuel_type']).strip().lower()
            filtered = filtered[filtered['Fuel_Type'].astype(str).str.lower() == ft]

        # Transmission filter
        if 'transmission' in user_requirements:
            tr = str(user_requirements['transmission']).strip().lower()
            filtered = filtered[filtered['Transmission'].astype(str).str.lower() == tr]

        # Body type filter
        if 'body_type' in user_requirements:
            bt = str(user_requirements['body_type']).strip().lower()
            filtered = filtered[filtered['Body_Type'].astype(str).str.lower() == bt]

        # Engine CC tolerance
        if 'engine_cc' in user_requirements:
            target_cc = float(user_requirements['engine_cc'])
            tol = float(user_requirements.get('cc_tolerance', 0.20))
            filtered = filtered[
                (filtered['Engine_CC'] >= target_cc * (1 - tol)) &
                (filtered['Engine_CC'] <= target_cc * (1 + tol))
            ]

        # Budget filter (allow small overage)
        budget = float(user_requirements.get('budget', 0))
        if budget > 0:
            filtered = filtered[filtered['Price_INR'] <= budget * 1.15]

        # Optional seating and mileage
        if 'seating_capacity' in user_requirements:
            filtered = filtered[filtered['Seating_Capacity'] >= int(user_requirements['seating_capacity'])]
        if 'min_mileage' in user_requirements:
            filtered = filtered[filtered['Mileage_Kmpl'] >= float(user_requirements['min_mileage'])]

        if filtered.empty:
            # if strict filters produce no results, try relaxing budget and cc tolerance once
            relaxed = self.data.copy()
            if 'fuel_type' in user_requirements:
                ft = str(user_requirements['fuel_type']).strip().lower()
                relaxed = relaxed[relaxed['Fuel_Type'].astype(str).str.lower() == ft]
            if 'transmission' in user_requirements:
                tr = str(user_requirements['transmission']).strip().lower()
                relaxed = relaxed[relaxed['Transmission'].astype(str).str.lower() == tr]
            if 'body_type' in user_requirements:
                bt = str(user_requirements['body_type']).strip().lower()
                relaxed = relaxed[relaxed['Body_Type'].astype(str).str.lower() == bt]
            # relax budget to 25% and CC tolerance to 30%
            if budget > 0:
                relaxed = relaxed[relaxed['Price_INR'] <= budget * 1.25]
            if 'engine_cc' in user_requirements:
                target_cc = float(user_requirements['engine_cc'])
                relaxed = relaxed[
                    (relaxed['Engine_CC'] >= target_cc * 0.7) &
                    (relaxed['Engine_CC'] <= target_cc * 1.3)
                ]
            filtered = relaxed
            if filtered.empty:
                return {'success': False, 'message': 'No cars found even after relaxing filters. Try changing requirements.', 'recommendations': []}

        # Build user vector and compute similarity to all cars
        user_vec = self._build_user_vector(user_requirements)
        sim_all = cosine_similarity([user_vec], self.feature_matrix)[0]

        # Restrict sim scores to filtered indices
        filtered_indices = filtered.index.to_list()
        recommendations_list = []
        for idx in filtered_indices:
            car = self.data.loc[idx]
            sim_score = float(sim_all[idx])  # user-to-car similarity (scaled features)
            price_score = self.calculate_price_match_score(float(car['Price_INR']) if not pd.isna(car['Price_INR']) else 0.0, budget if budget > 0 else car['Price_INR'])
            feat_score = float(car.get('feature_score', 0.0))
            val_score = float(car.get('value_score', 0.0))

            # Compose final score (weighted)
            total = 0.0
            total += price_score * self.feature_weights['price_match']
            total += sim_score * self.feature_weights['user_similarity']
            total += feat_score * self.feature_weights['feature_score']
            total += val_score * self.feature_weights['value_score']

            # small bonuses
            bonus = 0.0
            if car['Mileage_Kmpl'] > self.data['Mileage_Kmpl'].median():
                bonus += 0.02
            if car['Year'] >= user_requirements.get('year', 0) + 1:
                bonus += 0.01 * (int(car['Year']) - int(user_requirements.get('year', 0)))
            total += bonus * self.feature_weights.get('bonus', 0.05)

            recommendations_list.append({
                'index': int(idx),
                'total_score': float(total),
                'sim_score': float(sim_score),
                'price_score': float(price_score),
                'feature_score': float(feat_score),
                'value_score': float(val_score)
            })

        # Sort and pick top_n
        recommendations_list.sort(key=lambda x: x['total_score'], reverse=True)
        top = recommendations_list[:top_n]

        # Build output
        out = []
        for item in top:
            idx = item['index']
            car = self.data.loc[idx]
            out.append({
                'brand': car.get('Brand', ''),
                'model': car.get('Model', ''),
                'year': int(car.get('Year', 0)) if not pd.isna(car.get('Year', np.nan)) else None,
                'price': int(car.get('Price_INR', 0)) if not pd.isna(car.get('Price_INR', np.nan)) else None,
                'fuel_type': car.get('Fuel_Type', ''),
                'transmission': car.get('Transmission', ''),
                'body_type': car.get('Body_Type', ''),
                'engine_cc': int(car.get('Engine_CC', 0)) if not pd.isna(car.get('Engine_CC', np.nan)) else None,
                'mileage': float(car.get('Mileage_Kmpl', 0)),
                'seating_capacity': int(car.get('Seating_Capacity', 0)) if not pd.isna(car.get('Seating_Capacity', np.nan)) else None,
                'feature_score': float(car.get('feature_score', 0)),
                'value_score': float(car.get('value_score', 0)),
                'sim_score': round(item['sim_score'], 4),
                'price_score': round(item['price_score'], 4),
                'total_score': round(item['total_score'], 4)
            })

        return {'success': True, 'total_matches': len(filtered), 'recommendations': out}

# ---------------- Example usage ----------------
if __name__ == "__main__":
    recommender = CarRecommendationSystem()
    recommender.train('car_dataset.csv')  # path to your CSV

    # Save model
    recommender.save_model('car_recommendation_model_fixed.pkl')

    # Test recommendation
    test_requirements = {
        'year': 2022,
        'fuel_type': 'Petrol',
        'budget': 1500000,
        'engine_cc': 1200,
        'transmission': 'Automatic',
        'body_type': 'SUV',
        'min_mileage': 15.0,
        'required_features': ['Touchscreen', 'Rear_Camera']
    }

    results = recommender.recommend(test_requirements)
    print(json.dumps(results, indent=2))
