import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from catboost import CatBoostClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    precision_recall_curve,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

import warnings
warnings.filterwarnings("ignore")

# ============================================================
# 2. Global Configuration
# ============================================================


class FraudDetectionPipeline:
    def __init__(self):
        self.random_state = 42
        self.test_size = 0.3
        # Set global options
        pd.set_option("display.max_columns", 150)
        pd.set_option("display.max_rows", 150)
        np.random.seed(self.random_state)

        # Initialize all attributes to None
        self._reset_all_attributes()

    def _reset_all_attributes(self):
            """
            Reset ALL instance attributes to None/empty.
            This ensures no data from previous runs corrupts new runs.
            """
            # Data attributes
            self.train_path = None
            self.test_path = None
            self.train_df = None
            self.test_df = None
            self.X_train = None
            self.y_train = None
            self.X_test = None
            self.y_test = None
            
            # Feature attributes
            self.numeric_features = None
            self.categorical_features = None
            
            # Preprocessor attributes
            self.preprocessor_ohe = None
            self.preprocessor_tree = None
            
            # Model attributes - CLEAR EVERYTHING
            self.models = {}  # Empty dict
            self.metrics = {}  # Empty dict
            self.best_model = None
            self.best_model_name = None
            self.best_threshold = None
            self.y_proba = None

    def _print_separator(self, title, char="=", length=90):
        """Print a formatted separator with title."""
        print("\n" + char * length)
        print(title)
        print(char * length)

    def load_data(self, filepath):
        self.train_path = filepath
        full_df = pd.read_csv(self.train_path)

        if "trans_date_trans_time" in full_df.columns:
            # add original index position
            full_df["original_pos"] = np.arange(len(full_df))

            # sort
            sorted_df = full_df.sort_values(
                ["trans_date_trans_time", "original_pos"],  # This prevents reordering ties
                ascending=[True, True]
            )
            # compare new order vs old order
            # changes = np.sum(sorted_df["original_pos"].values != np.arange(len(sorted_df)))

            # print(changes)

            self.train_df, self.test_df = train_test_split(
                sorted_df,
                test_size=self.test_size,
                shuffle=False
            )
            # print("=== TRAIN HEAD ===")
            # print(self.train_df[['trans_date_trans_time', 'amt', 'category', 'is_fraud', 'original_pos']].head(10))
            
            # print("\n=== TEST HEAD ===")
            # print(self.test_df[['trans_date_trans_time', 'amt', 'category', 'is_fraud', 'original_pos']].head(10))
            # print(f"✅ Train: {self.train_df.shape[0]:,} | Test: {self.test_df.shape[0]:,}")
    
            return self.train_df, self.test_df
        
    def load_data_from_dataframe(self, df):
        """
        Load data directly from a DataFrame.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with all data (will be split into train/test)
        """
        print(f"📊 Loading data from DataFrame with {len(df):,} rows")
        
        # Create a copy to avoid modifying the original
        full_df = df.copy()
        
        # Check if time column exists for sorting
        if "trans_date_trans_time" in full_df.columns:
            # add original index position to track order
            full_df["original_pos"] = np.arange(len(full_df))
            
            # sort by time (and original position for ties)
            sorted_df = full_df.sort_values(
                ["trans_date_trans_time", "original_pos"],
                ascending=[True, True]
            )
            
            # Split without shuffling (respects time order)
            self.train_df, self.test_df = train_test_split(
                sorted_df,
                test_size=self.test_size,
                shuffle=False
            )
        else:
            # No time column - just split without shuffling
            self.train_df, self.test_df = train_test_split(
                full_df,
                test_size=self.test_size,
                shuffle=False
            )
        
        print(f"✅ Train set: {self.train_df.shape[0]:,} rows")
        print(f"✅ Test set: {self.test_df.shape[0]:,} rows")
        
        return self.train_df, self.test_df

    def explore_data(self):
        """
        Perform EDA on the loaded data.
        """
        self._print_separator("2. EXPLORATORY DATA ANALYSIS")
        
        # Dataset overview
        print("\n📊 Train columns:")
        print(self.train_df.columns.tolist())
        
        # Target distribution
        target_summary = pd.DataFrame({
            "count": self.train_df["is_fraud"].value_counts().sort_index(),
            "percentage": self.train_df["is_fraud"].value_counts(normalize=True).sort_index() * 100
        })
        target_summary.index = ["Not Fraud", "Fraud"]
        print("\n🎯 Target Distribution:")
        print(target_summary)
        
        # Fraud percentage
        fraud_percentage = self.train_df["is_fraud"].mean() * 100
        print(f"\n⚠️  Fraud percentage: {fraud_percentage:.4f}%")
        
        # Plot class distribution
        plt.figure(figsize=(6, 4))
        self.train_df["is_fraud"].value_counts().sort_index().plot(kind="bar")
        plt.title("Class Distribution")
        plt.xlabel("Class: 0 = Not Fraud, 1 = Fraud")
        plt.ylabel("Number of Transactions")
        plt.xticks(rotation=0)
        # plt.show()
        
        # Transaction amount analysis
        plt.figure(figsize=(8, 4))
        self.train_df["amt"].hist(bins=100)
        plt.title("Transaction Amount Distribution")
        plt.xlabel("Amount")
        plt.ylabel("Frequency")
        # plt.show()
        
        # Fraud rate by category
        category_fraud_rate = self.train_df.groupby("category")["is_fraud"].agg(
            ["count", "mean"]
        ).sort_values("mean", ascending=False)
        category_fraud_rate["fraud_rate_percentage"] = category_fraud_rate["mean"] * 100
        print("\n📈 Fraud Rate by Category:")
        print(category_fraud_rate)
        
        plt.figure(figsize=(10, 5))
        category_fraud_rate["fraud_rate_percentage"].sort_values().plot(kind="barh")
        plt.title("Fraud Rate by Transaction Category")
        plt.xlabel("Fraud Rate (%)")
        plt.ylabel("Category")
        # plt.show()
        
        return target_summary, category_fraud_rate
    
    def haversine_distance(self, lat1, lon1, lat2, lon2):
        """
        Calculate distance between customer location and merchant location.

        Why?
        Fraud transactions may happen at unusual merchant locations.
        Distance can help the model detect suspicious behavior.
        """
        lat1 = np.radians(lat1)
        lon1 = np.radians(lon1)
        lat2 = np.radians(lat2)
        lon2 = np.radians(lon2)

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = (
            np.sin(dlat / 2) ** 2
            + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        )

        c = 2 * np.arcsin(np.sqrt(a))

        earth_radius_km = 6371

        return earth_radius_km * c


    def feature_engineering(self, df):
        """
        Create fraud-detection features:
        - transaction hour
        - transaction day of week
        - transaction month
        - customer age
        - log amount
        - distance between customer and merchant
        """

        data = df.copy()

        data["trans_date_trans_time"] = pd.to_datetime(data["trans_date_trans_time"])
        data["dob"] = pd.to_datetime(data["dob"])

        data["trans_hour"] = data["trans_date_trans_time"].dt.hour
        data["trans_dayofweek"] = data["trans_date_trans_time"].dt.dayofweek
        data["trans_month"] = data["trans_date_trans_time"].dt.month
        data["trans_day"] = data["trans_date_trans_time"].dt.day

        data["age"] = (
            data["trans_date_trans_time"].dt.year
            - data["dob"].dt.year
        )

        data["amt_log"] = np.log1p(data["amt"])

        data["distance_km"] = self.haversine_distance(
            data["lat"],
            data["long"],
            data["merch_lat"],
            data["merch_long"]
        )

        return data


    def prepare_data(self):
        """Prepare data for modeling by applying feature engineering and splitting."""
        self._print_separator("3. DATA PREPARATION")

        # Feature engineering
        self.train_df = self.feature_engineering(self.train_df)
        self.test_df = self.feature_engineering(self.test_df)
        
        print(f"✅ Train shape after feature engineering: {self.train_df.shape}")
        print(f"✅ Test shape after feature engineering: {self.test_df.shape}")

        # Drop columns
        drop_columns = [
            "Unnamed: 0", "trans_date_trans_time", "cc_num", "first",
            "last", "street", "dob", "trans_num", "unix_time", "original_pos"
        ]

        drop_columns = [col for col in drop_columns if col in self.train_df.columns]

        target = "is_fraud"

        self.X_train = self.train_df.drop(columns=drop_columns + [target])
        self.y_train = self.train_df[target].astype(int)
        
        self.X_test = self.test_df.drop(columns=drop_columns + [target])
        self.y_test = self.test_df[target].astype(int)
        
        print(f"✅ X_train shape: {self.X_train.shape}")
        print(self.X_train.head())
        print(f"✅ X_test shape: {self.X_test.shape}")
        print(self.X_test.head())

        print(f"✅ y_train shape: {self.y_train.shape}")
        print(self.y_train.head())
        print(f"✅ y_test shape: {self.y_test.shape}")
        print(self.y_test.head())

        # Identify numeric and categorical features
        self.numeric_features = self.X_train.select_dtypes(
            include=["int64", "float64", "int32", "float32"]
        ).columns.tolist()
        
        self.categorical_features = self.X_train.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        print("Numeric features:")
        print(self.numeric_features)

        print("\nCategorical features:")
        print(self.categorical_features)

        return self.X_train, self.y_train, self.X_test, self.y_test

    def create_preprocessors(self):
        """Create preprocessing pipelines for different model types."""
        self._print_separator("4. CREATING PREPROCESSORS")

        # For Logistic Regression:
        # - scale numeric features
        # - one-hot encode categorical features

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]
        )

        categorical_transformer_ohe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
            ]
        )

        self.preprocessor_ohe = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer_ohe, self.categorical_features)
            ]
        )


        # For Tree Models:
        # - Random Forest and XGBoost can work with ordinal-encoded categories
        # - This is faster and smaller than one-hot encoding for this dataset

        categorical_transformer_ordinal = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1
                ))
            ]
        )

        self.preprocessor_tree = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, self.numeric_features),
                ("cat", categorical_transformer_ordinal, self.categorical_features)
            ]
        )
        print("✅ Preprocessors created successfully.")

        return self.preprocessor_ohe, self.preprocessor_tree

    def evaluate_model(self, model, X_test, y_test, model_name, threshold=0.5):
        """
        Evaluate the fraud detection model.

        Important:
        Accuracy is not enough because fraud is rare.
        We focus on:
        - Precision
        - Recall
        - F1-score
        - ROC-AUC
        - PR-AUC
        - Confusion Matrix
        """

        y_proba = model.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= threshold).astype(int)

        cm = confusion_matrix(y_test, y_pred)

        metrics = {
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_proba),
            "PR-AUC": average_precision_score(y_test, y_proba),
            "TN": cm[0, 0],
            "FP": cm[0, 1],
            "FN": cm[1, 0],
            "TP": cm[1, 1],
            "Fraud Predictions": y_pred.sum()
        }

        print("=" * 90)
        print(model_name)
        print("=" * 90)

        print(f"Threshold used: {threshold}")
        print("\nPrediction counts:")
        print(pd.Series(y_pred).value_counts().rename(index={0: "Not Fraud", 1: "Fraud"}))

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            y_pred,
            target_names=["Not Fraud", "Fraud"],
            zero_division=0
        ))

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["Not Fraud", "Fraud"]
        )

        disp.plot(values_format="d")
        plt.title(f"Confusion Matrix - {model_name}")
        # plt.show()

        RocCurveDisplay.from_predictions(y_test, y_proba)
        plt.title(f"ROC Curve - {model_name}")
        # plt.show()

        PrecisionRecallDisplay.from_predictions(y_test, y_proba)
        plt.title(f"Precision-Recall Curve - {model_name}")
        # plt.show()

        return metrics

    def train_baseline_model(self):
        """Train a dummy classifier as baseline."""
        self._print_separator("5. TRAINING BASELINE MODEL")

        dummy_model = Pipeline([
            ("preprocessor", self.preprocessor_ohe),
            ("model", DummyClassifier(strategy="most_frequent"))
        ])

                
        dummy_model.fit(self.X_train, self.y_train)
        self.models["dummy"] = dummy_model

        dummy_metrics = self.evaluate_model(
            dummy_model,
            self.X_test,
            self.y_test,
            model_name="Dummy Classifier",
            threshold=0.5
        )
        self.metrics["dummy"] = dummy_metrics
        return dummy_model, dummy_metrics
    
    def train_logistic_regression(self):
        """Train logistic regression with balanced class weights."""
        self._print_separator("6. TRAINING LOGISTIC REGRESSION")
        
        logistic_model = Pipeline([
            ("preprocessor", self.preprocessor_ohe),
            ("model", LogisticRegression(
                max_iter=3000,
                class_weight="balanced",
                random_state=self.random_state,
                n_jobs=-1
            ))
        ])
        
        logistic_model.fit(self.X_train, self.y_train)
        self.models["logistic"] = logistic_model
        
        logistic_metrics = self.evaluate_model(
            logistic_model,
            self.X_test,
            self.y_test,
            model_name="Logistic Regression - Balanced",
            threshold=0.5
        )
        self.metrics["logistic"] = logistic_metrics
        
        return logistic_model, logistic_metrics
    
    def train_random_forest(self):
        """Train random forest with balanced subsample weights."""
        self._print_separator("7. TRAINING RANDOM FOREST")
        
        rf_model = Pipeline([
            ("preprocessor", self.preprocessor_tree),
            ("model", RandomForestClassifier(
                n_estimators=200,
                max_depth=18,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=self.random_state,
                n_jobs=-1
            ))
        ])
        
        rf_model.fit(self.X_train, self.y_train)
        self.models["random_forest"] = rf_model
        
        rf_metrics = self.evaluate_model(
            rf_model,
            self.X_test,
            self.y_test,
            model_name="Random Forest - Balanced",
            threshold=0.5
        )
        self.metrics["random_forest"] = rf_metrics
        
        return rf_model, rf_metrics
    
    def train_xgboost(self):
        """Train XGBoost with scale_pos_weight for imbalance handling."""
        self._print_separator("8. TRAINING XGBOOST")
        
        try:
            from xgboost import XGBClassifier
            
            fraud_count = self.y_train.sum()
            not_fraud_count = len(self.y_train) - fraud_count
            scale_pos_weight = not_fraud_count / fraud_count
            
            print(f"⚖️  scale_pos_weight: {scale_pos_weight:.2f}")
            
            xgb_model = Pipeline([
                ("preprocessor", self.preprocessor_tree),
                ("model", XGBClassifier(
                    n_estimators=400,
                    max_depth=5,
                    learning_rate=0.05,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    scale_pos_weight=scale_pos_weight,
                    objective="binary:logistic",
                    eval_metric="aucpr",
                    random_state=self.random_state,
                    n_jobs=-1
                ))
            ])
            
            xgb_model.fit(self.X_train, self.y_train)
            self.models["xgboost"] = xgb_model
            
            xgb_metrics = self.evaluate_model(
                xgb_model,
                self.X_test,
                self.y_test,
                model_name="XGBoost - Weighted",
                threshold=0.5
            )
            self.metrics["xgboost"] = xgb_metrics
            
            return xgb_model, xgb_metrics
            
        except Exception as e:
            print(f"⚠️  XGBoost not available: {e}")
            return None, None
        
    def train_catboost(self):
        """Train cat boost."""
        self._print_separator("7. CAT BOOST")
        
        # Calculate class weights
        fraud_count = self.y_train.sum()
        not_fraud_count = len(self.y_train) - fraud_count
        scale_pos_weight = not_fraud_count / fraud_count

        print(f"⚖️  Class weight ratio: {scale_pos_weight:.2f}")

        cat_model = Pipeline(
            steps=[
                ("preprocessor", self.preprocessor_tree),
                ("model", CatBoostClassifier(
                    iterations=300,
                    depth=6,
                    learning_rate=0.05,
                    loss_function="Logloss",
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="AUC",
                    verbose=0,
                    random_state=self.random_state
                ))
            ]
        )

        cat_model.fit(self.X_train, self.y_train)
        self.models["catboost"] = cat_model

        cat_metrics = self.evaluate_model(
            cat_model,
            self.X_test,
            self.y_test,
            model_name="CatBoost",
            threshold=0.5
        )
        self.metrics["catboost"] = cat_metrics
        
        return cat_model, cat_metrics
        
    def train_logistic_smote(self):
        """Train logistic regression with SMOTE oversampling."""
        self._print_separator("9. TRAINING SMOTE + LOGISTIC REGRESSION")
        
        try:
            from imblearn.pipeline import Pipeline as ImbPipeline
            from imblearn.over_sampling import SMOTE
            
            smote_model = ImbPipeline([
                ("preprocessor", self.preprocessor_ohe),
                ("smote", SMOTE(random_state=self.random_state)),
                ("model", LogisticRegression(
                    max_iter=3000,
                    random_state=self.random_state,
                    n_jobs=-1
                ))
            ])
            
            smote_model.fit(self.X_train, self.y_train)
            self.models["smote"] = smote_model
            
            smote_metrics = self.evaluate_model(
                smote_model,
                self.X_test,
                self.y_test,
                model_name="Logistic Regression + SMOTE",
                threshold=0.5
            )
            self.metrics["smote"] = smote_metrics
            
            return smote_model, smote_metrics
            
        except Exception as e:
            print(f"⚠️  SMOTE not available: {e}")
            return None, None
    def compare_models_by_pr_auc(self):
        """
        Compare all trained models using PR-AUC and find the best one.
        """
        self._print_separator("MODEL COMPARISON BY PR-AUC")
        
        results = []
        
        # Define model names for display
        model_names = {
            "dummy": "Dummy Classifier",
            "logistic": "Logistic Regression",
            "random_forest": "Random Forest",
            "xgboost": "XGBoost",
            "smote": "SMOTE + Logistic Regression",
            "catboost": "CatBoost"
        }
        
        # Store predictions for PR curves
        model_predictions = {}
        
        # Evaluate each trained model
        for model_key, model in self.models.items():
            if model is None:
                continue
                
            try:
                # Get predictions
                y_proba = model.predict_proba(self.X_test)[:, 1]
                
                # Calculate PR-AUC
                pr_auc = average_precision_score(self.y_test, y_proba)
                
                # Also calculate other metrics for reference
                y_pred = (y_proba >= 0.5).astype(int)
                f1 = f1_score(self.y_test, y_pred, zero_division=0)
                recall = recall_score(self.y_test, y_pred, zero_division=0)
                precision = precision_score(self.y_test, y_pred, zero_division=0)
                
                model_name = model_names.get(model_key, model_key.replace("_", " ").title())
                
                results.append({
                    "model_key": model_key,
                    "model_name": model_name,
                    "pr_auc": pr_auc,
                    "f1_score": f1,
                    "recall": recall,
                    "precision": precision,
                    "y_proba": y_proba  # Store for PR curve
                })
                
                print(f"   {model_name}: PR-AUC = {pr_auc:.4f}")
                
            except Exception as e:
                print(f"   ⚠️  Could not evaluate {model_key}: {e}")
        
        if not results:
            print("⚠️  No models to compare!")
            return None
        
        # Create DataFrame and sort by PR-AUC
        results_df = pd.DataFrame(results)
        results_df = results_df.sort_values("pr_auc", ascending=False)
        
        print("\n📊 Model Comparison (sorted by PR-AUC):")
        print(results_df[["model_name", "pr_auc", "f1_score", "recall", "precision"]].to_string(index=False))
        
        # ============================================================
        # PRECISION-RECALL CURVES ONLY
        # ============================================================
        plt.figure(figsize=(10, 8))
        
        # Professional color palette
        colors = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3', '#ff7f00', '#a65628']
        
        # Plot PR curve for each model
        for i, result in enumerate(results):
            model_name = result["model_name"]
            y_proba = result["y_proba"]
            pr_auc = result["pr_auc"]
            
            precision, recall, _ = precision_recall_curve(self.y_test, y_proba)
            
            color = colors[i % len(colors)]
            plt.plot(recall, precision, 
                    label=f"{model_name} (AUC: {pr_auc:.4f})",
                    color=color,
                    linewidth=2.5)
        
        # Baseline (random classifier)
        plt.plot([0, 1], [0.5, 0.5], 'k--', 
                label='Baseline (Random)', linewidth=1.5, alpha=0.7)
        
        # Highlight best model
        best_model = results_df.iloc[0]["model_name"]
        for result in results:
            if result["model_name"] == best_model:
                precision_best, recall_best, _ = precision_recall_curve(self.y_test, result["y_proba"])
                plt.plot(recall_best, precision_best, 
                        label=f"★ {best_model} (BEST)",
                        color='#2ecc71',
                        linewidth=4,
                        alpha=0.9)
                break
        
        plt.xlabel("Recall", fontsize=13, fontweight='bold')
        plt.ylabel("Precision", fontsize=13, fontweight='bold')
        plt.title("Precision-Recall Curves - Model Comparison", fontsize=14, fontweight='bold')
        plt.legend(loc='lower left', fontsize=11, framealpha=0.9)
        plt.grid(True, alpha=0.2)
        plt.xlim(0, 1.0)
        plt.ylim(0, 1.0)
        plt.tight_layout()
        # plt.show()
        
        # Select best model
        best_result = results_df.iloc[0]
        best_model_key = best_result["model_key"]
        best_model_name = best_result["model_name"]
        
        print(f"\n🏆 BEST MODEL: {best_model_name}")
        print(f"   PR-AUC: {best_result['pr_auc']:.4f}")
        print(f"   F1-Score: {best_result['f1_score']:.4f}")
        print(f"   Recall: {best_result['recall']:.4f}")
        print(f"   Precision: {best_result['precision']:.4f}")
        
        # Store best model info
        self.best_model = self.models[best_model_key]
        self.best_model_name = best_model_name
        self.best_model_key = best_model_key
        
        return results_df, best_result

    def find_best_threshold_for_model(self, model, model_name):
        """
        Find the optimal threshold for ANY model based on F1-score.
        """
        print(f"\n🔍 Finding best threshold for: {model_name}")
        
        y_proba = model.predict_proba(self.X_test)[:, 1]
        
        precision, recall, thresholds = precision_recall_curve(self.y_test, y_proba)
        
        precision_for_thresholds = precision[:-1]
        recall_for_thresholds = recall[:-1]
        
        f1_scores = 2 * precision_for_thresholds * recall_for_thresholds / (
            precision_for_thresholds + recall_for_thresholds + 1e-9
        )

        best_threshold_index = np.argmax(f1_scores)
        best_threshold = thresholds[best_threshold_index]
        
        y_pred_best = (y_proba >= best_threshold).astype(int)
        
        # Calculate confusion matrix at best threshold
        cm = confusion_matrix(self.y_test, y_pred_best)
        
        results = {
            "model_name": model_name,
            "best_threshold": best_threshold,
            "precision": precision_for_thresholds[best_threshold_index],
            "recall": recall_for_thresholds[best_threshold_index],
            "f1_score": f1_scores[best_threshold_index],
            "accuracy": accuracy_score(self.y_test, y_pred_best),
            "roc_auc": roc_auc_score(self.y_test, y_proba),
            "pr_auc": average_precision_score(self.y_test, y_proba),
            "y_proba": y_proba,
            "TN": int(cm[0, 0]),
            "FP": int(cm[0, 1]),
            "FN": int(cm[1, 0]),
            "TP": int(cm[1, 1])
        }
        
        model.best_threshold_ = best_threshold
        model.best_threshold_results_ = results
        
        print(f"   ✅ Best threshold: {best_threshold:.6f}")
        print(f"   Precision: {results['precision']:.4f}")
        print(f"   Recall: {results['recall']:.4f}")
        print(f"   F1-score: {results['f1_score']:.4f}")
        
        return results


    def save_model(self, model_dir, dataset_id=None, dataset_name=None, 
                trained_by=None, threshold_results=None):
        """
        Save the best model and its metadata.
        """
        self._print_separator("SAVING MODEL")
        
        import joblib
        import json
        from datetime import datetime
        from pathlib import Path
        
        model_dir = Path(model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate model ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_id = f"model_{timestamp}"
        
        # Save the model
        model_path = model_dir / "model.joblib"
        joblib.dump(self.best_model, model_path)
        print(f"✅ Model saved to {model_path}")
        
        # ============================================================
        # Convert numpy types to Python native types BEFORE JSON
        # ============================================================
        def convert_to_native(obj):
            """Convert numpy types to Python native types."""
            if obj is None:
                return None
            if isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            if isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, dict):
                return {k: convert_to_native(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            return obj
        
        # Ensure best_threshold is a float
        best_threshold = self.best_threshold
        if best_threshold is not None:
            best_threshold = float(best_threshold)
        else:
            best_threshold = 0.5
        
        # ============================================================
        # Extract confusion matrix from threshold_results
        # ============================================================
        confusion_matrix_data = {}
        if threshold_results:
            confusion_matrix_data = {
                'true_negatives': int(threshold_results.get('TN', 0)),
                'false_positives': int(threshold_results.get('FP', 0)),
                'false_negatives': int(threshold_results.get('FN', 0)),
                'true_positives': int(threshold_results.get('TP', 0))
            }
        
        # Prepare metadata with proper types
        metadata = {
            'model_id': str(model_id),
            'model_name': str(self.best_model_name) if self.best_model_name else 'Unknown',
            'model_type': str(type(self.best_model).__name__) if self.best_model else 'Unknown',
            'dataset_id': int(dataset_id) if dataset_id is not None else None,
            'dataset_name': str(dataset_name) if dataset_name else 'unknown',
            'trained_by': str(trained_by) if trained_by else 'admin',
            'trained_at': datetime.now().isoformat(),
            'model_path': str(model_path),
            'best_threshold': best_threshold,
            'performance': {
                'pr_auc': float(threshold_results['pr_auc']) if threshold_results and threshold_results.get('pr_auc') is not None else None,
                'f1_score': float(threshold_results['f1_score']) if threshold_results and threshold_results.get('f1_score') is not None else None,
                'precision': float(threshold_results['precision']) if threshold_results and threshold_results.get('precision') is not None else None,
                'recall': float(threshold_results['recall']) if threshold_results and threshold_results.get('recall') is not None else None,
                'accuracy': float(threshold_results['accuracy']) if threshold_results and threshold_results.get('accuracy') is not None else None,
                'roc_auc': float(threshold_results['roc_auc']) if threshold_results and threshold_results.get('roc_auc') is not None else None
            } if threshold_results else {},
            'confusion_matrix': confusion_matrix_data,
            'training_stats': {
                'training_samples': int(len(self.train_df)) if self.train_df is not None else 0,
                'test_samples': int(len(self.test_df)) if self.test_df is not None else 0,
                'fraud_rate': float(self.train_df['is_fraud'].mean()) if self.train_df is not None else 0.0,
                'features_count': int(len(self.X_train.columns)) if self.X_train is not None else 0,
                'numeric_features': [str(f) for f in (self.numeric_features or [])],
                'categorical_features': [str(f) for f in (self.categorical_features or [])]
            },
            'feature_names': [str(f) for f in (self.X_train.columns.tolist() if self.X_train is not None else [])],
            'version': 1
        }
        
        # Convert any remaining numpy types
        metadata = convert_to_native(metadata)
        
        # Save metadata
        metadata_path = model_dir / "metadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        print(f"✅ Metadata saved to {metadata_path}")
        
        return {
            'model_id': model_id,
            'model_path': str(model_path),
            'metadata_path': str(metadata_path),
            'metadata': metadata
        }

    def run_full_pipeline(self, df=None, model_dir=None, 
                      dataset_id=None, dataset_name=None, trained_by=None):
        self._reset_all_attributes()

        print("=" * 90)
        print("🚀 FRAUD DETECTION PIPELINE")
        print("=" * 90)

        # 1. Load data (only one file)
        self.load_data_from_dataframe(df)
        
        # 2. Explore data
        self.explore_data()
        
        # 3. Prepare data
        self.prepare_data()

        # 4. Create preprocessors
        self.create_preprocessors()

        # 5. Train models
        # self.train_baseline_model()
        # self.train_logistic_regression()
        # self.train_random_forest()
        self.train_xgboost()
        # self.train_logistic_smote()
        # self.train_catboost()

        self.compare_models_by_pr_auc()

        threshold_results = self.find_best_threshold_for_model(
            self.best_model,
            self.best_model_name
        )
        self.best_threshold = threshold_results.get('best_threshold', 0.5)
        self.y_proba = threshold_results.get('y_proba')

        save_result = self.save_model(
            model_dir=model_dir,
            dataset_id=dataset_id,
            dataset_name=dataset_name,
            trained_by=trained_by,
            threshold_results=threshold_results
        )

        return {
            'status': 'success',
            'model_id': save_result['model_id'],
            'model_name': self.best_model_name,
            'best_threshold': self.best_threshold,
            'performance': threshold_results if threshold_results else {}
        }


    def predict(self, df, model=None, metadata=None):
        """
        Make predictions on new data using a trained model.
        
        Parameters:
        -----------
        df : pd.DataFrame
            DataFrame with transaction data to predict on
        model : object
            Trained model object
        metadata : dict, optional
            Metadata dictionary from load_model_for_prediction
        
        Returns:
        --------
        pd.DataFrame : Original DataFrame with prediction columns added
        """
        if model is None:
            raise ValueError("Model must be provided")
        
        # Get from metadata
        if metadata is None:
            metadata = {}
        
        feature_names = metadata.get('feature_names', [])
        threshold = metadata.get('best_threshold', 0.5)
        model_name = metadata.get('model_name', 'Unknown')
        
        # Get threshold from model if not in metadata
        if threshold is None or threshold == 0.5:
            if hasattr(model, 'best_threshold_'):
                threshold = model.best_threshold_
        
        # Convert threshold to float if it's a string
        if isinstance(threshold, str):
            try:
                threshold = float(threshold)
            except ValueError:
                threshold = 0.5
        
        # Apply feature engineering
        df_fe = self.feature_engineering(df.copy())
        
        # Drop columns (same as training)
        drop_cols = [
            'Unnamed: 0', 'trans_date_trans_time', 'cc_num',
            'first', 'last', 'street', 'dob', 'trans_num', 'unix_time'
        ]
        drop_cols = [col for col in drop_cols if col in df_fe.columns]
        X = df_fe.drop(columns=drop_cols, errors='ignore')
        
        # Ensure correct feature order
        if feature_names:
            for col in feature_names:
                if col not in X.columns:
                    X[col] = 0
            X = X[feature_names]
        
        # Make predictions
        proba = model.predict_proba(X)[:, 1]
        predictions = (proba >= threshold).astype(int)
        
        # Add predictions to dataframe
        result_df = df.copy()
        result_df['fraud_probability'] = proba
        result_df['is_fraud_predicted'] = predictions
        result_df['threshold_used'] = threshold
        
        # Print summary
        fraud_count = int(predictions.sum())
        total_count = len(predictions)
        
        print(f"\n📊 Prediction Summary:")
        print(f"   Model: {model_name}")
        print(f"   Total transactions: {total_count:,}")
        print(f"   Fraud detected: {fraud_count:,} ({fraud_count/total_count*100:.2f}%)")
        print(f"   Threshold used: {threshold:.4f}")
        
        return result_df

    def load_model_for_prediction(self, model_path):
        """
        Load a saved model with its metadata.
        
        Parameters:
        -----------
        model_path : str or Path
            Path to the model file or directory containing model.joblib
        
        Returns:
        --------
        tuple : (model, metadata)
        """
        import joblib
        import json
        from pathlib import Path
        
        model_path = Path(model_path)
        
        # If directory is given, look for model.joblib
        if model_path.is_dir():
            model_path = model_path / "model.joblib"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")
        
        # Load model
        model = joblib.load(model_path)
        print(f"✅ Model loaded from {model_path}")
        
        # Load metadata
        metadata_path = model_path.parent / "metadata.json"
        metadata = {}
        
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            print(f"   Model: {metadata.get('model_name', 'Unknown')}")
            print(f"   Threshold: {metadata.get('best_threshold', 0.5)}")
            print(f"   Features: {len(metadata.get('feature_names', []))}")
        
        return model, metadata
