import streamlit as st
import pandas as pd
import os
import glob
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, mean_squared_error, r2_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeRegressor
from sklearn.cluster import KMeans

# Set Streamlit config
st.set_page_config(page_title="Smart ML Assistant", layout="wide")
st.sidebar.title("🔍 Smart ML Assistant")
page = st.sidebar.radio("📂 Select Page", ["Data Cleaning", "Training and Testing"])

# ====================== PAGE 1: Data Cleaning ======================
if page == "Data Cleaning":
    st.title("🤖 Smart Data Cleaning Assistant")
    uploaded_files = st.file_uploader("📁 Upload CSV file(s)", type=['csv'], accept_multiple_files=True)

    if uploaded_files:
        for uploaded_file in uploaded_files:
            st.header(f"📄 File: {uploaded_file.name}")
            df = pd.read_csv(uploaded_file)

            st.subheader("1. 📊 Basic Info")
            st.write(df.head())
            st.write(f"Shape: {df.shape}")
            st.write(df.dtypes)

            st.subheader("2. 📈 Summary Statistics")
            st.write(df.describe(include='all'))

            st.subheader("3. 🚫 Missing Values")
            missing_data = df.isnull().sum()
            missing_percent = (missing_data / len(df)) * 100
            missing_df = pd.DataFrame({'Missing Values': missing_data, '% of Total': missing_percent})
            missing_df = missing_df[missing_df['Missing Values'] > 0]

            if not missing_df.empty:
                st.write(missing_df)

                fig, ax = plt.subplots()
                sns.heatmap(df.isnull(), cbar=False, cmap="viridis", ax=ax)
                st.pyplot(fig)

                st.subheader("4. 🧠 Handle Missing Values")
                missing_cols = df.columns[df.isnull().any()].tolist()
                missing_handling = {}

                for col in missing_cols:
                    col_dtype = df[col].dtype
                    recommended = 'Mode' if col_dtype == 'object' else ('Median' if df[col].skew() > 1 else 'Mean')
                    st.markdown(f"**Column:** {col} | Recommended: `{recommended}`")
                    method = st.selectbox(f"Method for {col}", ['None', 'Drop', 'Mean', 'Median', 'Mode'], 
                                          index=['None', 'Drop', 'Mean', 'Median', 'Mode'].index(recommended), key=col)
                    missing_handling[col] = method

                if st.button("✅ Apply Missing Value Treatments", key="apply_"+uploaded_file.name):
                    for col, method in missing_handling.items():
                        if method == 'Drop':
                            df = df.dropna(subset=[col])
                        elif method == 'Mean':
                            df[col].fillna(df[col].mean(), inplace=True)
                        elif method == 'Median':
                            df[col].fillna(df[col].median(), inplace=True)
                        elif method == 'Mode':
                            df[col].fillna(df[col].mode()[0], inplace=True)

                    st.success("✅ Missing values handled.")
                    st.dataframe(df.head())

                    os.makedirs("data", exist_ok=True)
                    cleaned_path = f"data/cleaned_{uploaded_file.name}"
                    df.to_csv(cleaned_path, index=False)
                    st.success(f"✅ Cleaned dataset saved as `{cleaned_path}`.")
            else:
                st.success("✅ No missing values found.")
                os.makedirs("data", exist_ok=True)
                cleaned_path = f"data/cleaned_{uploaded_file.name}"
                df.to_csv(cleaned_path, index=False)
                st.success(f"✅ Dataset saved as `{cleaned_path}` for training and testing.")


# ====================== PAGE 2: Training and Testing ======================
elif page == "Training and Testing":
    st.title("📊 Model Training & Testing")
    cleaned_files = glob.glob("data/cleaned_*.csv")
    if not cleaned_files:
        st.warning("⚠️ No cleaned datasets found. Please clean a dataset first.")
        st.stop()

    latest_file = max(cleaned_files, key=os.path.getctime)
    st.success(f"✅ Using file: `{os.path.basename(latest_file)}`")
    df = pd.read_csv(latest_file)
    st.write("📄 Dataset Preview:")
    st.dataframe(df.head())

    task_type = st.radio("🤖 Select Task Type", ['Classification', 'Regression', 'Clustering'])

    if task_type in ['Classification', 'Regression']:
        target_feature = st.selectbox("🎯 Select Target Column", df.columns)
        feature_columns = st.multiselect("📌 Select Feature Columns", df.columns.difference([target_feature]))

        if target_feature and feature_columns:
            X = pd.get_dummies(df[feature_columns], drop_first=True)
            y = df[target_feature]

            if y.dtype == 'object':
                le = LabelEncoder()
                y = le.fit_transform(y)
                class_labels = le.classes_
            else:
                class_labels = sorted(pd.Series(y).unique())

            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

            model_options = {
                'Classification': ['Logistic Regression', 'SVM', 'Random Forest', 'K-Nearest Neighbors'],
                'Regression': ['Linear Regression', 'Decision Tree Regressor', 'Random Forest Regressor']
            }

            model_name = st.selectbox("🧠 Choose Model", model_options[task_type])

            if st.button("🚀 Train Model"):
                if model_name == 'Logistic Regression':
                    model = LogisticRegression(max_iter=1000)
                elif model_name == 'SVM':
                    model = SVC()
                elif model_name == 'Random Forest':
                    model = RandomForestClassifier()
                elif model_name == 'K-Nearest Neighbors':
                    model = KNeighborsClassifier()
                elif model_name == 'Linear Regression':
                    model = LinearRegression()
                elif model_name == 'Decision Tree Regressor':
                    model = DecisionTreeRegressor()
                elif model_name == 'Random Forest Regressor':
                    model = RandomForestRegressor()

                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                st.success("✅ Model Trained Successfully!")

                if task_type == 'Classification':
                    st.write("🔍 Accuracy Score:", accuracy_score(y_test, y_pred))
                    st.text("📄 Classification Report")
                    st.text(classification_report(y_test, y_pred))

                    cm = confusion_matrix(y_test, y_pred)
                    fig, ax = plt.subplots()
                    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                                xticklabels=class_labels, yticklabels=class_labels, ax=ax)
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    ax.set_title("Confusion Matrix")
                    st.pyplot(fig)

                else:
                    st.write("🔍 Mean Squared Error:", mean_squared_error(y_test, y_pred))
                    st.write("🔍 R² Score:", r2_score(y_test, y_pred))

                model_filename = f"trained_{model_name.replace(' ', '_')}.pkl"
                with open(model_filename, 'wb') as f:
                    pickle.dump(model, f)
                st.download_button("📥 Download Trained Model", data=open(model_filename, 'rb'), file_name=model_filename)

    elif task_type == 'Clustering':
        cluster_features = st.multiselect("📌 Select Features for Clustering", df.columns)
        num_clusters = st.slider("🔢 Number of Clusters (K)", 2, 10, 3)

        if st.button("🚀 Run KMeans Clustering") and cluster_features:
            X = pd.get_dummies(df[cluster_features], drop_first=True)
            kmeans = KMeans(n_clusters=num_clusters, random_state=42)
            df['Cluster'] = kmeans.fit_predict(X)
            st.success("✅ Clustering Completed!")
            st.write(df['Cluster'].value_counts())
            st.dataframe(df.head())
