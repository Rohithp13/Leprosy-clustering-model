
import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import numpy as np

# Page config
st.set_page_config(page_title="Patient Clustering Dashboard", layout="wide")
st.title("👟 Foot Measurement Patient Clustering")
st.write("Enter patient details in the sidebar to find the closest match and cluster.")

# --- Load Dataset ---
@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\rohit\VS code\Leprasy clustering model\LEPRA_Foot_Meaurement_Form Revised csv.csv")
    input_features = ['Patient Age', 'Patient Gender', 'Diabeties', 'Grade']
    output_features = [
        'Length of Foot Right', 'Length of Foot Left',
        'Ball Girth Right', 'Ball Girth Left',
        'In Step Right', 'In Step Left'
    ]
    df = df.dropna(subset=input_features + output_features).copy()
    return df, input_features, output_features

df, input_features, output_features = load_data()

# --- Train model ---
@st.cache_resource
def train_model(df, input_features):
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), ['Patient Age']),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Patient Gender', 'Diabeties', 'Grade'])
    ])
    X_processed = preprocessor.fit_transform(df[input_features])
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X_processed)
    return kmeans, preprocessor, df

kmeans_model, preprocessor, df_clusters = train_model(df, input_features)

# --- Sidebar Inputs ---
st.sidebar.header("Enter Patient Details")
age = st.sidebar.number_input("Patient Age", min_value=1, max_value=120, value=50)
gender = st.sidebar.selectbox("Patient Gender", sorted(df['Patient Gender'].unique()))
diabetes = st.sidebar.selectbox("Diabeties", sorted(df['Diabeties'].unique()))
grade = st.sidebar.selectbox("Grade", sorted(df['Grade'].unique()))

# --- Prediction ---
if st.sidebar.button("Find Closest Patient", type="primary"):
    input_data = pd.DataFrame({
        'Patient Age': [age],
        'Patient Gender': [gender],
        'Diabeties': [diabetes],
        'Grade': [grade]
    })

    input_processed = preprocessor.transform(input_data)
    cluster = kmeans_model.predict(input_processed)[0]
    cluster_data = df_clusters[df_clusters['Cluster'] == cluster]

    cluster_processed = preprocessor.transform(cluster_data[input_features])
    distances = np.linalg.norm(cluster_processed - input_processed, axis=1)
    closest_idx = distances.argmin()

    closest_patient = cluster_data.iloc[closest_idx][output_features]
    st.subheader(f"Closest match in Cluster {cluster}")
    st.dataframe(closest_patient.to_frame(name="Value (cm)"))

