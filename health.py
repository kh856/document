import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score
import os

st.title("🧠 Mental Health Depression Analysis & Prediction")

DEFAULT_DATASET = "students_mental_health_survey.csv"

@st.cache_data
def load_data(file_path):
    return pd.read_csv(file_path)

uploaded_file = st.file_uploader("Upload Student Mental Health Survey CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.info("✅ Custom dataset uploaded successfully!")
elif os.path.isfile(DEFAULT_DATASET):
    df = load_data(DEFAULT_DATASET)
    st.info("⚠️ Using default dataset")
else:
    st.error("❌ No dataset found.")
    st.stop()

# =======================
# Data Cleaning
# =======================
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna(df[col].mode()[0])
    else:
        df[col] = df[col].fillna(df[col].mean())

# Depression Risk column (0 = Low, 1 = High)
df['Depression_Risk'] = df['Depression_Score'].apply(lambda x: 1 if x >= 2 else 0)

# =======================
# 📊 Analysis
# =======================
st.subheader("📊 Group-wise Depression Analysis")

# Age-wise
if "Age" in df.columns:
    age_dep = df.groupby("Age")["Depression_Risk"].mean().reset_index()
    age_dep["Depression_Risk"] *= 100
    st.write("### Age-wise Depression (%)")
    st.dataframe(age_dep)
    st.line_chart(age_dep.set_index("Age"))

# Course-wise
if "Course" in df.columns:
    course_dep = df.groupby("Course")["Depression_Risk"].mean().reset_index()
    course_dep["Depression_Risk"] *= 100
    st.write("### Course/Profession-wise Depression (%)")
    st.dataframe(course_dep)
    st.bar_chart(course_dep.set_index("Course"))

# Relationship Status-wise
if "Relationship_Status" in df.columns:
    rel_dep = df.groupby("Relationship_Status")["Depression_Risk"].mean().reset_index()
    rel_dep["Depression_Risk"] *= 100
    st.write("### Relationship Status-wise Depression (%)")
    st.dataframe(rel_dep)
    st.bar_chart(rel_dep.set_index("Relationship_Status"))

# =======================
# 🔮 Prediction Model
# =======================
st.subheader("🔮 Depression Risk Prediction Model")

# Features (drop unnecessary)
X = df.drop(columns=['Depression_Score','Depression_Risk'], errors='ignore')
y = df['Depression_Risk']

# Encode categorical
for col in X.columns:
    if X[col].dtype == 'object':
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])

# Scale
scaler = StandardScaler()
X[X.columns] = scaler.fit_transform(X[X.columns])

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Train model
@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=500,        # अधिक trees for accuracy
        max_depth=None, 
        min_samples_split=2,
        class_weight="balanced", # imbalance handle
        random_state=42
    )
    model.fit(X_train, y_train)
    return model

model = train_model(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
st.success(f"✅ Depression Risk Prediction Accuracy: {accuracy*100:.2f}%")

# Confusion Matrix
st.write("Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)
st.write(cm)

fig, ax = plt.subplots()
cax = ax.imshow(cm, cmap='Blues')
ax.set_title("Confusion Matrix")
plt.colorbar(cax)
st.pyplot(fig)

# =======================
# 📝 User Input (3 Questions)
# =======================
st.subheader("📝 Answer 3 Questions to Check Your Depression Risk")

with st.form("prediction_form"):
    
    course = st.selectbox("1️⃣ What is your Course/Profession?", df["Course"].unique())
    
    relationship_status = st.selectbox("2️⃣ Are you Married or Unmarried?", df["Relationship_Status"].unique())
    
    age = st.number_input("3️⃣ Enter your Age", min_value=10, max_value=100, step=1)

    submitted = st.form_submit_button("Predict")

if submitted:
    # Create row with same structure as training features
    user_data = pd.DataFrame(columns=X.columns)

    # Fill user input
    temp = {"Age": age, "Course": course, "Relationship_Status": relationship_status}

    for col in user_data.columns:
        if col in temp:
            user_data.at[0, col] = temp[col]
        else:
            if df[col].dtype != "object":
                user_data.at[0, col] = df[col].mean()
            else:
                user_data.at[0, col] = df[col].mode()[0]

    # Encode categorical same way
    for col in user_data.columns:
        if user_data[col].dtype == 'object':
            le = LabelEncoder()
            combined = pd.concat([df[col], user_data[col]])
            le.fit(combined)
            user_data[col] = le.transform(user_data[col])

    # Scale
    user_data[user_data.columns] = scaler.transform(user_data[user_data.columns])

    # Predict probability
    prediction_proba = model.predict_proba(user_data)[0][1] * 100

    # Result
    st.write(f"🎯 Estimated Depression Risk: **{prediction_proba:.2f}%**")

    if prediction_proba < 50:
        st.success("✅ Low Risk of Depression")
    elif 50 <= prediction_proba < 70:
        st.warning("⚠️ Medium Risk of Depression")
    else:
        st.error("🚨 High Risk of Depression Detected")
