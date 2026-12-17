import streamlit as st
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ---------- 1. PAGE SETTING ----------
st.set_page_config(page_title="Student Result Prediction", page_icon="🎓", layout="wide")
st.title("🎓 Student Result Prediction System")
st.write("Developed by V.Anusha | Python + Streamlit + Machine Learning")
st.markdown("---")

# ---------- 2. BACKEND: 500 RECORDS CREATE ----------
@st.cache_data
def generate_dataset():
    np.random.seed(42)
    n = 500
    hours = np.random.randint(1, 13, n)
    att = np.random.randint(40, 101, n)
    marks = np.random.randint(30, 101, n)
    assign = np.random.randint(0, 11, n)
    sleep = np.round(np.random.uniform(4, 10, n), 1)
    score = (hours * 5 + att * 0.4 + marks * 0.4 + assign * 2 + sleep * 1) + np.random.normal(0, 5, n)
    result = (score > 65).astype(int)
    return pd.DataFrame({
        "Hours_Study": hours,
        "Attendance": att,
        "Previous_Marks": marks,
        "Assignments_Done": assign,
        "Sleep_Hours": sleep,
        "Result": result
    })

df = generate_dataset()

# ---------- 3. BACKEND: MODEL TRAIN ----------
X = df[["Hours_Study", "Attendance", "Previous_Marks", "Assignments_Done", "Sleep_Hours"]]
y = df["Result"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)
model = LogisticRegression(max_iter=1000)
model.fit(X_train_s, y_train)
y_pred = model.predict(X_test_s)
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# ---------- 4. FRONTEND: 3 TABS ----------
tab1, tab2, tab3 = st.tabs(["🎯 Predict Result", "📊 Data Analysis", "📈 Model Performance"])

# TAB 1 - PREDICT
with tab1:
    st.header("Enter Student Details")
    student_name = st.text_input("👤 Student Name", placeholder="Ex: Anusha")
    col1, col2 = st.columns(2)
    with col1:
        hours_study = st.slider("⏰ Hours Study Per Day", 1, 12, 5)
        previous_marks = st.slider("📝 Previous Marks", 30, 100, 75)
        sleep_hours = st.slider("😴 Sleep Hours", 4, 10, 7)
    with col2:
        attendance = st.slider("📅 Attendance %", 40, 100, 80)
        assignments = st.slider("📚 Assignments Done (0-10)", 0, 10, 7)

    if st.button("Predict Result →", use_container_width=True):
        if student_name == "":
            st.warning("Please enter Student Name!")
        else:
            # WARNING FIX - DataFrame tho pampisthunnam, anduke warning radu
            inp_df = pd.DataFrame([[hours_study, attendance, previous_marks, assignments, sleep_hours]],
                columns=["Hours_Study", "Attendance", "Previous_Marks", "Assignments_Done", "Sleep_Hours"])
            inp = scaler.transform(inp_df)
            pred = model.predict(inp)[0]
            proba = model.predict_proba(inp)[0]
            conf = max(proba) * 100
            if pred == 1:
                st.success(f"🎉 {student_name} - Result: PASS")
                st.write(f"Confidence: {conf:.2f}% | Pass Probability: {proba[1]*100:.2f}%")
                st.balloons()
            else:
                st.error(f"⚠️ {student_name} - Result: FAIL")
                st.write(f"Confidence: {conf:.2f}% | Pass Probability: {proba[1]*100:.2f}%")
                st.write("Suggestion: Study 1 hour extra daily.")

# TAB 2 - DATA ANALYSIS
with tab2:
    st.header("Data Analysis - 500 Students")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Students", len(df))
    c2.metric("Passed", int((df["Result"] == 1).sum()))
    c3.metric("Failed", int((df["Result"] == 0).sum()))
    c4.metric("Pass %", f"{(df['Result'] == 1).mean()*100:.1f}%")
    st.subheader("Study Hours vs Previous Marks")
    fig, ax = plt.subplots()
    sns.scatterplot(data=df, x="Hours_Study", y="Previous_Marks", hue="Result", ax=ax)
    st.pyplot(fig)

# TAB 3 - PERFORMANCE
with tab3:
    st.header("Model Performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{accuracy*100:.2f}%")
    c2.metric("Precision", f"{precision*100:.2f}%")
    c3.metric("Recall", f"{recall*100:.2f}%")
    c4.metric("F1-Score", f"{f1*100:.2f}%")
    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig2, ax2 = plt.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2, xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"])
    st.pyplot(fig2)