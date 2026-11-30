import sqlite3
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hospital Management System", page_icon="🏥")
DB = "hospital.db"

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

def conn():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS patients(
        id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, age INTEGER, sex TEXT,
        phone TEXT, risk TEXT, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return c

st.title("🏥 Hospital Management System")
page = st.sidebar.radio("Menu", ["Register Patient", "Patient List", "Heart Disease Risk Prediction"])

if page == "Register Patient":
    st.header("Register a new patient")
    with st.form("reg"):
        name = st.text_input("Full name")
        age = st.number_input("Age", 0, 120, 30)
        sex = st.selectbox("Sex", ["Male", "Female"])
        phone = st.text_input("Phone")
        ok = st.form_submit_button("Save")
    if ok:
        if not name.strip():
            st.error("Name is required.")
        else:
            with conn() as c:
                c.execute("INSERT INTO patients(name,age,sex,phone,risk) VALUES(?,?,?,?,?)",
                          (name.strip(), age, sex, phone, "Not assessed"))
            st.success(f"Patient {name} saved.")

elif page == "Patient List":
    st.header("Registered patients")
    df = pd.read_sql("SELECT * FROM patients ORDER BY id DESC", conn())
    search = st.text_input("Search by name")
    if search:
        df = df[df["name"].str.contains(search, case=False)]
    st.dataframe(df, use_container_width=True)

else:
    st.header("Heart disease risk prediction")
    st.caption("Educational demo. The model was trained on a synthetic dataset and is not a medical tool.")
    patients = pd.read_sql("SELECT id,name FROM patients", conn())
    link = None
    if not patients.empty:
        choice = st.selectbox("Link to patient (optional)", ["-- none --"] + [f"{r.id} - {r.name}" for r in patients.itertuples()])
        if choice != "-- none --":
            link = int(choice.split(" - ")[0])
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 18, 100, 50)
    sex = c1.selectbox("Sex", ["Male", "Female"])
    bp = c1.number_input("Blood pressure", 80, 220, 120)
    chol = c1.number_input("Cholesterol", 100, 400, 200)
    bmi = c1.number_input("BMI", 10.0, 60.0, 25.0)
    smoker = c2.selectbox("Smoker", ["No", "Yes"])
    diabetes = c2.selectbox("Diabetes", ["No", "Yes"])
    act = c2.slider("Physical activity (0-4)", 0, 4, 2)
    fam = c2.selectbox("Family history", ["No", "Yes"])
    stress = c2.slider("Stress level (1-9)", 1, 9, 5)
    if st.button("Predict"):
        row = pd.DataFrame([{"age": age, "sex": sex, "blood_pressure": bp, "cholesterol": chol, "bmi": bmi,
                             "smoker": smoker, "diabetes": diabetes, "physical_activity": act,
                             "family_history": fam, "stress_level": stress}])
        prob = load_model().predict_proba(row)[0, 1]
        label = "High risk" if prob >= 0.5 else "Low risk"
        (st.error if prob >= 0.5 else st.success)(f"{label} (probability of heart disease: {prob:.1%})")
        if link:
            with conn() as c:
                c.execute("UPDATE patients SET risk=? WHERE id=?", (f"{label} ({prob:.0%})", link))
            st.info("Result saved to the patient record.")
