import streamlit as st
import pickle
import matplotlib.pyplot as plt

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# -------------------------------
# Load Model
# -------------------------------
model = pickle.load(open("model.pkl", "rb"))

# -------------------------------
# Title
# -------------------------------
st.markdown(
    "<h1 style='text-align: center;'>🎓 Student Performance Predictor</h1>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align: center;'>Predict student marks using Machine Learning</p>",
    unsafe_allow_html=True
)

# -------------------------------
# Input Section
# -------------------------------
st.markdown("### 📥 Enter Student Details")

hours = st.slider("Hours Studied", 0, 12, 5)
sleep = st.slider("Sleep Hours", 0, 12, 7)
attendance = st.slider("Attendance (%)", 0, 100, 75)

# -------------------------------
# Prediction Section
# -------------------------------
if st.button("Predict Marks"):
    result = model.predict([[hours, sleep, attendance]])
    marks = result[0]

    st.success(f"📊 Predicted Marks: {marks:.2f}")

    # Insight
    if marks > 75:
        st.info("🎉 Excellent performance expected!")
    elif marks > 50:
        st.warning("👍 Average performance, can improve.")
    else:
        st.error("⚠️ Needs improvement. Increase study hours!")

# -------------------------------
# Graph Section
# -------------------------------
st.markdown("### 📈 Analyze Study Impact")

if st.button("Show Study Impact"):
    study_range = list(range(1, 11))
    predictions = [model.predict([[h, sleep, attendance]])[0] for h in study_range]

    plt.figure()
    plt.plot(study_range, predictions)
    plt.xlabel("Hours Studied")
    plt.ylabel("Predicted Marks")
    plt.title("Effect of Study Hours on Marks")

    st.pyplot(plt)

# -------------------------------
# Model Info
# -------------------------------
st.markdown("### 🧠 Model Info")
st.write("• Model Used: Linear Regression")
st.write("• Features: Hours Studied, Sleep Hours, Attendance")
st.write("• Dataset: 30 student records (synthetic dataset)")

# -------------------------------
# Tips Section
# -------------------------------
st.markdown("### 📌 Tips to Improve Performance")
st.write("- Study consistently every day")
st.write("- Maintain 7–8 hours of sleep")
st.write("- Keep attendance above 85%")