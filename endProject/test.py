import streamlit as st
import joblib
import numpy as np

# Load mô hình đã lưu
model = joblib.load('schizophrenia_model.pkl')

st.title("🧠 Dự đoán Tâm thần phân liệt")

st.write("Nhập các thông tin bệnh nhân:")

# Tạo input từ người dùng (giả sử có 5 đặc trưng thôi)
age = st.number_input("Tuổi", min_value=10, max_value=100, value=30)
duration = st.number_input("Thời gian bệnh (tháng)", min_value=0, max_value=120, value=6)
suicide = st.selectbox("Từng cố gắng tự tử?", ['Không', 'Có'])
family = st.selectbox("Tiền sử gia đình bị tâm thần phân liệt?", ['Không', 'Có'])
other = st.number_input("Điểm đánh giá tâm lý tổng hợp", min_value=0.0, max_value=100.0, value=50.0)

# Chuyển đổi thành dạng số cho mô hình
suicide = 1 if suicide == 'Có' else 0
family = 1 if family == 'Có' else 0

# Dự đoán
input_data = np.array([[age, duration, suicide, family, other]])
prediction = model.predict(input_data)[0]

if st.button("Dự đoán"):
    if prediction == 1:
        st.error("🧠 Có khả năng mắc Tâm thần phân liệt")
    else:
        st.success("✅ Không mắc Tâm thần phân liệt")
