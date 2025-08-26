import streamlit as st
import numpy as np
import joblib

# Load mô hình
MODEL_PATH = 'best_model.pkl'
model = joblib.load(MODEL_PATH)

st.title("Dự Đoán Nguy Cơ Mắc Bệnh Tâm Thần Phân Liệt")

# Nhập liệu từ người dùng
age = st.number_input("Tuổi:", min_value=5, max_value=100, value=25, step=1)
gender = st.selectbox("Giới tính:", ["Nam", "Nữ"])
education = st.selectbox("Trình độ học vấn:", ["Thấp", "Trung bình", "Cao"])
marital = st.selectbox("Tình trạng hôn nhân:", ["Độc thân", "Đã kết hôn", "Khác"])
occupation = st.selectbox("Nghề nghiệp:", ["Thất nghiệp", "Lao động phổ thông", "Nhân viên", "Khác"])
income = st.selectbox("Thu nhập:", ["Thấp", "Trung bình", "Cao"])
residence = st.selectbox("Nơi cư trú:", ["Nông thôn", "Thành thị"])
family_history = st.selectbox("Tiền sử gia đình mắc bệnh:", ["Không", "Có"])
substance_use = st.selectbox("Sử dụng chất kích thích:", ["Không", "Có"])
suicide_attempt = st.selectbox("Từng có ý định tự tử không ?", ["Không", "Có"])
social_support = st.slider("Hỗ trợ xã hội (0 - 10):", 0, 10, 5)
stress = st.slider("Đánh giá mức độ căng thẳng (0 - 10):", 0, 10, 5)
medication_compliance = st.selectbox("Thực hiện tuân thủ thuốc:", ["Kém", "Tốt"])

# Ánh xạ sang số
gender = 1 if gender == "Nam" else 0
education_mapping = {"Thấp": 0, "Trung bình": 1, "Cao": 2}
marital_mapping = {"Độc thân": 0, "Đã kết hôn": 1, "Khác": 2}
occupation_mapping = {"Thất nghiệp": 0, "Lao động phổ thông": 1, "Nhân viên": 2, "Khác": 3}
income_mapping = {"Thấp": 0, "Trung bình": 1, "Cao": 2}
residence_mapping = {"Nông thôn": 0, "Thành thị": 1}
binary_mapping = {"Không": 0, "Có": 1}
medication_mapping = {"Kém": 0, "Tốt": 1}

education = education_mapping[education]
marital = marital_mapping[marital]
occupation = occupation_mapping[occupation]
income = income_mapping[income]
residence = residence_mapping[residence]
family_history = binary_mapping[family_history]
substance_use = binary_mapping[substance_use]
suicide_attempt = binary_mapping[suicide_attempt]
medication_compliance = medication_mapping[medication_compliance]

# Đóng gói đầu vào
input_data = np.array([[age, gender, education, marital, occupation, income,
                        residence, family_history, substance_use, suicide_attempt,
                        social_support, stress, medication_compliance]])

# Dự đoán
if st.button("Dự đoán"):
    prediction = model.predict(input_data)
    risk = "Nguy cơ cao" if prediction[0] == 1 else "Nguy cơ thấp"
    st.success(f"Kết quả dự đoán: **{risk}**")
