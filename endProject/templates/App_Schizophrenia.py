from flask import Flask, request, render_template
import numpy as np
import joblib

app = Flask(__name__)

# Load model đã train sẵn
models = joblib.load('schizophrenia_C_model.pkl')

# Các đặc trưng đầu vào theo thứ tự
features = [
    'Yaş',               # Tuổi
    'Cinsiyet',          # Giới tính (ví dụ: 0 = Nam, 1 = Nữ)
    'Eğitim_Seviyesi',   # Trình độ học vấn (số nguyên)
    'Medeni_Durum',      # Tình trạng hôn nhân (số nguyên)
    'Meslek',            # Nghề nghiệp (số nguyên)
    'Gelir_Düzeyi',      # Mức thu nhập (số nguyên)
    'Yaşadığı_Yer',      # Nơi cư trú (số nguyên)
    'Ailede_Şizofreni_Öyküsü',  # Tiền sử gia đình (0 hoặc 1)
    'Madde_Kullanımı',   # Sử dụng chất kích thích (0 hoặc 1)
    'İntihar_Girişimi',  # Từng có ý định tự tử (0 hoặc 1)
    'Sosyal_Destek',     # Mức độ hỗ trợ xã hội (số nguyên)
    'Stres_Faktörleri',  # Yếu tố stress (số nguyên)
    'İlaç_Uyumu'         # Tuân thủ điều trị thuốc (0 hoặc 1)
]

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            # Lấy dữ liệu đầu vào từ form
            input_data = []
            for feature in features:
                val = request.form.get(feature)
                if val is None or val == '':
                    return render_template('index.html', error=f"Vui lòng nhập đầy đủ thông tin cho {feature}")
                input_data.append(float(val))

            # Chuyển dữ liệu thành numpy array và reshape
            X_input = np.array(input_data).reshape(1, -1)

            # Chuẩn hóa dữ liệu theo StandardScaler tương tự như lúc train
            # Ở đây bạn cần load StandardScaler đã lưu lúc train hoặc tự chuẩn hóa theo scaler đã dùng
            # Nếu bạn chưa lưu scaler, bạn có thể load scaler từ file scaler.pkl hoặc tự chuẩn hóa trước
            # Ví dụ:
            # scaler = joblib.load('scaler.pkl')
            # X_input = scaler.transform(X_input)
            # Tạm thời giả sử chưa chuẩn hóa (bạn nên thêm bước này để đúng chuẩn)

            # Dự đoán với từng mô hình
            preds = []
            for model in models:
                pred = model.predict(X_input)[0]
                preds.append(pred)

            # Lấy đa số phiếu dự đoán
            from collections import Counter
            vote_result = Counter(preds).most_common(1)[0][0]

            ketqua = "Có khả năng bị tâm thần phân liệt" if vote_result == 1 else "Không bị tâm thần phân liệt"

            return render_template('index.html', result=ketqua, preds=preds)

        except Exception as e:
            return render_template('index.html', error=str(e))

    return render_template('index.html')


if __name__ == '__main__':
    app.run(debug=True)
