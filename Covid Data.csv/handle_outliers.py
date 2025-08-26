import numpy as np
# Phương pháp IQR
def handle_outliers_iqr(data, columns):
    for col in columns:
        Q1 = data[col].quantile(0.25)  # Tính Q1 (quartile 1)   quatile:25%
        Q3 = data[col].quantile(0.75)  # Tính Q3 (quartile 3)   quatile:75%
        IQR = Q3 - Q1                  # Tính IQR: Khoảng cách liên tứ phân vị
        lower = Q1 - 1.5 * IQR   # Giới hạn dưới
        upper = Q3 + 1.5 * IQR   # Giới hạn trên

        # Clipping các giá trị ngoài khoảng
        data[col] = np.where(data[col] < lower, lower, data[col])
        data[col] = np.where(data[col] > upper, upper, data[col])    
    return data
# Phương pháp median (Tìm ra trung vị)
def replace_outliers_median(data, columns):
    for col in columns:
        Q1 = data[col].quantile(0.25) 
        Q3 = data[col].quantile(0.75)  
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        median = data[col].median()
        data[col] = np.where((data[col] < lower) | (data[col] > upper), median, data[col])
    return data
