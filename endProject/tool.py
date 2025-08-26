from imblearn.over_sampling import SMOTE ,RandomOverSampler
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report,auc,roc_auc_score,recall_score,precision_score, f1_score
from sklearn.model_selection import KFold,train_test_split
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

def Train_KFold(model, X, y, k=5, oversample=False, method='smote'):
    kf = KFold(n_splits=k, shuffle=True, random_state=10)
    scores = []

    for fold, (train_index, val_index) in enumerate(kf.split(X)):
        X_train, X_val = X[train_index], X[val_index]
        y_train, y_val = y[train_index], y[val_index]

        # Oversampling (chỉ trên train thôi)
        if oversample:
            if method == 'smote':
                sampler = SMOTE(random_state=10)
            else:
                sampler = RandomOverSampler(random_state=10)
            X_train, y_train = sampler.fit_resample(X_train, y_train)

        # # Chuẩn hóa dữ liệu
        # scaler = StandardScaler()
        # X_train = scaler.fit_transform(X_train)
        # X_val = scaler.transform(X_val)

        # Train model
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_val)
        score = accuracy_score(y_val, y_pred)
        scores.append(score)

        print(f"Fold {fold+1}: Accuracy = {score:.4f}")

    print(f"\nMean accuracy: {round(np.mean(scores)*100, 2)}%\n")
    return model


# Hàm GridSearch để tìm tham số tối ưu
def Gridsearch_params(model, param_grid, X, y):
    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        scoring='accuracy',
        cv=5,
        verbose=1,
        n_jobs=-1
    )
    grid_search.fit(X, y)
    
    # Lấy mô hình tốt nhất
    best_model = grid_search.best_estimator_

    print("Best parameters found:", grid_search.best_params_)
    print("Best mean accuracy:", grid_search.best_score_, "%\n")

    
    return best_model
def evolution_models(model, X_test, y_test, average='weighted'):
    # Dự đoán nhãn
    y_pred = model.predict(X_test)
    
    # Báo cáo phân loại
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("------------------------------------------")

    # Các chỉ số trọng số trung bình
    print(f"Recall : {recall_score(y_test, y_pred, average=average):0.4f}")
    print(f"Precision : {precision_score(y_test, y_pred, average=average):0.4f}")
    print(f"F1 score : {f1_score(y_test, y_pred, average=average):0.4f} \n")   

    # Ma trận nhầm lẫn
    labels = sorted(set(y_test))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion matrix heatmap:")
    plt.xlabel("Predicted labels")
    plt.ylabel("Actual labels")
    plt.show()

def plot_class_distribution(y_train):
  class_distribution = pd.Series(y_train).value_counts()

  plt.figure(figsize=(15, 10))
  sns.barplot(x=class_distribution.index, y=class_distribution.values, palette='viridis')
  plt.title('Hình 12. Phân phối dữ liệu mẫu ')
  plt.xlabel('Lớp')
  plt.ylabel('Số lượng mẫu')
  plt.show()