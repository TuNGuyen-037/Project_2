from sklearn.model_selection import KFold
import numpy as np

def k_cross(X, y, params, k, model_fn, metric_fn):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    best_score = -np.inf
    best_param = None
    best_train_idx = None
    best_val_idx = None
    results = {}
    
    for param in params:
        scores = []
        fold_indices = []
        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            model = model_fn(param)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            score = metric_fn(y_val, y_pred)
            scores.append(score)
            fold_indices.append((train_idx, val_idx))
        
        avg_score = np.mean(scores)
        results[param] = scores
        
        if avg_score > best_score:
            best_score = avg_score
            best_param = param
            # Lấy fold có score tốt nhất trong folds của param này
            # Hoặc lấy fold đầu tiên nếu muốn (ở đây lấy fold có điểm val cao nhất)
            best_fold_idx = np.argmax(scores)
            best_train_idx, best_val_idx = fold_indices[best_fold_idx]
    
    return best_param, best_score, best_train_idx, best_val_idx, results
