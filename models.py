from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from evaluation import evaluate_model

def run_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, dataset_name):
    """Menjalankan dan mengevaluasi algoritma klasifikasi (Naïve Bayes, kNN, Decision Tree)."""
    
    # 1. Naïve Bayes
    nb = GaussianNB()
    nb.fit(X_train, y_train)
    y_pred_nb = nb.predict(X_test)
    evaluate_model(y_test, y_pred_nb, "Naïve Bayes", dataset_name)
    
    # 2. kNN (k=5)
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_scaled, y_train)
    y_pred_knn = knn.predict(X_test_scaled)
    evaluate_model(y_test, y_pred_knn, "kNN", dataset_name)
    
    # 3. Decision Tree
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    y_pred_dt = dt.predict(X_test)
    evaluate_model(y_test, y_pred_dt, "Decision Tree", dataset_name)
