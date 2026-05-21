import warnings
from preprocessing import load_and_preprocess_iris, load_and_preprocess_shoppers
from models import run_models

warnings.filterwarnings('ignore')

def process_iris():
    print("="*50)
    print("Evaluasi Dataset: Iris")
    print("="*50)
    
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = load_and_preprocess_iris()
    
    run_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, "Iris")

def process_shoppers():
    print("="*50)
    print("Evaluasi Dataset: Online Shoppers Purchasing Intention")
    print("="*50)
    
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled = load_and_preprocess_shoppers()
    
    run_models(X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, "Online Shoppers")

if __name__ == "__main__":
    process_iris()
    process_shoppers()
