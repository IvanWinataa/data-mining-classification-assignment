import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_and_preprocess_iris():
    """Load and preprocess the Iris dataset."""
    col_names = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width', 'class']
    df = pd.read_csv('dataset/iris.data', header=None, names=col_names)

    df = df.dropna()
    
    X = df.drop('class', axis=1)
    y = df['class']
    
    le = LabelEncoder()
    y = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled

def load_and_preprocess_shoppers():
    """Load and preprocess the Online Shoppers Intention dataset."""
    df = pd.read_csv('dataset/online_shoppers_intention.csv')
    
    df = df.dropna()
    
    X = df.drop('Revenue', axis=1)
    y = df['Revenue']
    
    X = pd.get_dummies(X, drop_first=True)
    
    le = LabelEncoder()
    y = le.fit_transform(y)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled
