from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import make_scorer, f1_score, accuracy_score, classification_report
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier


def train_random_forest(X_train, y_train):
    # Removed n_jobs=-1 here to avoid problematic nested parallelism
    rf = RandomForestClassifier(random_state=42)
    
    param_distributions = {
        "n_estimators": [100, 200, 300],
        "max_depth": [None, 5, 10, 20],
        "min_samples_split": [2, 3, 5],
        "min_samples_leaf": [1, 2, 5],
        "max_features": ['sqrt', 'log2'],
        "criterion": ['gini', 'entropy']
    }

    scorer = make_scorer(f1_score)
    
    # Use RandomizedSearchCV instead of GridSearchCV
    random_search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_distributions,
        n_iter=20,          # Try 20 random combinations
        scoring=scorer,
        cv=3,               # Reduce cross-validation folds to 3
        verbose=2,
        random_state=42,    # For reproducibility
        n_jobs=-1           # Keep parallelism here
    )
    
    random_search.fit(X_train, y_train)
    return random_search

def evaluate_classifier(model,X_test,y_test,model_name):
    preds=model.predict(X_test)

    accuracy=accuracy_score(y_test,preds)
    report=classification_report(y_test,preds)

    print(f'\n {model_name} performance')
    print(f'Accuracy: {accuracy:2f}')
    print(report)