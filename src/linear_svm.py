from src.svm_experiment import run_grid_search

# log ölçekte, küçük C = geniş margin, büyük C = train'e sıkı uyum
# rbf ile aynı aralık, 0.01'de cv f1 0.077 çıkıyordu o yüzden çıkardık
C_VALUES = [0.1, 1, 10, 100]


def run_experiment(X_train, X_test, y_train, y_test, cv=5):
    return run_grid_search("linear", {"C": C_VALUES}, X_train, X_test, y_train, y_test, cv)
