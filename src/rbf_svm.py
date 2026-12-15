from src.svm_experiment import run_grid_search

# tf-idf vektörleri normalize, iki haber arası uzaklığın karesi 0-2 arasında
# o yüzden gamma için 0.001-10 aralığına bakıyoruz
PARAM_GRID = {"C": [0.1, 1, 10, 100], "gamma": [0.001, 0.01, 0.1, 1, 10]}


def run_experiment(X_train, X_test, y_train, y_test, cv=5):
    return run_grid_search("rbf", PARAM_GRID, X_train, X_test, y_train, y_test, cv)
