import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score


class KNNGridSearch:
    def __init__(self, n):
        self.n = n
        self.train_x = np.zeros(n)
        self.train_y = np.zeros(n, dtype=int)
        self.train_count = 0
        self.m = 0
        self.test_x = np.zeros(0)
        self.test_y = np.zeros(0, dtype=int)
        self.test_count = 0

    def insert_train(self, x, y):
        self.train_x[self.train_count] = x
        self.train_y[self.train_count] = y
        self.train_count = self.train_count + 1

    def init_test(self, m):
        self.m = m
        self.test_x = np.zeros(m)
        self.test_y = np.zeros(m, dtype=int)
        self.test_count = 0

    def insert_test(self, x, y):
        self.test_x[self.test_count] = x
        self.test_y[self.test_count] = y
        self.test_count = self.test_count + 1

    def search(self):
        x_train = self.train_x.reshape(self.n, 1)
        x_test = self.test_x.reshape(self.m, 1)

        folds = 5
        if self.n < folds:
            folds = self.n
        class_counts = np.unique(self.train_y, return_counts=True)[1]
        if int(class_counts.min()) < folds:
            folds = int(class_counts.min())

        neighbors = []
        for k in range(1, 11):
            if k <= self.n - folds:
                neighbors.append(k)
        if len(neighbors) == 0:
            neighbors.append(1)

        knn = KNeighborsClassifier(metric="euclidean")

        if folds < 2:
            knn.set_params(n_neighbors=1)
            knn.fit(x_train, self.train_y)
            y_pred = knn.predict(x_test)
            accuracy = accuracy_score(self.test_y, y_pred)
            return 1, accuracy

        param_grid = {"n_neighbors": neighbors}
        grid = GridSearchCV(
            knn,
            param_grid=param_grid,
            scoring="accuracy",
            cv=folds,
            refit=True,
        )
        grid.fit(x_train, self.train_y)

        best_k = grid.best_params_["n_neighbors"]
        y_pred = grid.predict(x_test)
        accuracy = accuracy_score(self.test_y, y_pred)
        return best_k, accuracy


def main():
    n = int(input("Enter N: "))
    if n <= 0:
        print("Error: N must be a positive integer")
        return

    data = KNNGridSearch(n)

    for i in range(n):
        x = float(input(f"Enter x {i + 1}: "))
        y = int(input(f"Enter y {i + 1}: "))
        data.insert_train(x, y)

    m = int(input("Enter M: "))
    if m <= 0:
        print("Error: M must be a positive integer")
        return

    data.init_test(m)

    for i in range(m):
        x = float(input(f"Enter x {i + 1}: "))
        y = int(input(f"Enter y {i + 1}: "))
        data.insert_test(x, y)

    best_k, accuracy = data.search()
    print("Best k:", best_k)
    print("Test accuracy:", accuracy)


if __name__ == "__main__":
    main()
