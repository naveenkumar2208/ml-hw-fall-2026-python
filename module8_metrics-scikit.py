import numpy as np
from sklearn.metrics import precision_score, recall_score


class ClassificationMetrics:
    def __init__(self, n):
        self.n = n
        self.x_values = np.zeros(n, dtype=int)
        self.y_values = np.zeros(n, dtype=int)
        self.count = 0

    def insert(self, x, y):
        self.x_values[self.count] = x
        self.y_values[self.count] = y
        self.count = self.count + 1

    def precision(self):
        result = precision_score(self.x_values, self.y_values, zero_division=0)
        return result

    def recall(self):
        result = recall_score(self.x_values, self.y_values, zero_division=0)
        return result


def main():
    n = int(input("Enter N: "))
    if n <= 0:
        print("Error: N must be a positive integer")
        return

    metrics = ClassificationMetrics(n)

    for i in range(n):
        x = int(input(f"Enter x {i + 1}: "))
        y = int(input(f"Enter y {i + 1}: "))
        metrics.insert(x, y)

    print("Precision:", metrics.precision())
    print("Recall:", metrics.recall())


if __name__ == "__main__":
    main()
