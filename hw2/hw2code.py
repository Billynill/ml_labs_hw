import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    order = np.argsort(feature_vector)
    x = np.asarray(feature_vector, dtype=float)[order]
    y = np.asarray(target_vector)[order]
    cuts = np.flatnonzero(x[:-1] != x[1:]) + 1
    if not cuts.size:
        return np.array([]), np.array([]), None, None

    thresholds = (x[cuts - 1] + x[cuts]) / 2
    positives = np.cumsum(y, dtype=np.int64)
    left = positives[cuts - 1]
    right = positives[-1] - left
    n = len(y)
    ginis = -2 / n * (left * (cuts - left) / cuts +
                      right * (n - cuts - right) / (n - cuts))
    best = ginis.argmax()
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        self.depth_ = max(self.depth_, depth)
        node.update({"type": "terminal", "class": int(sub_y.sum() > len(sub_y) / 2)})
        if (np.all(sub_y == sub_y[0]) or len(sub_y) < self._min_split
                or (self.max_depth is not None and depth >= self.max_depth)):
            return

        best_score = -np.inf
        for feature, kind in enumerate(self.feature_types):
            values = sub_X[:, feature]
            if np.all(values == values[0]):
                continue

            if kind == "categorical":
                categories, codes, counts = np.unique(values, return_inverse=True, return_counts=True)
                rates = np.bincount(codes, weights=sub_y) / counts
                order = np.argsort(rates, kind="stable")
                values = np.argsort(order)[codes]
            else:
                values = values.astype(float, copy=False)

            thresholds, scores, threshold, score = find_best_split(values, sub_y)
            if self._min_leaf > 1:
                sizes = np.searchsorted(np.sort(values), thresholds)
                valid = (sizes >= self._min_leaf) & (len(values) - sizes >= self._min_leaf)
                if not valid.any():
                    continue
                best = np.argmax(np.where(valid, scores, -np.inf))
                threshold, score = thresholds[best], scores[best]

            if score > best_score:
                best_score = score
                split = values < threshold
                rule = {"threshold": threshold}
                if kind == "categorical":
                    rule = {"categories_split": categories[order[:int(threshold) + 1]].tolist()}
                best_node = dict(type="nonterminal", feature_split=feature, **rule)

        if best_score == -np.inf:
            return

        node.clear()
        node.update(best_node, left_child={}, right_child={})
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split], sub_y[~split], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            value = x[node["feature_split"]]
            if "threshold" in node:
                left = float(value) < node["threshold"]
            else:
                left = value in node["categories_split"]
            node = node["left_child" if left else "right_child"]
        return node["class"]

    def fit(self, X, y):
        X = np.asarray(X)
        self.classes_, labels = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError("Only binary classification is supported")
        self.n_features_in_ = X.shape[1]
        if len(self.feature_types) != X.shape[1] or set(self.feature_types) - {"real", "categorical"}:
            raise ValueError("Expected one real or categorical type per feature")

        def sample_count(value, default):
            if isinstance(value, float):
                return int(np.ceil(value * len(labels)))
            return default if value is None else value

        self._min_leaf = sample_count(self.min_samples_leaf, 1)
        self._min_split = max(sample_count(self.min_samples_split, 2), 2 * self._min_leaf)
        self.depth_ = 0
        self._tree = {}
        self._fit_node(X, labels, self._tree)
        return self

    def predict(self, X):
        indices = [self._predict_node(x, self._tree) for x in np.asarray(X)]
        return self.classes_[indices]
