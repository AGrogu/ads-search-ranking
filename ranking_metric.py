"""Точная метрика задания без зависимости от модели обучения."""
import numpy as np
import pandas as pd

class NDCG10:
    """Точная метрика ТЗ: линейная польза, tie-break по item_id, без нулевых групп."""

    def __init__(self, frame):
        self.y = frame["target"].to_numpy(dtype=float)
        self.groups, _ = pd.factorize(frame["search_id"], sort=False)
        self.items = frame["item_id"].to_numpy(dtype=str)
        sizes = np.bincount(self.groups)
        self.starts = np.repeat(np.cumsum(sizes) - sizes, sizes)
        self.discount = 1 / np.log2(np.arange(1, 11) + 1)
        self.ideal = self.dcg(self.y)
        self.active = self.ideal > 0
        if not self.active.any():
            raise ValueError("В проверочной выборке нет выдач с действиями")

    def dcg(self, score):
        order = np.lexsort((self.items, -np.asarray(score), self.groups))
        position = np.arange(len(order)) - self.starts
        top = position < 10
        return np.bincount(
            self.groups[order[top]],
            weights=self.y[order[top]] * self.discount[position[top]],
            minlength=int(self.groups.max()) + 1,
        )

    def __call__(self, score):
        return float(np.mean(self.dcg(score)[self.active] / self.ideal[self.active]))

    def evaluate(self, score, dataset):
        return "ndcg10_exact", self(score), True
