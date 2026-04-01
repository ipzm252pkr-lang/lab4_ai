"""
Завдання 3. Обчислити Precision@k, MRR та nDCG для порівняння bi-encoder
і двоетапного пошуку (bi + cross-encoder).
"""

import pandas as pd
import numpy as np
from sklearn.metrics import ndcg_score
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


GOLD_LABELS: Dict[str, List[str]] = {
    "Що таке штучний інтелект?":              ["doc2", "doc17", "doc18"],
    "Яка мова програмування популярна для ML?": ["doc1", "doc2"],
    "Як зберігати вектори?":                   ["doc4", "doc12", "doc14"],
    "Що таке RAG?":                            ["doc6", "doc7"],
    "Як оцінити якість пошукової системи?":   ["doc15", "doc16", "doc9"],
    "Що таке трансформерна модель?":           ["doc3", "doc19", "doc20"],
    "Як порівняти bi-encoder та cross-encoder?": ["doc7", "doc8"],
    "Що таке ембедінги?":                      ["doc12", "doc11"],
    "Який алгоритм пошуку кращий для великих колекцій?": ["doc14", "doc13"],
    "Що таке LangChain?":                      ["doc10"],
}

RESULTS_BI: Dict[str, List[str]] = {
    "Що таке штучний інтелект?":              ["doc17", "doc2", "doc18", "doc19", "doc3",  "doc8",  "doc7",  "doc20", "doc1",  "doc5"],
    "Яка мова програмування популярна для ML?": ["doc2",  "doc1",  "doc5",  "doc17", "doc18", "doc3",  "doc7",  "doc11", "doc12", "doc4"],
    "Як зберігати вектори?":                   ["doc4",  "doc14", "doc12", "doc11", "doc13", "doc6",  "doc3",  "doc5",  "doc8",  "doc10"],
    "Що таке RAG?":                            ["doc6",  "doc10", "doc7",  "doc11", "doc12", "doc2",  "doc8",  "doc3",  "doc5",  "doc17"],
    "Як оцінити якість пошукової системи?":   ["doc15", "doc9",  "doc16", "doc8",  "doc7",  "doc13", "doc6",  "doc2",  "doc17", "doc1"],
    "Що таке трансформерна модель?":           ["doc3",  "doc20", "doc19", "doc8",  "doc18", "doc17", "doc7",  "doc11", "doc2",  "doc5"],
    "Як порівняти bi-encoder та cross-encoder?": ["doc8",  "doc7",  "doc11", "doc3",  "doc6",  "doc12", "doc2",  "doc10", "doc5",  "doc17"],
    "Що таке ембедінги?":                      ["doc12", "doc11", "doc4",  "doc14", "doc3",  "doc7",  "doc8",  "doc6",  "doc2",  "doc19"],
    "Який алгоритм пошуку кращий для великих колекцій?": ["doc14", "doc13", "doc4",  "doc12", "doc5",  "doc11", "doc3",  "doc6",  "doc8",  "doc2"],
    "Що таке LangChain?":                      ["doc10", "doc6",  "doc11", "doc7",  "doc2",  "doc3",  "doc17", "doc5",  "doc8",  "doc12"],
}

RESULTS_CROSS: Dict[str, List[str]] = {
    "Що таке штучний інтелект?":              ["doc2",  "doc17", "doc18", "doc19", "doc3",  "doc8",  "doc7",  "doc20", "doc1",  "doc5"],
    "Яка мова програмування популярна для ML?": ["doc1",  "doc2",  "doc5",  "doc17", "doc18", "doc3",  "doc7",  "doc11", "doc12", "doc4"],
    "Як зберігати вектори?":                   ["doc4",  "doc12", "doc14", "doc11", "doc13", "doc6",  "doc3",  "doc5",  "doc8",  "doc10"],
    "Що таке RAG?":                            ["doc7",  "doc6",  "doc10", "doc11", "doc12", "doc2",  "doc8",  "doc3",  "doc5",  "doc17"],
    "Як оцінити якість пошукової системи?":   ["doc16", "doc15", "doc9",  "doc8",  "doc7",  "doc13", "doc6",  "doc2",  "doc17", "doc1"],
    "Що таке трансформерна модель?":           ["doc19", "doc20", "doc3",  "doc8",  "doc18", "doc17", "doc7",  "doc11", "doc2",  "doc5"],
    "Як порівняти bi-encoder та cross-encoder?": ["doc7",  "doc8",  "doc11", "doc3",  "doc6",  "doc12", "doc2",  "doc10", "doc5",  "doc17"],
    "Що таке ембедінги?":                      ["doc11", "doc12", "doc4",  "doc14", "doc3",  "doc7",  "doc8",  "doc6",  "doc2",  "doc19"],
    "Який алгоритм пошуку кращий для великих колекцій?": ["doc13", "doc14", "doc4",  "doc12", "doc5",  "doc11", "doc3",  "doc6",  "doc8",  "doc2"],
    "Що таке LangChain?":                      ["doc10", "doc6",  "doc11", "doc7",  "doc2",  "doc3",  "doc17", "doc5",  "doc8",  "doc12"],
}

@dataclass
class MetricsResult:
    method: str
    precision_at_k: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0

    def as_dict(self) -> dict:
        return {
            'Метод': self.method,
            'Precision@k': round(self.precision_at_k, 4),
            'MRR':         round(self.mrr, 4),
            'nDCG':        round(self.ndcg, 4),
        }


@dataclass
class PerQueryMetrics:
    query: str
    k: int
    bi_precision: float
    bi_mrr: float
    bi_ndcg: float
    ce_precision: float
    ce_mrr: float
    ce_ndcg: float

def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    top_k = retrieved_ids[:k]
    hits = len(set(top_k) & set(relevant_ids))
    return hits / k


def mean_reciprocal_rank(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def normalized_dcg(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    top_k = retrieved_ids[:k]
    true_relevance = [1 if doc_id in relevant_ids else 0 for doc_id in top_k]
    scores = list(range(len(top_k), 0, -1))

    if sum(true_relevance) == 0:
        return 0.0

    return ndcg_score([true_relevance], [scores])

class MetricsEvaluator:
    def __init__(self, k: int = 10):
        self.k = k

    def compute_for_query(
        self,
        query: str,
        retrieved_ids: List[str],
        relevant_ids: List[str]
    ) -> Tuple[float, float, float]:
        """Повертає (Precision@k, MRR, nDCG) для одного запиту."""
        prec = precision_at_k(retrieved_ids, relevant_ids, self.k)
        mrr  = mean_reciprocal_rank(retrieved_ids, relevant_ids, self.k)
        ndcg = normalized_dcg(retrieved_ids, relevant_ids, self.k)
        return prec, mrr, ndcg

    def evaluate(
        self,
        results: Dict[str, List[str]],
        gold_labels: Dict[str, List[str]],
        method_name: str
    ) -> Tuple[MetricsResult, List[PerQueryMetrics]]:
        precisions, mrrs, ndcgs = [], [], []
        per_query: List[PerQueryMetrics] = []

        for query, retrieved_ids in results.items():
            relevant_ids = gold_labels.get(query, [])
            prec, mrr, ndcg = self.compute_for_query(query, retrieved_ids, relevant_ids)
            precisions.append(prec)
            mrrs.append(mrr)
            ndcgs.append(ndcg)

            per_query.append(PerQueryMetrics(
                query=query, k=self.k,
                bi_precision=prec, bi_mrr=mrr, bi_ndcg=ndcg,
                ce_precision=0, ce_mrr=0, ce_ndcg=0  
            ))

            logger.info(
                f"[{method_name}] '{query[:45]}' → "
                f"P@{self.k}={prec:.3f} | MRR={mrr:.3f} | nDCG={ndcg:.3f}"
            )

        metrics = MetricsResult(
            method=method_name,
            precision_at_k=float(np.mean(precisions)),
            mrr=float(np.mean(mrrs)),
            ndcg=float(np.mean(ndcgs))
        )
        return metrics, per_query

    def compare(
        self,
        results_bi: Dict[str, List[str]],
        results_cross: Dict[str, List[str]],
        gold_labels: Dict[str, List[str]]
    ) -> pd.DataFrame:
        logger.info("\nОбчислення метрик для Bi-Encoder...")
        metrics_bi, pq_bi = self.evaluate(results_bi, gold_labels, "Bi-Encoder")

        logger.info("\nОбчислення метрик для Bi+Cross-Encoder...")
        metrics_ce, _ = self.evaluate(results_cross, gold_labels, "Bi+Cross-Encoder")

        # Зведена таблиця
        df = pd.DataFrame(
            [metrics_bi.as_dict(), metrics_ce.as_dict()]
        ).set_index('Метод')

        improvement = {}
        for col in df.columns:
            bi_val = df.loc['Bi-Encoder', col]
            ce_val = df.loc['Bi+Cross-Encoder', col]
            improvement[col] = round((ce_val - bi_val) / bi_val * 100, 1) if bi_val > 0 else 0.0

        df.loc['Покращення (%)'] = improvement

        return df

    def per_query_table(
        self,
        results_bi: Dict[str, List[str]],
        results_cross: Dict[str, List[str]],
        gold_labels: Dict[str, List[str]]
    ) -> pd.DataFrame:
        rows = []
        for query in results_bi:
            relevant_ids = gold_labels.get(query, [])
            bi_p, bi_m, bi_n = self.compute_for_query(query, results_bi[query], relevant_ids)
            ce_p, ce_m, ce_n = self.compute_for_query(query, results_cross[query], relevant_ids)
            rows.append({
                'Query (скорочено)': query[:40],
                'BI P@k':            round(bi_p, 3),
                'CE P@k':            round(ce_p, 3),
                'BI MRR':            round(bi_m, 3),
                'CE MRR':            round(ce_m, 3),
                'BI nDCG':           round(bi_n, 3),
                'CE nDCG':           round(ce_n, 3),
            })
        return pd.DataFrame(rows)

    @staticmethod
    def print_report(summary_df: pd.DataFrame, per_query_df: pd.DataFrame):
        print("\nПОРІВНЯЛЬНИЙ ЗВІТ: BI-ENCODER vs BI+CROSS-ENCODER")

        print("\nЗВЕДЕНА ТАБЛИЦЯ МЕТРИК:")
        print(summary_df.to_string())

        print("\nМЕТРИКИ ПО КОЖНОМУ ЗАПИТУ:")
        print(per_query_df.to_string(index=False))

        bi_p  = summary_df.loc['Bi-Encoder', 'Precision@k']
        ce_p  = summary_df.loc['Bi+Cross-Encoder', 'Precision@k']
        bi_m  = summary_df.loc['Bi-Encoder', 'MRR']
        ce_m  = summary_df.loc['Bi+Cross-Encoder', 'MRR']
        bi_n  = summary_df.loc['Bi-Encoder', 'nDCG']
        ce_n  = summary_df.loc['Bi+Cross-Encoder', 'nDCG']

        print("\nВИСНОВОК:")
        print(f"  Cross-encoder {'покращив' if ce_p >= bi_p else 'не покращив'} Precision@k: "
              f"{bi_p:.4f} → {ce_p:.4f}")
        print(f"  Cross-encoder {'покращив' if ce_m >= bi_m else 'не покращив'} MRR:         "
              f"{bi_m:.4f} → {ce_m:.4f}")
        print(f"  Cross-encoder {'покращив' if ce_n >= bi_n else 'не покращив'} nDCG:        "
              f"{bi_n:.4f} → {ce_n:.4f}")


def main():
    evaluator = MetricsEvaluator(k=10)

    summary_df = evaluator.compare(RESULTS_BI, RESULTS_CROSS, GOLD_LABELS)
    per_query_df = evaluator.per_query_table(RESULTS_BI, RESULTS_CROSS, GOLD_LABELS)

    MetricsEvaluator.print_report(summary_df, per_query_df)

    summary_df.to_csv("task3.csv", encoding="utf-8-sig")
    per_query_df.to_csv("task3.csv", index=False, encoding="utf-8-sig")
    logger.info("Результати збережено у task3_metrics_summary.csv та task3.csv")


if __name__ == "__main__":
    main()