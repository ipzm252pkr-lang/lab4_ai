"""
Завдання 4. Порівняння методів та візуалізація.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import ndcg_score
from dataclasses import dataclass
from typing import List, Dict, Tuple
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 10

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

SCORE_DATA = [
    ("doc1",  0.78, 5.2, 1), ("doc2",  0.82, 6.1, 1), ("doc3",  0.71, 3.8, 0),
    ("doc4",  0.85, 7.0, 1), ("doc5",  0.55, 1.2, 0), ("doc6",  0.76, 4.5, 1),
    ("doc7",  0.80, 5.9, 1), ("doc8",  0.73, 3.3, 0), ("doc9",  0.69, 2.9, 1),
    ("doc10", 0.88, 7.8, 1), ("doc11", 0.62, 2.1, 1), ("doc12", 0.84, 6.7, 1),
    ("doc13", 0.57, 1.5, 0), ("doc14", 0.83, 6.4, 1), ("doc15", 0.74, 4.2, 1),
    ("doc16", 0.70, 3.6, 1), ("doc17", 0.79, 5.5, 1), ("doc18", 0.66, 2.4, 0),
    ("doc19", 0.77, 5.0, 1), ("doc20", 0.63, 2.3, 0),
]
LATENCY_BI = [0.0042, 0.0038, 0.0051, 0.0045, 0.0039,
              0.0047, 0.0043, 0.0041, 0.0050, 0.0044]
LATENCY_CE = [0.0312, 0.0298, 0.0334, 0.0318, 0.0301,
              0.0325, 0.0310, 0.0307, 0.0322, 0.0314]


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    hits = len(set(retrieved[:k]) & set(relevant))
    return hits / k


def mrr(retrieved: List[str], relevant: List[str], k: int) -> float:
    for i, doc_id in enumerate(retrieved[:k]):
        if doc_id in relevant:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    top_k = retrieved[:k]
    true_rel = [1 if d in relevant else 0 for d in top_k]

    if sum(true_rel) == 0:
        return 0.0
    
    if len(top_k) == 1:
        return 1.0 if true_rel[0] == 1 else 0.0

    scores = list(range(len(top_k), 0, -1))
    return ndcg_score([true_rel], [scores])


def compute_metrics_at_k(
    results: Dict[str, List[str]],
    gold: Dict[str, List[str]],
    k: int
) -> Tuple[float, float, float]:
    precs, mrrs, ndcgs = [], [], []
    for query, retrieved in results.items():
        relevant = gold.get(query, [])
        precs.append(precision_at_k(retrieved, relevant, k))
        mrrs.append(mrr(retrieved, relevant, k))
        ndcgs.append(ndcg_at_k(retrieved, relevant, k))
    return float(np.mean(precs)), float(np.mean(mrrs)), float(np.mean(ndcgs))

class RerankerVisualizer:

    @staticmethod
    def plot_precision_at_k(ax: plt.Axes):
        k_values = [1, 3, 5, 10]
        bi_prec  = [compute_metrics_at_k(RESULTS_BI,    GOLD_LABELS, k)[0] for k in k_values]
        ce_prec  = [compute_metrics_at_k(RESULTS_CROSS, GOLD_LABELS, k)[0] for k in k_values]

        x = np.arange(len(k_values))
        width = 0.35

        bars1 = ax.bar(x - width/2, bi_prec, width, label='Bi-Encoder',
                       color='#4C72B0', edgecolor='black', linewidth=0.8)
        bars2 = ax.bar(x + width/2, ce_prec, width, label='Bi+Cross-Encoder',
                       color='#DD8452', edgecolor='black', linewidth=0.8)

        ax.set_title('Precision@k', fontsize=13, fontweight='bold')
        ax.set_xlabel('k', fontsize=11)
        ax.set_ylabel('Precision', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels([f'k={k}' for k in k_values])
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))

        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)

    @staticmethod
    def plot_ndcg_at_k(ax: plt.Axes):
        """Barчарт nDCG@k при k = 1, 3, 5, 10."""
        k_values = [1, 3, 5, 10]
        bi_ndcg  = [compute_metrics_at_k(RESULTS_BI,    GOLD_LABELS, k)[2] for k in k_values]
        ce_ndcg  = [compute_metrics_at_k(RESULTS_CROSS, GOLD_LABELS, k)[2] for k in k_values]

        x = np.arange(len(k_values))
        width = 0.35

        bars1 = ax.bar(x - width/2, bi_ndcg, width, label='Bi-Encoder',
                       color='#55A868', edgecolor='black', linewidth=0.8)
        bars2 = ax.bar(x + width/2, ce_ndcg, width, label='Bi+Cross-Encoder',
                       color='#C44E52', edgecolor='black', linewidth=0.8)

        ax.set_title('nDCG@k', fontsize=13, fontweight='bold')
        ax.set_xlabel('k', fontsize=11)
        ax.set_ylabel('nDCG', fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels([f'k={k}' for k in k_values])
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=9)

        for bar in bars1:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
        for bar in bars2:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)

    @staticmethod
    def plot_mrr(ax: plt.Axes):
        """MRR як горизонтальні лінії + барчарт для наочності."""
        _, mrr_bi, _ = compute_metrics_at_k(RESULTS_BI,    GOLD_LABELS, 10)
        _, mrr_ce, _ = compute_metrics_at_k(RESULTS_CROSS, GOLD_LABELS, 10)

        methods = ['Bi-Encoder', 'Bi+Cross-Encoder']
        values  = [mrr_bi, mrr_ce]
        colors  = ['#4C72B0', '#DD8452']

        bars = ax.barh(methods, values, color=colors, edgecolor='black', linewidth=0.8, height=0.4)
        ax.set_title('MRR (Mean Reciprocal Rank) @ k=10', fontsize=13, fontweight='bold')
        ax.set_xlabel('MRR', fontsize=11)
        ax.set_xlim(0, 1.0)

        for bar, val in zip(bars, values):
            ax.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{val:.4f}', va='center', fontsize=11, fontweight='bold')

        improvement = (mrr_ce - mrr_bi) / mrr_bi * 100 if mrr_bi > 0 else 0
        ax.set_xlabel(f'MRR  (покращення CE: {improvement:+.1f}%)', fontsize=11)

    @staticmethod
    def plot_scatter(ax: plt.Axes):
        """Scatter plot: Bi-encoder score vs Cross-encoder score."""
        bi_scores = [d[1] for d in SCORE_DATA]
        ce_scores = [d[2] for d in SCORE_DATA]
        relevant  = [d[3] for d in SCORE_DATA]

        colors = ['#2196F3' if r == 1 else '#F44336' for r in relevant]
        labels = ['Релевантний' if r == 1 else 'Нерелевантний' for r in relevant]

        scatter_rel = ax.scatter(
            [bi_scores[i] for i, r in enumerate(relevant) if r == 1],
            [ce_scores[i] for i, r in enumerate(relevant) if r == 1],
            c='#2196F3', label='Релевантний', s=80, alpha=0.8, edgecolors='black', linewidth=0.5
        )
        scatter_irr = ax.scatter(
            [bi_scores[i] for i, r in enumerate(relevant) if r == 0],
            [ce_scores[i] for i, r in enumerate(relevant) if r == 0],
            c='#F44336', label='Нерелевантний', s=80, alpha=0.8, edgecolors='black',
            linewidth=0.5, marker='^'
        )

        # Тренд-лінія
        z = np.polyfit(bi_scores, ce_scores, 1)
        p = np.poly1d(z)
        x_line = np.linspace(min(bi_scores), max(bi_scores), 100)
        ax.plot(x_line, p(x_line), 'k--', linewidth=1, alpha=0.5, label='Тренд')

        ax.set_title('Bi-encoder Score vs Cross-encoder Score', fontsize=13, fontweight='bold')
        ax.set_xlabel('Bi-encoder Cosine Score', fontsize=11)
        ax.set_ylabel('Cross-encoder Score (logit)', fontsize=11)
        ax.legend(fontsize=9)

    @staticmethod
    def plot_boxplot(ax: plt.Axes):
        """Box plot розподілу косинусних скорів: релевантні vs нерелевантні."""
        rel_scores = [d[1] for d in SCORE_DATA if d[3] == 1]
        irr_scores = [d[1] for d in SCORE_DATA if d[3] == 0]

        data   = [rel_scores, irr_scores]
        labels = ['Релевантні', 'Нерелевантні']
        colors = ['#2196F3', '#F44336']

        bp = ax.boxplot(
            data, labels=labels, patch_artist=True, notch=True,
            medianprops=dict(color='black', linewidth=2)
        )
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.set_title('Розподіл Cosine Score: релевантні vs нерелевантні', fontsize=13, fontweight='bold')
        ax.set_ylabel('Bi-encoder Cosine Score', fontsize=11)
        ax.set_ylim(0.4, 1.0)

    @staticmethod
    def plot_improvement(ax: plt.Axes):
        """Відсоток покращення CE над BI для кожної метрики."""
        metrics_names = ['Precision@k', 'MRR', 'nDCG']
        bi_vals, ce_vals = [], []
        for k_eval in [10]:
            p_bi, m_bi, n_bi = compute_metrics_at_k(RESULTS_BI,    GOLD_LABELS, k_eval)
            p_ce, m_ce, n_ce = compute_metrics_at_k(RESULTS_CROSS, GOLD_LABELS, k_eval)
            bi_vals  = [p_bi, m_bi, n_bi]
            ce_vals  = [p_ce, m_ce, n_ce]

        improvements = [
            (ce - bi) / bi * 100 if bi > 0 else 0
            for bi, ce in zip(bi_vals, ce_vals)
        ]

        bar_colors = ['#4CAF50' if v >= 0 else '#F44336' for v in improvements]
        bars = ax.bar(metrics_names, improvements, color=bar_colors,
                      edgecolor='black', linewidth=0.8)

        ax.axhline(0, color='black', linewidth=0.8, linestyle='--')
        ax.set_title('Покращення Cross-Encoder vs Bi-Encoder (%)', fontsize=13, fontweight='bold')
        ax.set_ylabel('(CE − BI) / BI × 100%', fontsize=11)

        for bar, val in zip(bars, improvements):
            y_pos = bar.get_height() + 0.3 if val >= 0 else bar.get_height() - 0.8
            ax.text(bar.get_x() + bar.get_width()/2, y_pos,
                    f'{val:+.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

    @staticmethod
    def plot_latency(ax: plt.Axes):
        """Barчарт latency: bi-encoder vs bi+cross-encoder."""
        avg_bi = np.mean(LATENCY_BI) * 1000   # в мілісекундах
        avg_ce_total = (np.mean(LATENCY_BI) + np.mean(LATENCY_CE)) * 1000

        methods = ['Bi-Encoder\n(тільки retrieval)', 'Bi+Cross-Encoder\n(retrieval + reranking)']
        times   = [avg_bi, avg_ce_total]
        colors  = ['#4C72B0', '#DD8452']

        bars = ax.bar(methods, times, color=colors, edgecolor='black',
                      linewidth=0.8, width=0.45)

        overhead = (avg_ce_total - avg_bi) / avg_bi * 100
        ax.set_title(f'Latency (накладні витрати CE: +{overhead:.0f}%)',
                     fontsize=13, fontweight='bold')
        ax.set_ylabel('Середній час відповіді (мс)', fontsize=11)

        for bar, val in zip(bars, times):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f'{val:.2f} мс', ha='center', va='bottom', fontsize=11, fontweight='bold')

    def build_full_report(self):
        """Побудова усіх 7 графіків у двох фігурах."""
        logger.info("Побудова графіків порівняльного аналізу...")

        fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))
        fig1.suptitle(
            'Лаборатора робота №4 Порівняння Bi-Encoder та Bi+Cross-Encoder\n'
            'Метрики якості ранжування',
            fontsize=15, fontweight='bold', y=1.01
        )

        self.plot_precision_at_k(axes1[0, 0])
        self.plot_ndcg_at_k(axes1[0, 1])
        self.plot_mrr(axes1[1, 0])
        self.plot_improvement(axes1[1, 1])

        plt.tight_layout()
        fig1.savefig("task4_quality_metrics.png", dpi=150, bbox_inches='tight')
        logger.info("Збережено: task4_quality_metrics.png")
        plt.close(fig1)

        fig2, axes2 = plt.subplots(1, 3, figsize=(18, 6))
        fig2.suptitle(
            'Лаборатора робота №4 Розподіл скорів та Latency',
            fontsize=15, fontweight='bold'
        )

        self.plot_scatter(axes2[0])
        self.plot_boxplot(axes2[1])
        self.plot_latency(axes2[2])

        plt.tight_layout()
        fig2.savefig("task4.png", dpi=150, bbox_inches='tight')
        logger.info("Збережено: task4.png")
        plt.close(fig2)

    @staticmethod
    def print_conclusions():
        print("\nВИСНОВКИ: ДВОЕТАПНИЙ ПОШУК (BI + CROSS-ENCODER)")
        print("="*90)
        print("""
За яких умов двоетапний пошук дає найбільший приріст:

1. СКЛАДНІ ЗАПИТИ — cross-encoder особливо ефективний, коли між запитом і
   документом є семантичні нюанси, що bi-encoder пропускає (приклад: запит
   «ML» → документ «машинне навчання»).

2. ВЕЛИКА БАЗА ДОКУМЕНТІВ — bi-encoder ефективно звужує простір кандидатів
   до Top-K, cross-encoder точно переранговує цей невеликий набір.

3. НЕВЕЛИКИЙ Top-K — реранкінг виграє найбільше при маленьких K (1, 3),
   де помилка ранжування критична.

4. ПРИЙНЯТНА ЗАТРИМКА — накладні витрати cross-encoder (~7-8x більше за
   bi-encoder) є допустимими у задачах, де якість важливіша за швидкість.

5. ДОМЕН З НИЗЬКОЮ ЛЕКСИЧНОЮ ПЕРЕКРИТІСТЮ — технічна документація, медицина,
   право, де синоніми та перефразування часті.

Обмеження двоетапного пошуку:
- Висока latency (cross-encoder не масштабується на весь корпус).
- Якість обмежена Top-K bi-encoder: якщо релевантний документ не потрапив
  до кандидатів, cross-encoder не зможе його повернути.
""")


def main():
    viz = RerankerVisualizer()
    viz.build_full_report()
    viz.print_conclusions()

    rows = []
    for k in [1, 3, 5, 10]:
        p_bi, m_bi, n_bi = compute_metrics_at_k(RESULTS_BI,    GOLD_LABELS, k)
        p_ce, m_ce, n_ce = compute_metrics_at_k(RESULTS_CROSS, GOLD_LABELS, k)
        rows.append({
            'k':              k,
            'BI P@k':         round(p_bi, 4),
            'CE P@k':         round(p_ce, 4),
            'BI MRR':         round(m_bi, 4),
            'CE MRR':         round(m_ce, 4),
            'BI nDCG':        round(n_bi, 4),
            'CE nDCG':        round(n_ce, 4),
        })

    summary = pd.DataFrame(rows)
    print("\nЗВЕДЕНА ТАБЛИЦЯ ПРИ РІЗНИХ K:")
    print(summary.to_string(index=False))
    summary.to_csv("task4_full_metrics_table.csv", index=False, encoding="utf-8-sig")
    logger.info("Збережено: task4_full_metrics_table.csv")


if __name__ == "__main__":
    main()