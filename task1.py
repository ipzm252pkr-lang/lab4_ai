"""
Лабораторна робота №4 Реранкінг та Cross-Encoder у RAG
Завдання 1. Реалізувати стандартний Top-10 retrieval через bi-encoder.
"""

import pandas as pd
import numpy as np
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
import time
import logging


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    query: str
    rank: int
    document_id: str
    cosine_score: float
    text: str
    relevant: int = 0  
@dataclass
class QueryStats:
    """Статистика для одного запиту."""
    query: str
    results: List[RetrievalResult] = field(default_factory=list)
    elapsed_time: float = 0.0

    @property
    def avg_cosine_score(self) -> float:
        scores = [r.cosine_score for r in self.results]
        return float(np.mean(scores)) if scores else 0.0

    @property
    def avg_relevant_score(self) -> float:
        relevant = [r.cosine_score for r in self.results if r.relevant == 1]
        return float(np.mean(relevant)) if relevant else 0.0

    @property
    def false_ranked(self) -> List[RetrievalResult]:
        """Нерелевантні документи у верхніх позиціях (хибне ранжування)."""
        return [r for r in self.results if r.relevant == 0]

def build_mock_dataset() -> pd.DataFrame:
    """
    Імітація документів у стилі MS MARCO.
    У реальній роботі тут буде завантаження через datasets або файл.
    """
    data = {
        'id': [f'doc{i}' for i in range(1, 21)],
        'text': [
            "Python — високорівнева мова програмування для загального вжитку.",
            "Машинне навчання — це підмножина штучного інтелекту.",
            "Трансформери змінили підхід до обробки природної мови.",
            "ChromaDB — це векторна база даних для зберігання ембедінгів.",
            "Метод k-найближчих сусідів використовується для класифікації.",
            "RAG (Retrieval-Augmented Generation) поєднує пошук і генерацію.",
            "Bi-encoder кодує запит і документ окремо у векторному просторі.",
            "Cross-encoder аналізує пару (запит, документ) спільно для точнішого ранжування.",
            "nDCG — метрика ранжування, що враховує позицію релевантного документа.",
            "LangChain — фреймворк для побудови додатків на основі великих мовних моделей.",
            "Sentence-Transformers надає готові моделі для семантичного пошуку.",
            "Векторні ембедінги — це числові представлення текстів у N-вимірному просторі.",
            "BM25 — класичний алгоритм текстового пошуку на основі частоти термінів.",
            "FAISS — бібліотека для ефективного пошуку найближчих сусідів.",
            "Precision@k вимірює частку релевантних документів серед перших k результатів.",
            "MRR (Mean Reciprocal Rank) оцінює позицію першого релевантного результату.",
            "Штучний інтелект включає машинне навчання, NLP та комп'ютерний зір.",
            "Глибоке навчання використовує багатошарові нейронні мережі.",
            "BERT — двонаправлена трансформерна модель для задач NLP.",
            "GPT — авторегресивна мовна модель для генерації тексту.",
        ]
    }
    return pd.DataFrame(data)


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

TEST_QUERIES = list(GOLD_LABELS.keys())


class BiEncoderRetriever:
    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        collection_name: str = "ms_marco_mini",
        top_k: int = 10
    ):
        self.model_name = model_name
        self.collection_name = collection_name
        self.top_k = top_k

        logger.info(f"Ініціалізація BiEncoderRetriever (модель: {model_name})")
        self.df = build_mock_dataset()
        logger.info(f"Завантажено {len(self.df)} документів")

        logger.info(f"Завантаження моделі '{model_name}'...")
        self.bi_encoder = SentenceTransformer(model_name)

        self.client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            allow_reset=True
        ))
        self.collection = self._build_index()
        logger.info("Ініціалізацію завершено\n")

    def _build_index(self) -> chromadb.Collection:
        """Індексація документів у ChromaDB."""
        try:
            self.client.delete_collection(name=self.collection_name)
        except Exception:
            pass

        collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        logger.info("Генерація ембедінгів та індексація документів...")
        embeddings = self.bi_encoder.encode(
            self.df['text'].tolist(),
            show_progress_bar=True,
            convert_to_numpy=True
        )

        collection.add(
            documents=self.df['text'].tolist(),
            ids=self.df['id'].tolist(),
            embeddings=embeddings.tolist()
        )
        logger.info(f"Проіндексовано {len(self.df)} документів")
        return collection

    def retrieve(self, query: str) -> QueryStats:
        """Top-K пошук для одного запиту."""
        query_embedding = self.bi_encoder.encode(query).tolist()

        start = time.time()
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(self.top_k, len(self.df))
        )
        elapsed = time.time() - start

        relevant_ids = GOLD_LABELS.get(query, [])
        stats = QueryStats(query=query, elapsed_time=elapsed)

        for i in range(len(results['ids'][0])):
            doc_id = results['ids'][0][i]
            # ChromaDB з cosine space повертає distance = 1 - cosine_similarity
            cosine_score = round(1 - results['distances'][0][i], 4)
            text = results['documents'][0][i]
            is_relevant = 1 if doc_id in relevant_ids else 0

            stats.results.append(RetrievalResult(
                query=query,
                rank=i + 1,
                document_id=doc_id,
                cosine_score=cosine_score,
                text=text,
                relevant=is_relevant
            ))

        return stats

    def run_all_queries(self) -> List[QueryStats]:
        logger.info(f"\nВиконання Top-{self.top_k} пошуку для {len(TEST_QUERIES)} запитів...\n")
        all_stats: List[QueryStats] = []

        for query in TEST_QUERIES:
            stats = self.retrieve(query)
            all_stats.append(stats)
            logger.info(
                f"Запит: '{query[:50]}' | "
                f"Час: {stats.elapsed_time:.4f}s | "
                f"Avg cosine: {stats.avg_cosine_score:.4f}"
            )

        return all_stats

    def build_results_table(self, all_stats: List[QueryStats]) -> pd.DataFrame:
        """Формування підсумкової таблиці результатів."""
        rows = []
        for stats in all_stats:
            for r in stats.results:
                rows.append({
                    'Query':        r.query,
                    'Rank':         r.rank,
                    'Document ID':  r.document_id,
                    'Cosine Score': r.cosine_score,
                    'Relevant':     r.relevant,
                    'Text (short)': r.text[:60] + '...' if len(r.text) > 60 else r.text,
                })
        return pd.DataFrame(rows)

    def print_summary(self, all_stats: List[QueryStats]):
        print("\nПІДСУМКОВИЙ АНАЛІЗ BI-ENCODER RETRIEVAL")

        total_relevant_score = []
        total_false = 0

        for stats in all_stats:
            rel_score = stats.avg_relevant_score
            false_cnt = len(stats.false_ranked)
            total_false += false_cnt
            if rel_score > 0:
                total_relevant_score.append(rel_score)

            print(f"\nЗапит: '{stats.query[:55]}'")
            print(f"  Avg cosine (всі):      {stats.avg_cosine_score:.4f}")
            print(f"  Avg cosine (релев.):   {rel_score:.4f}" if rel_score else
                  "  Avg cosine (релев.):   — (немає релевантних у Top-K)")
            print(f"  Хибно проранговано:    {false_cnt} з {len(stats.results)}")
            print(f"  Час виконання:         {stats.elapsed_time:.4f}s")

            if stats.false_ranked:
                print("  Приклади хибного ранжування:")
                for r in stats.false_ranked[:2]:
                    print(f"    Rank {r.rank} | {r.document_id} | score={r.cosine_score} | {r.text[:50]}...")

        print(f"\nСередній Cosine Score релевантних документів: "
              f"{np.mean(total_relevant_score):.4f}" if total_relevant_score else
              "Релевантних документів у результатах не знайдено")
        print(f"Всього хибно проранговано документів: {total_false}")

def main():
    retriever = BiEncoderRetriever(
        model_name="all-MiniLM-L6-v2",
        top_k=10
    )

    all_stats = retriever.run_all_queries()

    results_df = retriever.build_results_table(all_stats)
    print("\nТАБЛИЦЯ РЕЗУЛЬТАТІВ BI-ENCODER (перші 20 рядків):")
    print(results_df.head(20).to_string(index=False))

    results_df.to_csv("task1_results.csv", index=False, encoding="utf-8-sig")
    logger.info("Результати збережено у task1_results.csv")

    retriever.print_summary(all_stats)


if __name__ == "__main__":
    main()