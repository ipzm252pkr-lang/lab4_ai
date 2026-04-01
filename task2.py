"""
Завдання 2. Застосувати cross-encoder для reranking Top-10 → Top-3.
"""

import pandas as pd
import numpy as np
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer, CrossEncoder
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import time
import logging

# ── Налаштування логування ──────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class CandidateDoc:
    doc_id: str
    text: str
    bi_cosine_score: float
    bi_rank: int


@dataclass
class RerankedDoc:
    doc_id: str
    text: str
    bi_cosine_score: float
    bi_rank: int
    ce_score: float
    ce_rank: int
    relevant: int = 0

    @property
    def rank_change(self) -> int:
        return self.bi_rank - self.ce_rank


@dataclass
class RerankedQueryResult:
    query: str
    candidates: List[CandidateDoc]         
    reranked: List[RerankedDoc]            
    bi_elapsed: float
    ce_elapsed: float

    @property
    def top3_ids(self) -> List[str]:
        return [r.doc_id for r in self.reranked]

    @property
    def total_latency(self) -> float:
        return self.bi_elapsed + self.ce_elapsed

def build_mock_dataset() -> pd.DataFrame:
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

class CrossEncoderReranker:
    def __init__(
        self,
        bi_model_name: str = "all-MiniLM-L6-v2",
        ce_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        collection_name: str = "ms_marco_rerank",
        top_k_bi: int = 10,
        top_k_ce: int = 3
    ):
        self.top_k_bi = top_k_bi
        self.top_k_ce = top_k_ce

        logger.info("Ініціалізація CrossEncoderReranker")
        self.df = build_mock_dataset()
        logger.info(f"Завантажено {len(self.df)} документів")

        logger.info(f"Завантаження bi-encoder '{bi_model_name}'...")
        self.bi_encoder = SentenceTransformer(bi_model_name)

        logger.info(f"Завантаження cross-encoder '{ce_model_name}'...")
        self.cross_encoder = CrossEncoder(ce_model_name)

        self.client = chromadb.Client(Settings(
            anonymized_telemetry=False,
            allow_reset=True
        ))
        self.collection = self._build_index(collection_name)
        logger.info("Ініціалізацію завершено\n")

    def _build_index(self, collection_name: str) -> chromadb.Collection:
        try:
            self.client.delete_collection(name=collection_name)
        except Exception:
            pass

        collection = self.client.create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

        logger.info("Генерація ембедінгів та індексація...")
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

    def _bi_retrieve(self, query: str) -> Tuple[List[CandidateDoc], float]:
        """bi-encoder Top-10"""
        query_emb = self.bi_encoder.encode(query).tolist()

        start = time.time()
        results = self.collection.query(
            query_embeddings=[query_emb],
            n_results=min(self.top_k_bi, len(self.df))
        )
        elapsed = time.time() - start

        candidates = []
        for i in range(len(results['ids'][0])):
            candidates.append(CandidateDoc(
                doc_id=results['ids'][0][i],
                text=results['documents'][0][i],
                bi_cosine_score=round(1 - results['distances'][0][i], 4),
                bi_rank=i + 1
            ))
        return candidates, elapsed

    def _ce_rerank(
        self,
        query: str,
        candidates: List[CandidateDoc]
    ) -> Tuple[List[RerankedDoc], float]:
        """
        Cross-encoder отримує пари [(query, doc)] та повертає raw logits.
        """
        pairs = [(query, c.text) for c in candidates]

        start = time.time()
        ce_scores = self.cross_encoder.predict(pairs)
        elapsed = time.time() - start

        relevant_ids = GOLD_LABELS.get(query, [])
        reranked_docs = []
        for candidate, score in zip(candidates, ce_scores):
            reranked_docs.append(RerankedDoc(
                doc_id=candidate.doc_id,
                text=candidate.text,
                bi_cosine_score=candidate.bi_cosine_score,
                bi_rank=candidate.bi_rank,
                ce_score=float(score),
                ce_rank=0,
                relevant=1 if candidate.doc_id in relevant_ids else 0
            ))

        # Сортування за cross-encoder score (вищий = кращий)
        reranked_docs.sort(key=lambda x: x.ce_score, reverse=True)
        for idx, doc in enumerate(reranked_docs):
            doc.ce_rank = idx + 1

        return reranked_docs[:self.top_k_ce], elapsed

    def process_query(self, query: str) -> RerankedQueryResult:
        """Повний пайплайн: bi-encoder -> cross-encoder."""
        candidates, bi_time = self._bi_retrieve(query)
        reranked, ce_time = self._ce_rerank(query, candidates)

        return RerankedQueryResult(
            query=query,
            candidates=candidates,
            reranked=reranked,
            bi_elapsed=bi_time,
            ce_elapsed=ce_time
        )

    def run_all_queries(self) -> List[RerankedQueryResult]:
        logger.info(f"\nВиконання реранкінгу Top-{self.top_k_bi}→Top-{self.top_k_ce} "
                    f"для {len(TEST_QUERIES)} запитів...\n")
        all_results = []
        for query in TEST_QUERIES:
            result = self.process_query(query)
            all_results.append(result)
            logger.info(
                f"Запит: '{query[:50]}' | "
                f"BI: {result.bi_elapsed:.4f}s | "
                f"CE: {result.ce_elapsed:.4f}s | "
                f"Latency: {result.total_latency:.4f}s"
            )
        return all_results

    def build_comparison_table(self, all_results: List[RerankedQueryResult]) -> pd.DataFrame:
        rows = []
        for res in all_results:
            for doc in res.reranked:
                rows.append({
                    'Query':          res.query,
                    'CE Rank':        doc.ce_rank,
                    'BI Rank':        doc.bi_rank,
                    'Rank Change':    doc.rank_change,
                    'Document ID':    doc.doc_id,
                    'BI Score':       doc.bi_cosine_score,
                    'CE Score':       round(doc.ce_score, 4),
                    'Relevant':       doc.relevant,
                    'Text (short)':   doc.text[:55] + '...',
                })
        return pd.DataFrame(rows)

    def print_analysis(self, all_results: List[RerankedQueryResult]):
        print("\nАНАЛІЗ РЕРАНКІНГУ: BI-ENCODER vs CROSS-ENCODER")

        bi_times, ce_times = [], []
        rank_changes_up, rank_changes_down = 0, 0

        for res in all_results:
            bi_times.append(res.bi_elapsed)
            ce_times.append(res.ce_elapsed)

            print(f"\nЗапит: '{res.query}'")
            print(f"  BI latency: {res.bi_elapsed:.4f}s | CE latency: {res.ce_elapsed:.4f}s")
            print(f"  Top-{self.top_k_ce} після реранкінгу:")

            for doc in res.reranked:
                change_str = (f"⬆ +{doc.rank_change}" if doc.rank_change > 0
                              else f"⬇ {doc.rank_change}" if doc.rank_change < 0
                              else "➡ 0")
                rel_str = "релевантний" if doc.relevant else "✖ нерелевантний"
                print(f"    CE#{doc.ce_rank} (BI#{doc.bi_rank}) {change_str:8} | "
                      f"CE={doc.ce_score:7.4f} | BI={doc.bi_cosine_score:.4f} | "
                      f"{rel_str} | {doc.doc_id}")

                if doc.rank_change > 0:
                    rank_changes_up += 1
                elif doc.rank_change < 0:
                    rank_changes_down += 1

        print(f"\nСередня latency bi-encoder:     {np.mean(bi_times):.4f}s")
        print(f"Середня latency cross-encoder:  {np.mean(ce_times):.4f}s")
        print(f"Накладні витрати CE (разів):    {np.mean(ce_times)/np.mean(bi_times):.1f}x")
        print(f"Документів піднялось у рейтингу: {rank_changes_up}")
        print(f"Документів опустилось:           {rank_changes_down}")


def main():
    reranker = CrossEncoderReranker(
        bi_model_name="all-MiniLM-L6-v2",
        ce_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
        top_k_bi=10,
        top_k_ce=3
    )

    all_results = reranker.run_all_queries()

    comparison_df = reranker.build_comparison_table(all_results)
    print("\nТАБЛИЦЯ ПОРІВНЯННЯ BI vs CROSS-ENCODER:")
    print(comparison_df.to_string(index=False))

    comparison_df.to_csv("task2.csv", index=False, encoding="utf-8-sig")
    logger.info("Результати збережено у task2.csv")

    reranker.print_analysis(all_results)


if __name__ == "__main__":
    main()