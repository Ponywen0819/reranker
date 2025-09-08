#!/usr/bin/env python3
"""
統一的Reranker實驗腳本
支援多種reranker模型的評估和比較
"""

import json
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import time


@dataclass
class QueryResult:
    """查詢結果數據類"""
    question: str
    answers: List[str]
    scores: Optional[List[float]] = None
    reranked_answers: Optional[List[str]] = None


class BaseReranker(ABC):
    """基礎Reranker抽象類，所有reranker模型都需要繼承此類"""
    
    def __init__(self, name: str):
        self.name = name
    
    @abstractmethod
    def rerank(self, query: str, documents: List[str]) -> List[Tuple[str, float]]:
        """
        重新排序文檔
        
        Args:
            query: 查詢問題
            documents: 候選文檔列表
            
        Returns:
            List of (document, score) tuples, sorted by relevance score desc
        """
        pass
    
    @abstractmethod
    def load_model(self) -> None:
        """加載模型"""
        pass


class DummyReranker(BaseReranker):
    """示例Reranker實現 - 可以替換為實際模型"""
    
    def __init__(self):
        super().__init__("DummyReranker")
        self.model_loaded = False
    
    def load_model(self) -> None:
        """加載模型（示例實現）"""
        logging.info(f"Loading {self.name} model...")
        time.sleep(1)  # 模擬加載時間
        self.model_loaded = True
        logging.info(f"{self.name} model loaded successfully")
    
    def rerank(self, query: str, documents: List[str]) -> List[Tuple[str, float]]:
        """簡單的基於長度的重排序示例"""
        if not self.model_loaded:
            self.load_model()
        
        # 簡單示例：根據文檔長度給分
        scored_docs = []
        for doc in documents:
            score = len(doc) / 100.0  # 簡單的評分邏輯
            scored_docs.append((doc, score))
        
        # 按分數降序排序
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return scored_docs


class ExperimentConfig:
    """實驗配置類"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.data_path = "pid_map_content.json"
        self.output_dir = "experiment_results"
        self.metrics = ["precision@1", "precision@3", "mrr", "ndcg@3"]
        self.sample_size = None  # None表示使用全部數據
        
        if config_path and Path(config_path).exists():
            self.load_config(config_path)
    
    def load_config(self, config_path: str):
        """從配置文件加載設定"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = json.load(f)
            self.__dict__.update(config)


class MetricsCalculator:
    """評估指標計算器"""
    
    @staticmethod
    def precision_at_k(relevant_docs: List[str], retrieved_docs: List[str], k: int) -> float:
        """計算Precision@K"""
        if k <= 0 or len(retrieved_docs) == 0:
            return 0.0
        
        top_k = retrieved_docs[:k]
        relevant_count = sum(1 for doc in top_k if doc in relevant_docs)
        return relevant_count / min(k, len(retrieved_docs))
    
    @staticmethod
    def mrr(relevant_docs: List[str], retrieved_docs: List[str]) -> float:
        """計算Mean Reciprocal Rank"""
        for i, doc in enumerate(retrieved_docs, 1):
            if doc in relevant_docs:
                return 1.0 / i
        return 0.0
    
    @staticmethod
    def ndcg_at_k(relevant_docs: List[str], retrieved_docs: List[str], k: int) -> float:
        """計算NDCG@K（簡化版本）"""
        if k <= 0 or len(retrieved_docs) == 0:
            return 0.0
        
        dcg = 0.0
        idcg = sum(1.0 / (i + 1) for i in range(min(k, len(relevant_docs))))
        
        for i, doc in enumerate(retrieved_docs[:k]):
            if doc in relevant_docs:
                dcg += 1.0 / (i + 2)  # i+2 because log2(i+2) for i starting from 0
        
        return dcg / idcg if idcg > 0 else 0.0


class RerankerExperiment:
    """主實驗類"""
    
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.metrics_calculator = MetricsCalculator()
        self.rerankers: List[BaseReranker] = []
        self.data: Dict[str, List[Dict]] = {}
        
        # 設置日誌
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
        
        # 創建輸出目錄
        Path(self.config.output_dir).mkdir(exist_ok=True)
    
    def load_data(self) -> None:
        """加載實驗數據"""
        self.logger.info(f"Loading data from {self.config.data_path}")
        
        with open(self.config.data_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        total_queries = len(self.data)
        self.logger.info(f"Loaded {total_queries} queries")
        
        if self.config.sample_size and self.config.sample_size < total_queries:
            # 取樣數據
            import random
            keys = list(self.data.keys())
            sampled_keys = random.sample(keys, self.config.sample_size)
            self.data = {k: self.data[k] for k in sampled_keys}
            self.logger.info(f"Sampled {self.config.sample_size} queries for experiment")
    
    def add_reranker(self, reranker: BaseReranker) -> None:
        """添加reranker模型到實驗中"""
        self.rerankers.append(reranker)
        self.logger.info(f"Added reranker: {reranker.name}")
    
    def run_experiment(self) -> Dict[str, Dict[str, float]]:
        """運行實驗"""
        if not self.data:
            self.load_data()
        
        if not self.rerankers:
            self.logger.warning("No rerankers added to experiment")
            return {}
        
        results = {}
        
        for reranker in self.rerankers:
            self.logger.info(f"Running experiment with {reranker.name}")
            reranker_results = self._evaluate_reranker(reranker)
            results[reranker.name] = reranker_results
            
            # 輸出當前結果
            self._log_results(reranker.name, reranker_results)
        
        # 保存詳細結果
        self._save_results(results)
        return results
    
    def _evaluate_reranker(self, reranker: BaseReranker) -> Dict[str, float]:
        """評估單個reranker"""
        all_metrics = {metric: [] for metric in self.config.metrics}
        
        for query_id, query_data_list in self.data.items():
            for query_data in query_data_list:
                question = query_data['question']
                ground_truth = query_data['answers']
                
                # 使用reranker重新排序
                reranked_results = reranker.rerank(question, ground_truth)
                reranked_docs = [doc for doc, _ in reranked_results]
                
                # 計算各種指標
                for metric in self.config.metrics:
                    if metric == "precision@1":
                        score = self.metrics_calculator.precision_at_k(ground_truth, reranked_docs, 1)
                    elif metric == "precision@3":
                        score = self.metrics_calculator.precision_at_k(ground_truth, reranked_docs, 3)
                    elif metric == "mrr":
                        score = self.metrics_calculator.mrr(ground_truth, reranked_docs)
                    elif metric == "ndcg@3":
                        score = self.metrics_calculator.ndcg_at_k(ground_truth, reranked_docs, 3)
                    else:
                        continue
                    
                    all_metrics[metric].append(score)
        
        # 計算平均值
        avg_metrics = {}
        for metric, scores in all_metrics.items():
            avg_metrics[metric] = sum(scores) / len(scores) if scores else 0.0
        
        return avg_metrics
    
    def _log_results(self, reranker_name: str, results: Dict[str, float]) -> None:
        """輸出結果到日誌"""
        self.logger.info(f"\n=== Results for {reranker_name} ===")
        for metric, score in results.items():
            self.logger.info(f"{metric}: {score:.4f}")
        self.logger.info("=" * 40)
    
    def _save_results(self, results: Dict[str, Dict[str, float]]) -> None:
        """保存結果到文件"""
        output_file = Path(self.config.output_dir) / "experiment_results.json"
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"Results saved to {output_file}")
        
        # 也創建一個易讀的報告
        report_file = Path(self.config.output_dir) / "experiment_report.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("Reranker Experiment Report\n")
            f.write("=" * 50 + "\n\n")
            
            for reranker_name, metrics in results.items():
                f.write(f"Model: {reranker_name}\n")
                f.write("-" * 30 + "\n")
                for metric, score in metrics.items():
                    f.write(f"{metric:<15}: {score:.4f}\n")
                f.write("\n")
        
        self.logger.info(f"Report saved to {report_file}")


def main():
    """主函數 - 示例用法"""
    # 創建實驗配置
    config = ExperimentConfig()
    
    # 創建實驗實例
    experiment = RerankerExperiment(config)
    
    # 添加reranker模型（這裡使用示例模型）
    dummy_reranker = DummyReranker()
    experiment.add_reranker(dummy_reranker)
    
    # TODO: 添加更多reranker模型
    # experiment.add_reranker(YourCustomReranker())
    
    # 運行實驗
    results = experiment.run_experiment()
    
    # 輸出最終比較
    print("\n=== Final Comparison ===")
    for model_name, metrics in results.items():
        print(f"\n{model_name}:")
        for metric, score in metrics.items():
            print(f"  {metric}: {score:.4f}")


if __name__ == "__main__":
    main()