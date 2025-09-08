# Reranker實驗框架

這是一個統一的reranker實驗框架，可以輕鬆添加新的reranker模型進行比較實驗。

## 文件結構

- `reranker_experiment.py` - 主實驗腳本
- `experiment_config.json` - 實驗配置文件
- `pid_map_content.json` - 實驗數據文件

## 快速開始

### 基本用法

```python
from reranker_experiment import RerankerExperiment, ExperimentConfig, BaseReranker

# 創建配置
config = ExperimentConfig("experiment_config.json")

# 創建實驗
experiment = RerankerExperiment(config)

# 添加你的reranker模型
experiment.add_reranker(YourReranker())

# 運行實驗
results = experiment.run_experiment()
```

### 運行示例實驗

```bash
python reranker_experiment.py
```

## 添加新的Reranker模型

要添加新的reranker模型，需要繼承`BaseReranker`類：

```python
class YourCustomReranker(BaseReranker):
    def __init__(self):
        super().__init__("YourModelName")
        # 初始化你的模型
        
    def load_model(self):
        # 加載模型的代碼
        pass
        
    def rerank(self, query: str, documents: List[str]) -> List[Tuple[str, float]]:
        # 重排序邏輯
        # 返回 [(document, score), ...] 按分數降序排列
        pass
```

### 實際模型示例

```python
# 使用Sentence-BERT的例子
class SentenceBertReranker(BaseReranker):
    def __init__(self):
        super().__init__("SentenceBERT")
        self.model = None
        
    def load_model(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer('your-model-name')
        
    def rerank(self, query: str, documents: List[str]) -> List[Tuple[str, float]]:
        query_embedding = self.model.encode([query])
        doc_embeddings = self.model.encode(documents)
        
        scores = self.model.similarity(query_embedding, doc_embeddings)[0]
        
        scored_docs = list(zip(documents, scores.tolist()))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        return scored_docs
```

## 配置選項

在 `experiment_config.json` 中可以配置：

- `data_path`: 數據文件路徑
- `output_dir`: 結果輸出目錄
- `metrics`: 評估指標列表
- `sample_size`: 採樣大小（null表示使用全部數據）

## 評估指標

支持的評估指標：

- `precision@1`: 前1個結果的準確率
- `precision@3`: 前3個結果的準確率  
- `mrr`: Mean Reciprocal Rank
- `ndcg@3`: Normalized Discounted Cumulative Gain at 3

## 輸出結果

實驗完成後會生成：

- `experiment_results.json`: 詳細的JSON格式結果
- `experiment_report.txt`: 易讀的文本報告

## 擴展功能

框架設計為可擴展的，你可以：

1. 添加新的評估指標到 `MetricsCalculator` 類
2. 修改數據加載邏輯以支持不同格式
3. 添加更多配置選項
4. 實現批量處理或並行計算