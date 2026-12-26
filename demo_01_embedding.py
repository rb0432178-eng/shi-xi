"""Demo 1：Embedding 基础"""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")

# 将项目根目录加入 sys.path，避免与顶层 `services`/`core` 模块重名
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.rag.embeddings import EmbeddingModel

# 1. 加载模型
model = EmbeddingModel()

# 2. 准备文本
texts = [
    "苹果是一种水果",
    "香蕉也是一种水果",
    "汽车是交通工具",
    "退换货需要提供订单号",
    "订单状态可以在官网查询",
]

# 3. 向量化
embeddings = model.encode(texts)
print(f"向量维度：{embeddings.shape}")

# 4. 输出相似度矩阵
print("\n相似度矩阵：")
print(" " * 8, end="")
for i in range(len(texts)):
    print(f"  文本{i+1}", end="")
print()

for i in range(len(texts)):
    print(f"文本{i+1}: ", end="")
    for j in range(len(texts)):
        sim = model.similarity(embeddings[i], embeddings[j])
        print(f"  {sim:.2f} ", end="")
    print()
