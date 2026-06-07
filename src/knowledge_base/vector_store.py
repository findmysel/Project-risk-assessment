"""
向量存储模块

论文依据:
"使用Sentence-Transformers工具将知识库文档转换为语义向量，
具体采用all-MiniLM-L6-v2预训练模型，该模型在保持较高语义表达能力的同时，
具有较小的模型体积和较快的推理速度"

使用ChromaDB作为向量数据库，构建HNSW索引
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from pathlib import Path


class VectorStore:
    """
    向量存储类
    
    功能:
    - 文档向量化
    - 向量存储和检索
    - HNSW索引构建
    """
    
    def __init__(self, 
                 collection_name: str = "copper_risk_kb",
                 persist_directory: str = "./chroma_db",
                 model_name: str = "all-MiniLM-L6-v2"):
        """
        初始化向量存储
        
        Args:
            collection_name: 集合名称
            persist_directory: 持久化目录
            model_name: 预训练模型名称
        """
        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.model_name = model_name
        
        # 初始化embedding模型
        print(f"加载embedding模型: {model_name}...")
        from sentence_transformers import SentenceTransformer
        self.embedding_model = SentenceTransformer(model_name)
        print(f"[OK] 模型加载完成")
        
        # 初始化ChromaDB
        print(f"初始化ChromaDB...")
        import chromadb
        from chromadb.config import Settings
        
        self.client = chromadb.Client(Settings(
            persist_directory=persist_directory,
            anonymized_telemetry=False
        ))
        
        # 获取或创建集合
        try:
            self.collection = self.client.get_collection(name=collection_name)
            print(f"[OK] 已加载现有集合: {collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}  # 使用余弦相似度
            )
            print(f"[OK] 已创建新集合: {collection_name}")
        
        self.chunk_size = 512  # 文本分块大小
        self.chunk_overlap = 50  # 分块重叠
        
    def chunk_text(self, text: str, metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        将文本分块
        
        论文要求: 18,534个向量分块
        
        Args:
            text: 输入文本
            metadata: 元数据
            
        Returns:
            分块列表
        """
        chunks = []
        
        # 简单的滑动窗口分块
        words = text.split()
        
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = ' '.join(chunk_words)
            
            if len(chunk_text.strip()) > 0:
                chunk_metadata = metadata.copy() if metadata else {}
                chunk_metadata['chunk_index'] = len(chunks)
                chunk_metadata['start_word'] = i
                chunk_metadata['end_word'] = i + len(chunk_words)
                
                chunks.append({
                    'text': chunk_text,
                    'metadata': chunk_metadata
                })
        
        return chunks
    
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        将文本转换为向量
        
        Args:
            texts: 文本列表
            
        Returns:
            向量矩阵
        """
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        return embeddings
    
    def add_documents(self, 
                     documents: List[Dict[str, Any]],
                     batch_size: int = 100) -> int:
        """
        添加文档到向量库
        
        Args:
            documents: 文档列表，每个文档包含'text'和'metadata'
            batch_size: 批处理大小
            
        Returns:
            添加的文档数量
        """
        total_added = 0
        
        print(f"\n开始添加 {len(documents)} 个文档...")
        
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            
            # 提取文本和元数据
            texts = [doc['text'] for doc in batch]
            metadatas = [doc.get('metadata', {}) for doc in batch]
            
            # 生成ID
            ids = [f"doc_{total_added + j}" for j in range(len(batch))]
            
            # 向量化
            embeddings = self.embed_texts(texts)
            
            # 添加到ChromaDB
            self.collection.add(
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            total_added += len(batch)
            print(f"  已添加: {total_added}/{len(documents)}")
        
        print(f"[OK] 完成！共添加 {total_added} 个文档")
        return total_added
    
    def search(self, 
              query: str, 
              top_k: int = 10,
              filter_metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        语义检索
        
        论文要求: 
        - 查询延迟 < 50ms
        - Top-10召回率 > 91.3%
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            filter_metadata: 元数据过滤条件
            
        Returns:
            检索结果列表
        """
        import time
        start_time = time.time()
        
        # 向量化查询
        query_embedding = self.embedding_model.encode([query])[0]
        
        # 检索
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            where=filter_metadata
        )
        
        # 计算延迟
        latency_ms = (time.time() - start_time) * 1000
        
        # 格式化结果
        formatted_results = []
        
        if results['documents'] and len(results['documents']) > 0:
            for i in range(len(results['documents'][0])):
                formatted_results.append({
                    'id': results['ids'][0][i],
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                    'distance': results['distances'][0][i] if results['distances'] else None,
                    'score': 1 - results['distances'][0][i] if results['distances'] else None
                })
        
        return {
            'results': formatted_results,
            'latency_ms': latency_ms,
            'query': query,
            'top_k': top_k
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取向量库统计信息
        
        Returns:
            统计信息字典
        """
        count = self.collection.count()
        
        return {
            'collection_name': self.collection_name,
            'total_documents': count,
            'model_name': self.model_name,
            'embedding_dim': self.embedding_model.get_sentence_embedding_dimension(),
            'persist_directory': self.persist_directory
        }
    
    def clear(self):
        """清空向量库"""
        # 删除集合
        self.client.delete_collection(name=self.collection_name)
        
        # 重新创建
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        print(f"[OK] 已清空集合: {self.collection_name}")


# 示例使用
if __name__ == "__main__":
    # 创建向量存储
    vector_store = VectorStore(
        collection_name="test_collection",
        persist_directory="./test_chroma_db"
    )
    
    # 准备测试文档
    test_documents = [
        {
            'text': '铜矿开采需要严格遵守安全生产规范，确保作业人员的生命安全。',
            'metadata': {'source': 'safety_manual', 'category': 'safety'}
        },
        {
            'text': '铜价波动受全球经济形势、供需关系和地缘政治等多种因素影响。',
            'metadata': {'source': 'market_analysis', 'category': 'market'}
        },
        {
            'text': '环保合规是铜矿企业可持续发展的重要保障，需要加强废水废气处理。',
            'metadata': {'source': 'env_policy', 'category': 'environment'}
        },
        {
            'text': '先进的选矿技术可以提高铜矿石的品位和回收率，降低生产成本。',
            'metadata': {'source': 'tech_guide', 'category': 'technology'}
        },
        {
            'text': '铜矿资源储量评估需要综合考虑地质条件、矿石品位和开采难度。',
            'metadata': {'source': 'resource_report', 'category': 'resource'}
        }
    ]
    
    # 添加文档
    print("\n" + "="*80)
    print("测试向量存储")
    print("="*80)
    
    added_count = vector_store.add_documents(test_documents)
    
    # 获取统计信息
    stats = vector_store.get_stats()
    print(f"\n向量库统计:")
    print(f"  集合名称: {stats['collection_name']}")
    print(f"  文档数量: {stats['total_documents']}")
    print(f"  模型: {stats['model_name']}")
    print(f"  向量维度: {stats['embedding_dim']}")
    
    # 测试检索
    print(f"\n" + "="*80)
    print("测试语义检索")
    print("="*80)
    
    queries = [
        "如何确保铜矿开采的安全？",
        "铜价受哪些因素影响？",
        "铜矿环保要求有哪些？"
    ]
    
    for query in queries:
        print(f"\n查询: {query}")
        search_results = vector_store.search(query, top_k=3)
        
        print(f"  延迟: {search_results['latency_ms']:.2f}ms")
        print(f"  结果:")
        
        for i, result in enumerate(search_results['results'], 1):
            print(f"    {i}. [相似度: {result['score']:.4f}] {result['text'][:50]}...")
            print(f"       类别: {result['metadata'].get('category', 'N/A')}")
    
    print(f"\n" + "="*80)
    print("[OK] 向量存储测试完成")
    print("="*80)
