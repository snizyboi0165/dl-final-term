"""RAG tool: query ChromaDB knowledge base for hate terms and symbols."""
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pathlib import Path
from typing import Optional

class RAGTool:
    COLLECTION_NAME = 'hate_knowledge'
    EMBED_MODEL = 'all-MiniLM-L6-v2'

    def __init__(self, chroma_dir: str | Path):
        self.chroma_dir = Path(chroma_dir)
        self._collection = None

    def _load(self):
        emb_fn = SentenceTransformerEmbeddingFunction(model_name=self.EMBED_MODEL)
        client = chromadb.PersistentClient(path=str(self.chroma_dir))
        self._collection = client.get_collection(
            name=self.COLLECTION_NAME,
            embedding_function=emb_fn,
        )

    def search(self, query: str, n_results: int = 3) -> list[dict]:
        """Query knowledge base. Returns list of {term, description, category, relevance_score}."""
        if not query or not query.strip():
            return []
        if self._collection is None:
            self._load()
        results = self._collection.query(
            query_texts=[query],
            n_results=min(n_results, self._collection.count()),
            include=['documents', 'metadatas', 'distances'],
        )
        output = []
        for doc, meta, dist in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0],
        ):
            # Convert L2 distance to relevance score [0,1]
            relevance = max(0.0, 1.0 - dist / 2.0)
            term_colon = doc.find(':')
            description = doc[term_colon + 2:] if term_colon != -1 else doc
            output.append({
                'term': meta.get('term', ''),
                'category': meta.get('category', ''),
                'description': description,
                'relevance': round(relevance, 3),
            })
        return output

    def get_context_string(self, query: str, n_results: int = 3) -> str:
        """Return RAG results as a formatted string for LLM prompting."""
        hits = self.search(query, n_results)
        if not hits:
            return 'No relevant cultural context found.'
        lines = [f"- [{h['category']}] {h['term']}: {h['description']} (relevance={h['relevance']})" for h in hits]
        return '\n'.join(lines)
