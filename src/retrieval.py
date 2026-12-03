import hashlib
import json
import logging
import re

import numpy as np

EMBEDDING_MODEL = 'BAAI/bge-small-en-v1.5'
RRF_CONSTANT = 60


def tokenize(text):
    return re.findall(r'\w+', text.casefold())


def make_chunks(corpus, size=512, overlap=100):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap,
                                               add_start_index=True)
    docs = []
    for title, text in sorted(corpus.items()):
        for chunk in splitter.create_documents([text]):
            start = chunk.metadata['start_index']
            docs.append(dict(id=str(len(docs)), title=title, text=chunk.page_content, start=start))
    return docs


def reciprocal_rank_fusion(rankings, constant=RRF_CONSTANT):

    scores = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, 1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (constant + rank)
    return sorted(scores, key=lambda x: (-scores[x], int(x)))


class Retriever:
    def __init__(self, corpus, path, chunk_size=512, overlap=100):
        import chromadb
        from rank_bm25 import BM25Okapi
        from sentence_transformers import SentenceTransformer
        self.docs = make_chunks(corpus, chunk_size, overlap)
        if not self.docs:
            raise ValueError('Empty corpus')
        self.by_id = {document['id']: document for document in self.docs}
        self.embedder = SentenceTransformer(EMBEDDING_MODEL)
        self.bm25 = BM25Okapi([tokenize(document['title'] + ' ' + document['text']) for document in self.docs])
        fingerprint = hashlib.sha256(json.dumps(
            [EMBEDDING_MODEL, 'title-prefix-v1', chunk_size, overlap, self.docs],
            ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            'corpus_' + fingerprint[:40], configuration={'hnsw': {'space': 'cosine'}},
            metadata={'fingerprint': fingerprint}, embedding_function=None)
        if self.collection.count() != len(self.docs):
            logging.info('Building ChromaDB: %d chunks', len(self.docs))
            for start in range(0, len(self.docs), 256):
                batch = self.docs[start:start + 256]
                vectors = self.embedder.encode([document['title'] + '\n' + document['text'] for document in batch],
                                               normalize_embeddings=True, show_progress_bar=False)
                self.collection.upsert(ids=[document['id'] for document in batch], embeddings=vectors.tolist(),
                                       documents=[document['text'] for document in batch],
                                       metadatas=[{'title': document['title'], 'start': document['start']} for document in batch])
                logging.info('Indexed %d/%d', min(start + 256, len(self.docs)), len(self.docs))
        if self.collection.count() != len(self.docs):
            raise RuntimeError('Chroma index count mismatch')
        logging.info('ChromaDB %s, collection=%s, count=%d', path, self.collection.name, self.collection.count())

    def search(self, query, method, k):
        if method not in ('dense', 'hybrid', 'bm25'):
            raise ValueError(f'Unknown retrieval method: {method}')
        depth = min(len(self.docs), max(10, k, 50 if method == 'hybrid' else 0))
        rankings = []
        if method in ('dense', 'hybrid'):
            vector = self.embedder.encode(['Represent this sentence for searching relevant passages: ' + query],
                                          normalize_embeddings=True, show_progress_bar=False)
            result = self.collection.query(query_embeddings=vector.tolist(), n_results=depth,
                                           include=['distances'])
            rankings.append(result['ids'][0])
        if method in ('bm25', 'hybrid'):
            indices = np.argsort(-self.bm25.get_scores(tokenize(query)), kind='stable')[:depth]
            rankings.append([self.docs[index]['id'] for index in indices])
        ranked = reciprocal_rank_fusion(rankings) if method == 'hybrid' else rankings[0]
        logging.info('Retrieve method=%s requested_k=%d ranked=%d query=%r', method, k, len(ranked), query)
        return [self.by_id[doc_id] for doc_id in ranked]


def merge_documents(first, second, limit):

    result = list(first[:limit])
    seen = {document['id'] for document in result}
    for document in second:
        if len(result) >= limit:
            break
        if document['id'] not in seen:
            result.append(document)
            seen.add(document['id'])
    return result
