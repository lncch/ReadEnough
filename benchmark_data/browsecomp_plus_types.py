from __future__ import annotations

from typing import TypedDict


class BrowseCompConfig(TypedDict):
    n: int
    seed: int
    documents_per_query: int


class ServerConfig(TypedDict):
    cache_dir: str


class PathsConfig(TypedDict):
    data_dir: str


class BenchmarksConfig(TypedDict):
    browsecomp_plus: BrowseCompConfig


class Config(TypedDict):
    server: ServerConfig
    paths: PathsConfig
    benchmarks: BenchmarksConfig


class EncryptedDocument(TypedDict):
    docid: str
    text: str
    url: str


class Document(TypedDict):
    docid: str
    text: str


class QueryRow(TypedDict):
    query_id: str
    query: str
    answer: str
    evidence_docs: list[EncryptedDocument]
    gold_docs: list[EncryptedDocument]
    negative_docs: list[EncryptedDocument]


class CorpusDocument(TypedDict):
    docid: str
    text: str
    url: str


class BuiltRow(TypedDict):
    id: str
    bucket: int
    question: str
    answer: str
    answer_type: str
    construction: str
    build_id: str
    n_documents: int
    n_evidence: int
    n_negatives: int
    document_ids: list[str]
    evidence_char_starts: list[int]
    context: str
    n_chars: int
    task_shape: str
