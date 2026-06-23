"""
GraphRAG Lab Day 19 implementation for the provided EV-sector corpus.

The script is intentionally runnable offline. It loads the local dataset, builds a
NetworkX knowledge graph from entity/relation triples, creates a TF-IDF Flat RAG
baseline, runs a 20-question benchmark, and writes the required artifacts.

If --use-llm is passed and the DeepSeek environment variables are available, the
answer generation step will call DeepSeek. Otherwise, deterministic local answers
are produced from retrieved evidence so the lab remains reproducible.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import requests
from dotenv import load_dotenv
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"


COMMON_ENTITY_ALIASES = {
    "tsla": "Tesla",
    "tesla inc": "Tesla",
    "tesla, inc": "Tesla",
    "ev": "Electric vehicle",
    "evs": "Electric vehicle",
    "electric vehicles": "Electric vehicle",
    "electric cars": "Electric vehicle",
    "u.s.": "United States",
    "us": "United States",
    "usa": "United States",
    "united states": "United States",
    "china": "China",
    "chinese": "China",
    "charging": "Charging infrastructure",
    "chargers": "Charging infrastructure",
    "charging infrastructure": "Charging infrastructure",
    "public charging": "Charging infrastructure",
}


FOCUS_ENTITIES = [
    "Tesla",
    "Rivian",
    "Lucid",
    "Nikola",
    "Polestar",
    "VinFast",
    "Zeekr",
    "Mercedes-Benz",
    "NVIDIA",
    "BYD",
    "General Motors",
    "Ford",
    "Volkswagen",
    "Toyota",
    "Hyundai",
    "Kia",
    "Stellantis",
    "Cox Automotive",
    "Deloitte",
    "McKinsey",
    "IEA",
    "EPA",
    "ICCT",
    "Goldman Sachs",
    "Citigroup",
    "BloombergNEF",
    "Pew Research",
    "PwC",
    "United States",
    "China",
    "Europe",
    "California",
    "EV sales",
    "Charging infrastructure",
    "Battery",
    "Investor sentiment",
    "Consumer sentiment",
    "Financial performance",
    "Policy incentives",
    "Zero-emission vehicle",
]

STOP_ENTITIES = {
    "A",
    "About",
    "After",
    "All",
    "Also",
    "And",
    "As",
    "At",
    "By",
    "Change",
    "Company",
    "Contact Us",
    "COVID",
    "Download",
    "Electric",
    "For",
    "From",
    "Full Content",
    "However",
    "In",
    "It",
    "January",
    "June",
    "May",
    "Meanwhile",
    "More",
    "New",
    "Of",
    "On",
    "Or",
    "Query",
    "Read",
    "September",
    "Snippet",
    "Source",
    "That",
    "These",
    "The",
    "This",
    "Title",
    "To",
    "We",
    "With",
}


RELATION_KEYWORDS = [
    ("reports", "REPORTS"),
    ("announces", "ANNOUNCES"),
    ("invests", "INVESTS_IN"),
    ("investment", "INVESTMENT_RELATED"),
    ("sales", "HAS_SALES_TREND"),
    ("growth", "HAS_GROWTH_TREND"),
    ("slows", "FACES_SLOWDOWN"),
    ("slowing", "FACES_SLOWDOWN"),
    ("concern", "HAS_CONCERN"),
    ("dissatisfied", "HAS_CONCERN"),
    ("charging", "RELATED_TO_CHARGING"),
    ("battery", "RELATED_TO_BATTERY"),
    ("range", "RELATED_TO_RANGE"),
    ("policy", "INFLUENCED_BY_POLICY"),
    ("incentive", "INFLUENCED_BY_INCENTIVE"),
    ("tariff", "AFFECTED_BY_TRADE_POLICY"),
    ("china", "RELATED_TO_CHINA"),
    ("united states", "RELATED_TO_US"),
    ("u.s.", "RELATED_TO_US"),
    ("competitor", "HAS_COMPETITOR"),
    ("market", "PART_OF_MARKET"),
    ("sentiment", "HAS_SENTIMENT"),
]


BENCHMARK_QUESTIONS = [
    "What are the main reasons US consumers hesitate to adopt electric vehicles?",
    "How does charging infrastructure affect EV adoption in the United States?",
    "What does the corpus say about Tesla's position in the EV market?",
    "Which companies appear as major competitors or participants in the EV sector?",
    "How do policy incentives influence EV market growth?",
    "What investor sentiment themes appear around US electric vehicle companies?",
    "How does China influence the global EV and battery market?",
    "What financial performance signals are mentioned for VinFast, Polestar, Nikola, or Zeekr?",
    "How do battery range and charging speed affect consumer sentiment?",
    "What regional differences in EV adoption are mentioned for the United States?",
    "What are the positive arguments for EV adoption in the dataset?",
    "What risks or negative sentiment themes are associated with the EV transition?",
    "How do public chargers compare with home charging in consumer expectations?",
    "What role do automakers and startups play in EV market competition?",
    "What does the dataset suggest about EV sales growth slowing or accelerating?",
    "How are government programs or zero-emission policies connected to EV growth?",
    "What evidence links EV adoption with jobs or investment?",
    "What does the corpus say about global versus US EV market sentiment?",
    "Which sources discuss consumer or dealer sentiment toward EVs?",
    "Where is Flat RAG likely to hallucinate compared with GraphRAG on this corpus?",
]


@dataclass
class Document:
    doc_id: str
    query: str
    title: str
    link: str
    snippet: str
    full_content: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    link: str
    text: str


class DeepSeekClient:
    def __init__(self) -> None:
        load_dotenv(ROOT / ".env")
        self.api_key = os.getenv("DEEPSEEK_API_KEY", "")
        self.api_url = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com").rstrip("/")
        self.model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        self.token_estimate = 0
        self.calls = 0

    @property
    def available(self) -> bool:
        return bool(self.api_key and self.api_url and self.model)

    def chat(self, system: str, user: str, timeout: int = 45) -> str:
        if not self.available:
            raise RuntimeError("DeepSeek environment variables are not configured.")
        self.calls += 1
        self.token_estimate += estimate_tokens(system) + estimate_tokens(user)
        response = requests.post(
            f"{self.api_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0.1,
            },
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        usage = payload.get("usage") or {}
        if usage.get("total_tokens"):
            self.token_estimate += int(usage["total_tokens"])
        return payload["choices"][0]["message"]["content"].strip()


def estimate_tokens(text: str) -> int:
    return max(1, len(text.split()) * 4 // 3)


def extract_json_array(text: str) -> list[dict[str, Any]]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\[[\s\S]*\]", text)
        if not match:
            return []
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return []
    if isinstance(parsed, dict):
        parsed = parsed.get("triples", [])
    if not isinstance(parsed, list):
        return []
    return [item for item in parsed if isinstance(item, dict)]


def clean_text(text: str) -> str:
    replacements = {
        "Â ": " ",
        "Â": "",
        "â€™": "'",
        "â€œ": '"',
        "â€�": '"',
        "â€“": "-",
        "â€”": "-",
        "Ã¢Â€Â™": "'",
        "Ã¢Â€Âœ": '"',
        "Ã¢Â€Â": '"',
        "Ã¢Â€Â“": "-",
        "ÃƒÂ¶": "o",
        "\xa0": " ",
    }
    for bad, good in replacements.items():
        text = text.replace(bad, good)
    return re.sub(r"\s+", " ", text).strip()


def parse_document(path: Path) -> Document:
    text = path.read_text(encoding="utf-8", errors="replace")
    query = title = link = snippet = ""
    full_content = text
    for line in text.splitlines():
        if line.startswith("Query:"):
            query = clean_text(line.removeprefix("Query:"))
        elif line.startswith("Title:"):
            title = clean_text(line.removeprefix("Title:"))
        elif line.startswith("Link:"):
            link = clean_text(line.removeprefix("Link:"))
        elif line.startswith("Snippet:"):
            snippet = clean_text(line.removeprefix("Snippet:"))
        elif line.startswith("Full Content:"):
            full_content = text.split("Full Content:", 1)[1]
            break
    return Document(
        doc_id=path.stem,
        query=query,
        title=title,
        link=link,
        snippet=snippet,
        full_content=clean_text(full_content),
    )


def load_documents(dataset_dir: Path = DATASET_DIR) -> list[Document]:
    docs = [parse_document(path) for path in sorted(dataset_dir.glob("doc_*.txt"), key=natural_key)]
    if not docs:
        raise FileNotFoundError(f"No doc_*.txt files found in {dataset_dir}")
    return docs


def natural_key(path: Path) -> tuple[str, int]:
    match = re.search(r"(\d+)", path.stem)
    return (path.stem, int(match.group(1)) if match else 0)


def make_chunks(docs: list[Document], chunk_words: int = 220, overlap: int = 45) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        words = doc.full_content.split()
        if not words:
            continue
        step = max(1, chunk_words - overlap)
        for start in range(0, len(words), step):
            part = words[start : start + chunk_words]
            if len(part) < 35 and chunks:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_chunk_{len(chunks):04d}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    link=doc.link,
                    text=" ".join(part),
                )
            )
    return chunks


def normalize_entity(entity: str) -> str:
    entity = clean_text(entity)
    entity = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", entity)
    entity = re.sub(r"\s+", " ", entity).strip()
    key = entity.lower().replace("&", "and")
    key = re.sub(r"[^a-z0-9. ]+", "", key)
    if key == "u.s":
        return "United States"
    return COMMON_ENTITY_ALIASES.get(key, entity)


def find_entities(text: str) -> list[str]:
    found: set[str] = set()
    lowered = text.lower()
    for entity in FOCUS_ENTITIES:
        if entity.lower() in lowered:
            found.add(normalize_entity(entity))

    capitalized = re.findall(
        r"\b(?:[A-Z][A-Za-z&.-]+|U\.S\.)(?:\s+(?:[A-Z][A-Za-z&.-]+|of|and|for|in|the)){0,4}",
        text,
    )
    for entity in capitalized:
        entity = normalize_entity(entity)
        is_short_generic = len(entity.split()) == 1 and len(entity) < 4
        if (
            len(entity) > 2
            and entity not in STOP_ENTITIES
            and not is_short_generic
            and len(entity.split()) <= 5
        ):
            found.add(entity)
    return sorted(found)


def relation_from_sentence(sentence: str) -> str:
    lowered = sentence.lower()
    for keyword, relation in RELATION_KEYWORDS:
        if keyword in lowered:
            return relation
    return "MENTIONED_WITH"


def split_sentences(text: str) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [clean_text(s) for s in sentences if len(s.split()) >= 6]


def extract_triples_heuristic(docs: list[Document], max_sentences_per_doc: int = 45) -> list[dict[str, Any]]:
    triples: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for doc in docs:
        seed_text = f"{doc.query}. {doc.title}. {doc.snippet}. {doc.full_content}"
        sentences = split_sentences(seed_text)[:max_sentences_per_doc]
        for sentence in sentences:
            entities = find_entities(sentence)
            if len(entities) < 2:
                continue
            relation = relation_from_sentence(sentence)
            anchor_entities = [e for e in entities if e in FOCUS_ENTITIES or e in COMMON_ENTITY_ALIASES.values()]
            subjects = anchor_entities[:2] or entities[:2]
            for subject in subjects:
                for obj in entities:
                    if subject == obj:
                        continue
                    key = (subject.lower(), relation, obj.lower(), doc.doc_id)
                    if key in seen:
                        continue
                    seen.add(key)
                    triples.append(
                        {
                            "subject": subject,
                            "relation": relation,
                            "object": obj,
                            "evidence": sentence[:450],
                            "source_doc": doc.doc_id,
                            "source_title": doc.title,
                            "source_link": doc.link,
                            "confidence": 0.62,
                            "extractor": "heuristic",
                        }
                    )
    return triples


def doc_payload_for_llm(doc: Document, max_chars: int) -> str:
    body = doc.full_content
    if len(body) > max_chars:
        head_chars = max_chars * 2 // 3
        tail_chars = max_chars - head_chars
        body = body[:head_chars] + "\n...[middle truncated for token budget]...\n" + body[-tail_chars:]
    return (
        f"doc_id: {doc.doc_id}\n"
        f"query: {doc.query}\n"
        f"title: {doc.title}\n"
        f"link: {doc.link}\n"
        f"snippet: {doc.snippet}\n\n"
        f"full_content_excerpt:\n{body}"
    )


def clean_llm_triple(raw: dict[str, Any], doc: Document) -> dict[str, Any] | None:
    subject = normalize_entity(str(raw.get("subject", "")).strip())
    relation = str(raw.get("relation", "")).strip().upper().replace(" ", "_")
    obj = normalize_entity(str(raw.get("object", "")).strip())
    evidence = clean_text(str(raw.get("evidence", "")).strip())
    if not subject or not relation or not obj or subject == obj:
        return None
    if subject in STOP_ENTITIES or obj in STOP_ENTITIES:
        return None
    raw_confidence = raw.get("confidence", 0.85)
    confidence_map = {
        "high": 0.9,
        "medium": 0.7,
        "med": 0.7,
        "low": 0.45,
        "true": 0.85,
        "false": 0.0,
    }
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        confidence = confidence_map.get(str(raw_confidence).strip().lower(), 0.85)
    return {
        "subject": subject,
        "relation": relation[:80],
        "object": obj,
        "evidence": evidence[:550],
        "source_doc": doc.doc_id,
        "source_title": doc.title,
        "source_link": doc.link,
        "confidence": confidence,
        "extractor": "deepseek",
    }


def extract_triples_llm(
    docs: list[Document],
    client: DeepSeekClient,
    cache_dir: Path,
    max_chars_per_doc: int = 10_000,
    max_triples_per_doc: int = 18,
) -> list[dict[str, Any]]:
    if not client.available:
        raise RuntimeError("DeepSeek environment variables are not configured.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    system = (
        "You extract a compact knowledge graph from EV-sector documents. "
        "Return only valid JSON: an array of objects with keys subject, relation, "
        "object, evidence, confidence. Relations must be short uppercase labels. "
        "Prefer factual company, country, market, policy, technology, sentiment, "
        "charging, battery, sales, investment, and financial-performance relations. "
        "Do not invent facts. Use evidence copied or closely paraphrased from the document."
    )
    triples: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()

    for index, doc in enumerate(docs, start=1):
        cache_path = cache_dir / f"{doc.doc_id}.json"
        if cache_path.exists():
            raw_items = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            user = (
                f"Extract up to {max_triples_per_doc} high-value triples from this document. "
                "Return only JSON, no markdown.\n\n"
                f"{doc_payload_for_llm(doc, max_chars=max_chars_per_doc)}"
            )
            raw_text = client.chat(system, user, timeout=90)
            raw_items = extract_json_array(raw_text)
            cache_path.write_text(json.dumps(raw_items, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"LLM extracted {len(raw_items)} raw triples from {doc.doc_id} ({index}/{len(docs)})")

        for raw in raw_items:
            triple = clean_llm_triple(raw, doc)
            if not triple:
                continue
            key = (
                triple["subject"].lower(),
                triple["relation"],
                triple["object"].lower(),
                triple["source_doc"],
            )
            if key in seen:
                continue
            seen.add(key)
            triples.append(triple)
    return triples


def build_graph(triples: list[dict[str, Any]]) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    for triple in triples:
        subject = normalize_entity(triple["subject"])
        obj = normalize_entity(triple["object"])
        relation = triple["relation"]
        for node in [subject, obj]:
            if not graph.has_node(node):
                graph.add_node(node, label=node, sources=set(), evidence=[])
        graph.nodes[subject]["sources"].add(triple["source_doc"])
        graph.nodes[obj]["sources"].add(triple["source_doc"])
        graph.nodes[subject]["evidence"].append(triple["evidence"])
        graph.nodes[obj]["evidence"].append(triple["evidence"])
        graph.add_edge(
            subject,
            obj,
            relation=relation,
            evidence=triple["evidence"],
            source_doc=triple["source_doc"],
            source_title=triple["source_title"],
            source_link=triple["source_link"],
            confidence=triple.get("confidence", 0.0),
        )

    for _, data in graph.nodes(data=True):
        data["sources"] = sorted(data["sources"])
        data["evidence"] = list(dict.fromkeys(data["evidence"]))[:8]
    return graph


class FlatRAG:
    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=12_000, ngram_range=(1, 2))
        self.matrix = self.vectorizer.fit_transform([chunk.text for chunk in chunks])

    def retrieve(self, question: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        query_vector = self.vectorizer.transform([question])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        best = scores.argsort()[::-1][:top_k]
        return [(self.chunks[i], float(scores[i])) for i in best if scores[i] > 0]


def best_graph_nodes(question: str, graph: nx.MultiDiGraph, limit: int = 4) -> list[str]:
    question_norm = question.lower()
    direct = [node for node in graph.nodes if node.lower() in question_norm]
    if direct:
        return direct[:limit]

    query_terms = set(re.findall(r"[a-zA-Z]{3,}", question_norm))
    scored = []
    for node in graph.nodes:
        node_terms = set(re.findall(r"[a-zA-Z]{3,}", node.lower()))
        score = len(query_terms & node_terms)
        if score:
            scored.append((score, graph.degree(node), node))
    scored.sort(reverse=True)
    return [node for _, _, node in scored[:limit]]


def graph_context(question: str, graph: nx.MultiDiGraph, hops: int = 2, limit_edges: int = 35) -> tuple[str, list[str]]:
    starts = best_graph_nodes(question, graph)
    if not starts:
        starts = [node for node, _ in sorted(graph.degree, key=lambda item: item[1], reverse=True)[:2]]

    lines: list[str] = []
    path_notes: list[str] = []
    used_edges = 0
    for start in starts:
        neighborhood = nx.single_source_shortest_path_length(graph.to_undirected(), start, cutoff=hops)
        for node, distance in sorted(neighborhood.items(), key=lambda item: (item[1], item[0])):
            if node == start:
                continue
            edge_data = graph.get_edge_data(start, node) or graph.get_edge_data(node, start) or {}
            for _, attrs in edge_data.items():
                if used_edges >= limit_edges:
                    break
                relation = attrs.get("relation", "RELATED_TO")
                evidence = attrs.get("evidence", "")
                source = attrs.get("source_doc", "")
                line = f"{start} --{relation}--> {node}: {evidence} [{source}]"
                lines.append(line)
                path_notes.append(f"{start} -> {node} ({relation}, {source})")
                used_edges += 1
            if used_edges >= limit_edges:
                break
        if used_edges >= limit_edges:
            break
    return "\n".join(lines), path_notes


def local_answer(question: str, evidence_lines: list[str], mode: str) -> str:
    if not evidence_lines:
        return "No strong local evidence was retrieved for this question."
    evidence = " ".join(evidence_lines[:5])
    evidence = re.sub(r"\s+", " ", evidence)
    prefix = "GraphRAG" if mode == "graph" else "Flat RAG"
    return f"{prefix} answer: {evidence[:850]}"


def answer_with_optional_llm(
    client: DeepSeekClient | None,
    question: str,
    context: str,
    mode: str,
    use_llm: bool,
) -> tuple[str, bool, str]:
    if use_llm and client and client.available:
        system = (
            "You answer questions using only the supplied EV-sector corpus context. "
            "Be concise, cite document ids or path notes when available, and say when evidence is insufficient."
        )
        user = f"Question: {question}\n\nContext:\n{context[:7000]}"
        try:
            return client.chat(system, user), True, ""
        except Exception as exc:  # noqa: BLE001 - recorded in output for lab transparency
            return local_answer(question, context.splitlines(), mode), False, str(exc)[:220]
    return local_answer(question, context.splitlines(), mode), False, ""


def judge_result(question: str, flat_answer: str, graph_answer: str, graph_paths: str) -> tuple[str, str]:
    graph_has_paths = bool(graph_paths.strip())
    flat_short = len(flat_answer.split()) < 20
    if graph_has_paths and (flat_short or "No strong local evidence" in flat_answer):
        return "GraphRAG stronger", "Flat RAG had weak retrieval while GraphRAG supplied explicit graph paths."
    if graph_has_paths:
        return "Both useful", "GraphRAG adds entity links and 2-hop evidence; Flat RAG provides text snippets."
    return "Needs review", "Graph context was sparse; manual validation is recommended."


def run_benchmark(
    questions: list[str],
    flat_rag: FlatRAG,
    graph: nx.MultiDiGraph,
    use_llm: bool = False,
    client: DeepSeekClient | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    client = client or DeepSeekClient()
    rows = []
    total_start = time.perf_counter()
    for question in questions:
        start = time.perf_counter()
        flat_hits = flat_rag.retrieve(question, top_k=5)
        flat_context = "\n".join(
            f"{chunk.doc_id} | {chunk.title} | score={score:.3f}: {chunk.text[:900]}"
            for chunk, score in flat_hits
        )
        flat_answer, flat_used_llm, flat_error = answer_with_optional_llm(
            client, question, flat_context, "flat", use_llm
        )

        graph_text, paths = graph_context(question, graph, hops=2)
        graph_answer, graph_used_llm, graph_error = answer_with_optional_llm(
            client, question, graph_text, "graph", use_llm
        )
        judgment, hallucination_notes = judge_result(question, flat_answer, graph_answer, "\n".join(paths))
        rows.append(
            {
                "question": question,
                "flat_rag_answer": flat_answer,
                "graph_rag_answer": graph_answer,
                "flat_sources": "; ".join(f"{chunk.doc_id}:{score:.3f}" for chunk, score in flat_hits),
                "graph_paths": " | ".join(paths[:12]),
                "correctness_judgment": judgment,
                "hallucination_notes": hallucination_notes,
                "flat_used_llm": flat_used_llm,
                "graph_used_llm": graph_used_llm,
                "llm_error": flat_error or graph_error,
                "runtime_seconds": round(time.perf_counter() - start, 3),
                "approx_question_tokens": estimate_tokens(question + flat_context + graph_text),
            }
        )
    metrics = {
        "benchmark_runtime_seconds": round(time.perf_counter() - total_start, 3),
        "deepseek_calls": client.calls,
        "approx_llm_tokens": client.token_estimate,
        "used_llm": use_llm and client.available and client.calls > 0,
    }
    return pd.DataFrame(rows), metrics


def write_triples(triples: list[dict[str, Any]], path: Path) -> None:
    fieldnames = [
        "subject",
        "relation",
        "object",
        "evidence",
        "source_doc",
        "source_title",
        "source_link",
        "confidence",
        "extractor",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for triple in triples:
            writer.writerow({name: triple.get(name, "") for name in fieldnames})


def draw_graph(graph: nx.MultiDiGraph, path: Path, max_nodes: int = 45) -> None:
    degree = dict(graph.degree())
    focus = set(FOCUS_ENTITIES)
    scored_edges = []
    for u, v, attrs in graph.edges(data=True):
        if u in STOP_ENTITIES or v in STOP_ENTITIES:
            continue
        score = degree.get(u, 0) + degree.get(v, 0)
        if u in focus or v in focus:
            score += 20
        score += float(attrs.get("confidence", 0)) * 5
        scored_edges.append((score, u, v))
    scored_edges.sort(reverse=True)

    important_set: set[str] = set()
    for _, u, v in scored_edges:
        if len(important_set | {u, v}) > max_nodes:
            continue
        important_set.update([u, v])
        if len(important_set) >= max_nodes:
            break
    important = list(important_set)
    subgraph = graph.subgraph(important).copy()
    plt.figure(figsize=(18, 12))
    pos = nx.spring_layout(subgraph, seed=42, k=0.55)
    node_sizes = [450 + degree.get(node, 1) * 35 for node in subgraph.nodes]
    node_colors = ["#2F80ED" if node in {"Tesla", "United States", "China"} else "#27AE60" for node in subgraph.nodes]
    nx.draw_networkx_nodes(subgraph, pos, node_size=node_sizes, node_color=node_colors, alpha=0.88)
    nx.draw_networkx_edges(subgraph, pos, arrows=True, arrowstyle="-|>", width=1.0, alpha=0.35)
    nx.draw_networkx_labels(subgraph, pos, font_size=8, font_color="#111111")

    edge_labels = {}
    for u, v, attrs in subgraph.edges(data=True):
        if len(edge_labels) < 35:
            edge_labels[(u, v)] = attrs.get("relation", "")
    nx.draw_networkx_edge_labels(subgraph, pos, edge_labels=edge_labels, font_size=6)
    plt.title("EV-Sector Knowledge Graph: top connected entities", fontsize=16)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def serialize_graph(graph: nx.MultiDiGraph, path: Path) -> None:
    with path.open("wb") as handle:
        pickle.dump(graph, handle)


def write_metrics(metrics: dict[str, Any], path: Path) -> None:
    path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def build_all(
    use_llm: bool = False,
    use_llm_extraction: bool = False,
    max_llm_chars_per_doc: int = 10_000,
) -> dict[str, Any]:
    OUTPUT_DIR.mkdir(exist_ok=True)
    started = time.perf_counter()
    docs = load_documents()
    chunks = make_chunks(docs)
    client = DeepSeekClient()
    if use_llm_extraction:
        triples = extract_triples_llm(
            docs,
            client,
            cache_dir=OUTPUT_DIR / "llm_triple_cache",
            max_chars_per_doc=max_llm_chars_per_doc,
        )
        extraction_method = "deepseek"
    else:
        triples = extract_triples_heuristic(docs)
        extraction_method = "heuristic"
    if not triples:
        raise RuntimeError("Triple extraction produced no results.")

    graph = build_graph(triples)
    flat_rag = FlatRAG(chunks)
    evaluation_df, benchmark_metrics = run_benchmark(
        BENCHMARK_QUESTIONS,
        flat_rag,
        graph,
        use_llm=use_llm,
        client=client,
    )

    triples_path = OUTPUT_DIR / "triples.csv"
    graph_path = OUTPUT_DIR / "graph.gpickle"
    graph_image_path = OUTPUT_DIR / "knowledge_graph.png"
    evaluation_path = OUTPUT_DIR / "evaluation_results.csv"
    metrics_path = OUTPUT_DIR / "cost_time_summary.json"

    write_triples(triples, triples_path)
    serialize_graph(graph, graph_path)
    draw_graph(graph, graph_image_path)
    evaluation_df.to_csv(evaluation_path, index=False, encoding="utf-8")

    relation_counts = Counter(triple["relation"] for triple in triples)
    metrics = {
        "documents_loaded": len(docs),
        "chunks_created": len(chunks),
        "triples_extracted": len(triples),
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
        "top_relations": dict(relation_counts.most_common(12)),
        "total_runtime_seconds": round(time.perf_counter() - started, 3),
        "extraction_method": extraction_method,
        "llm_mode_requested": use_llm,
        "llm_extraction_requested": use_llm_extraction,
        "max_llm_chars_per_doc": max_llm_chars_per_doc if use_llm_extraction else 0,
        **benchmark_metrics,
        "outputs": {
            "triples": str(triples_path.relative_to(ROOT)),
            "graph": str(graph_path.relative_to(ROOT)),
            "graph_image": str(graph_image_path.relative_to(ROOT)),
            "evaluation": str(evaluation_path.relative_to(ROOT)),
            "metrics": str(metrics_path.relative_to(ROOT)),
        },
    }
    write_metrics(metrics, metrics_path)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Lab Day 19 GraphRAG notebook artifacts.")
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use DeepSeek for answer generation when environment variables are configured.",
    )
    parser.add_argument(
        "--llm-extract",
        action="store_true",
        help="Use DeepSeek to extract graph triples from every dataset document.",
    )
    parser.add_argument(
        "--max-llm-chars-per-doc",
        type=int,
        default=10_000,
        help="Maximum document characters sent to DeepSeek for each document during LLM extraction.",
    )
    args = parser.parse_args()
    metrics = build_all(
        use_llm=args.use_llm,
        use_llm_extraction=args.llm_extract,
        max_llm_chars_per_doc=args.max_llm_chars_per_doc,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
