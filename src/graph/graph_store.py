import os
import pickle
import threading
from typing import Dict, List, Optional

import networkx as nx
from loguru import logger


class GraphStore:

    def __init__(
        self,
        graph_name: str,
        graph_directory: str = "./graphs",
    ):

        self.graph_name = graph_name
        self.graph_directory = graph_directory
        self._lock = threading.RLock()

        os.makedirs(
            self.graph_directory,
            exist_ok=True,
        )

        self.graph_path = os.path.join(
            self.graph_directory,
            f"{graph_name}.pkl",
        )

        self.graph = nx.DiGraph()

        self.load()

    ##########################################################
    # Persistence
    ##########################################################

    def save(self):
        with self._lock:
            os.makedirs(self.graph_directory, exist_ok=True)
            tmp_path = f"{self.graph_path}.tmp"
            with open(tmp_path, "wb") as f:
                pickle.dump(self.graph, f)
            os.replace(tmp_path, self.graph_path)

            logger.info(
                f"Saved graph '{self.graph_name}' "
                f"({self.graph.number_of_nodes()} nodes, "
                f"{self.graph.number_of_edges()} edges)"
            )

    def load(self):
        with self._lock:
            if not os.path.exists(self.graph_path):
                return

            with open(self.graph_path, "rb") as f:
                self.graph = pickle.load(f)

            logger.info(
                f"Loaded graph '{self.graph_name}' "
                f"({self.graph.number_of_nodes()} nodes, "
                f"{self.graph.number_of_edges()} edges)"
            )

    ##########################################################
    # Nodes
    ##########################################################

    def add_node(
        self,
        node_id: str,
        label: str,
        entity_type: str = "unknown",
        aliases: Optional[List[str]] = None,
        document_id: Optional[str] = None,
        chunk_id: Optional[str] = None,
        user_id: Optional[str] = None,
        source: Optional[str] = None,
        timestamp: Optional[str] = None,
        confidence: Optional[float] = None,
    ):

        aliases = aliases or []

        with self._lock:
            if self.graph.has_node(node_id):

                node = self.graph.nodes[node_id]

                if document_id:
                    node["document_ids"].add(document_id)

                if chunk_id:
                    node["chunk_ids"].add(chunk_id)

                if user_id is not None:
                    node["user_id"] = str(user_id)
                if source is not None:
                    node["source"] = source
                if timestamp is not None:
                    node["timestamp"] = timestamp
                if confidence is not None:
                    node["confidence"] = float(confidence)

                node["frequency"] += 1

                return

            node_attrs = {
                "label": label,
                "entity_type": entity_type,
                "aliases": set(aliases),
                "document_ids": set([] if document_id is None else [document_id]),
                "chunk_ids": set([] if chunk_id is None else [chunk_id]),
                "frequency": 1,
            }
            if user_id is not None:
                node_attrs["user_id"] = str(user_id)
            if source is not None:
                node_attrs["source"] = source
            if timestamp is not None:
                node_attrs["timestamp"] = timestamp
            if confidence is not None:
                node_attrs["confidence"] = float(confidence)

            self.graph.add_node(node_id, **node_attrs)

    ##########################################################
    # Edges
    ##########################################################

    def add_edge(

        self,

        source,

        target,

        relation="related_to",

        document_id=None,

        chunk_id=None,

        weight=1.0,

        user_id: Optional[str] = None,

        edge_source: Optional[str] = None,

        timestamp: Optional[str] = None,

        confidence: Optional[float] = None,

    ):

        with self._lock:
            if self.graph.has_edge(source, target):

                edge = self.graph[source][target]

                edge["weight"] += weight

                edge["frequency"] += 1

                if document_id is not None:
                    edge["document_ids"].add(document_id)

                if chunk_id is not None:
                    edge["chunk_ids"].add(chunk_id)

                if user_id is not None:
                    edge["user_id"] = str(user_id)
                if edge_source is not None:
                    edge["source"] = edge_source
                if timestamp is not None:
                    edge["timestamp"] = timestamp
                if confidence is not None:
                    edge["confidence"] = float(confidence)

                return

            edge_attrs = {
                "relation": relation,
                "weight": weight,
                "frequency": 1,
                "document_ids": set([] if document_id is None else [document_id]),
                "chunk_ids": set([] if chunk_id is None else [chunk_id]),
            }
            if user_id is not None:
                edge_attrs["user_id"] = str(user_id)
            if edge_source is not None:
                edge_attrs["source"] = edge_source
            if timestamp is not None:
                edge_attrs["timestamp"] = timestamp
            if confidence is not None:
                edge_attrs["confidence"] = float(confidence)

            self.graph.add_edge(source, target, **edge_attrs)

    ##########################################################
    # Deletion & Pruning
    ##########################################################

    def remove_document(self, document_id: str) -> dict:
        """Remove all provenance for document_id and prune orphaned nodes/edges."""
        with self._lock:
            removed_edges = 0
            removed_nodes = 0

            edges_to_remove = []
            for src, dst, data in list(self.graph.edges(data=True)):
                doc_ids = data.get("document_ids", set())
                if document_id in doc_ids:
                    doc_ids.discard(document_id)
                    if not doc_ids:
                        edges_to_remove.append((src, dst))
                    else:
                        data["frequency"] = max(1, len(doc_ids))

            for src, dst in edges_to_remove:
                self.graph.remove_edge(src, dst)
                removed_edges += 1

            nodes_to_remove = []
            for node_id, data in list(self.graph.nodes(data=True)):
                doc_ids = data.get("document_ids", set())
                if document_id in doc_ids:
                    doc_ids.discard(document_id)
                    if not doc_ids:
                        nodes_to_remove.append(node_id)
                    else:
                        data["frequency"] = max(1, len(doc_ids))

            for node_id in nodes_to_remove:
                self.graph.remove_node(node_id)
                removed_nodes += 1

            if removed_edges > 0 or removed_nodes > 0:
                self.save()

            return {"removed_nodes": removed_nodes, "removed_edges": removed_edges}

    def delete_graph(self) -> None:
        with self._lock:
            self.graph = nx.DiGraph()
            if os.path.exists(self.graph_path):
                os.remove(self.graph_path)
            logger.info(f"Deleted graph '{self.graph_name}'")

    ##########################################################
    # Lookup
    ##########################################################

    def has_node(
        self,
        node_id: str,
    ) -> bool:
        with self._lock:
            return self.graph.has_node(node_id)

    def get_node(
        self,
        node_id: str,
    ):
        with self._lock:
            if not self.has_node(node_id):
                return None

            return self.graph.nodes[node_id]

    def get_neighbors(
        self,
        node_id: str,
    ) -> List[str]:
        with self._lock:
            if not self.has_node(node_id):
                return []

            return list(
                self.graph.neighbors(node_id)
            )

    def get_structured_data(self, user_id: Optional[str] = None) -> dict:
        """Return serialized nodes and relations, strictly filtered by user_id when provided."""
        uid = str(user_id) if user_id is not None else None
        with self._lock:
            nodes = []
            allowed_node_ids = set()
            for node_id, data in self.graph.nodes(data=True):
                node_uid = data.get("user_id")
                if uid is not None and node_uid is not None and str(node_uid) != uid:
                    continue
                if uid is not None and node_uid is None:
                    continue
                allowed_node_ids.add(node_id)
                nodes.append(
                    {
                        "id": node_id,
                        "label": data.get("label", node_id),
                        "entity_type": data.get("entity_type", "unknown"),
                        "user_id": node_uid,
                        "source": data.get("source"),
                        "timestamp": data.get("timestamp"),
                        "confidence": data.get("confidence"),
                        "frequency": data.get("frequency", 1),
                    }
                )

            edges = []
            for src, dst, data in self.graph.edges(data=True):
                if src not in allowed_node_ids or dst not in allowed_node_ids:
                    continue
                edge_uid = data.get("user_id")
                if uid is not None and str(edge_uid) != uid:
                    continue
                edges.append(
                    {
                        "from": src,
                        "to": dst,
                        "relation": data.get("relation", "related_to"),
                        "user_id": edge_uid,
                        "source": data.get("source"),
                        "timestamp": data.get("timestamp"),
                        "confidence": data.get("confidence"),
                    }
                )

            return {"nodes": nodes, "edges": edges}

    ##########################################################
    # Statistics
    ##########################################################

    def get_stats(self):
        with self._lock:
            return {

                "graph_name": self.graph_name,

                "nodes": self.graph.number_of_nodes(),

                "edges": self.graph.number_of_edges(),

            }