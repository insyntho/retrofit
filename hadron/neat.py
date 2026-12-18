"""Authentic NEAT (NeuroEvolution of Augmenting Topologies) for Hadron Organisms.

Every organism starts with **0 hidden neurons** (pure direct sensor-to-actuator
reflex wiring) in two co-evolving NEAT sub-circuits:
- ``head``: causal head-growth reflex (11 local dimensionless sensors -> 5 actions)
- ``ik``: backward tail IK torque reflex (8 local tail sensors -> 3 actions)

Supports authentic structural mutations (``add_node`` identity-preserving splits,
``add_connection`` acyclic DAG links, weight/bias perturbations, enable toggles),
historical innovation tracking, homologous crossover, genomic compatibility
distance, speciation with fitness sharing, and JSON export for live JavaScript
inference + neural graph visualization in the Hadron Evolution Studio.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from hadron.spine import N_HEAD_IN, N_HEAD_OUT, N_IK_IN, N_IK_OUT


@dataclass
class NodeGene:
    """Single neuron gene inside a NEAT DAG network."""

    id: int
    kind: str  # "input" | "hidden" | "output"
    bias: float = 0.0
    layer: float = 0.0  # continuous depth in [0.0, 1.0] guaranteeing acyclicity


@dataclass
class ConnGene:
    """Single weighted directed synapse gene with global historical innovation ID."""

    in_id: int
    out_id: int
    weight: float
    enabled: bool
    innovation: int


class InnovationTracker:
    """Tracks structural innovation IDs for nodes and connections across generations."""

    def __init__(self, start_innov: int = 1) -> None:
        self.next_innov: int = start_innov
        self._gen_conns: dict[tuple[str, int, int], int] = {}
        self._gen_splits: dict[tuple[str, int], tuple[int, int, int]] = {}
        self._next_node_id: dict[str, int] = {
            "head": N_HEAD_IN + N_HEAD_OUT,
            "ik": N_IK_IN + N_IK_OUT,
        }

    def start_generation(self) -> None:
        """Reset per-generation innovation dedup caches."""
        self._gen_conns.clear()
        self._gen_splits.clear()

    def conn_innovation(self, subnet: str, in_id: int, out_id: int) -> int:
        key = (subnet, in_id, out_id)
        if key not in self._gen_conns:
            self._gen_conns[key] = self.next_innov
            self.next_innov += 1
        return self._gen_conns[key]

    def split_innovation(self, subnet: str, orig_innov: int) -> tuple[int, int, int]:
        """Return ``(new_node_id, in_to_new_innov, new_to_out_innov)`` for splitting a link."""
        key = (subnet, orig_innov)
        if key not in self._gen_splits:
            nid = self._next_node_id[subnet]
            self._next_node_id[subnet] += 1
            i1 = self.next_innov
            i2 = self.next_innov + 1
            self.next_innov += 2
            self._gen_splits[key] = (nid, i1, i2)
        return self._gen_splits[key]


class CompiledNeatNet:
    """Fast flat-tuple evaluator for a topologically ordered NEAT DAG."""

    __slots__ = ("n_nodes", "n_in", "out_indices", "steps")

    def __init__(
        self,
        n_nodes: int,
        n_in: int,
        out_indices: tuple[int, ...],
        steps: tuple[tuple[int, float, tuple[tuple[int, float], ...]], ...],
    ) -> None:
        self.n_nodes = n_nodes
        self.n_in = n_in
        self.out_indices = out_indices
        self.steps = steps

    def __call__(self, inputs: list[float]) -> list[float]:
        vals = [0.0] * self.n_nodes
        for i in range(self.n_in):
            vals[i] = inputs[i]
        for idx, bias, edges in self.steps:
            s = bias
            for src, w in edges:
                s += vals[src] * w
            vals[idx] = math.tanh(s)
        return [vals[i] for i in self.out_indices]


@dataclass
class NeatNet:
    """Evolvable NEAT DAG network starting at 0 hidden neurons."""

    subnet: str
    n_in: int
    n_out: int
    nodes: dict[int, NodeGene] = field(default_factory=dict)
    conns: dict[int, ConnGene] = field(default_factory=dict)

    @classmethod
    def create_minimal(
        cls,
        subnet: str,
        n_in: int,
        n_out: int,
        tracker: InnovationTracker,
        rng: np.random.Generator,
        *,
        init_scale: float = 0.65,
        init_density: float = 0.65,
    ) -> NeatNet:
        """Create a minimal 0-hidden-node NEAT network with sparse direct wiring."""
        nodes: dict[int, NodeGene] = {}
        for i in range(n_in):
            nodes[i] = NodeGene(id=i, kind="input", bias=0.0, layer=0.0)
        for o in range(n_out):
            oid = n_in + o
            nodes[oid] = NodeGene(
                id=oid,
                kind="output",
                bias=float(rng.normal(0.0, 0.25)),
                layer=1.0,
            )

        conns: dict[int, ConnGene] = {}
        for i in range(n_in):
            for o in range(n_out):
                if rng.random() > init_density and i != 0:
                    continue
                oid = n_in + o
                innov = tracker.conn_innovation(subnet, i, oid)
                conns[innov] = ConnGene(
                    in_id=i,
                    out_id=oid,
                    weight=float(rng.normal(0.0, init_scale)),
                    enabled=True,
                    innovation=innov,
                )
        return cls(subnet=subnet, n_in=n_in, n_out=n_out, nodes=nodes, conns=conns)

    @property
    def n_hidden(self) -> int:
        return sum(1 for nd in self.nodes.values() if nd.kind == "hidden")

    @property
    def n_enabled_conns(self) -> int:
        return sum(1 for c in self.conns.values() if c.enabled)

    def compile(self) -> CompiledNeatNet:
        """Compile this NEAT DAG into a fast flat-tuple callable."""
        ordered = sorted(self.nodes.values(), key=lambda nd: (nd.layer, nd.id))
        id_to_idx = {nd.id: idx for idx, nd in enumerate(ordered)}

        incoming: dict[int, list[tuple[int, float]]] = {nd.id: [] for nd in ordered}
        for c in self.conns.values():
            if c.enabled and c.in_id in id_to_idx and c.out_id in id_to_idx:
                if self.nodes[c.in_id].layer < self.nodes[c.out_id].layer:
                    incoming[c.out_id].append((id_to_idx[c.in_id], c.weight))

        steps: list[tuple[int, float, tuple[tuple[int, float], ...]]] = []
        for nd in ordered:
            if nd.kind == "input":
                continue
            steps.append((id_to_idx[nd.id], nd.bias, tuple(incoming[nd.id])))

        out_indices = tuple(id_to_idx[self.n_in + o] for o in range(self.n_out))
        return CompiledNeatNet(
            n_nodes=len(ordered),
            n_in=self.n_in,
            out_indices=out_indices,
            steps=tuple(steps),
        )

    def mutate(
        self,
        tracker: InnovationTracker,
        rng: np.random.Generator,
        *,
        weight_rate: float = 0.85,
        add_conn_rate: float = 0.14,
        add_node_rate: float = 0.08,
        toggle_rate: float = 0.03,
        max_hidden: int = 16,
    ) -> None:
        """Apply authentic NEAT weight, bias, and structural growth mutations in-place."""
        # 1. Perturb weights & biases
        if rng.random() < weight_rate:
            for c in self.conns.values():
                r = rng.random()
                if r < 0.72:
                    c.weight = float(np.clip(c.weight + rng.normal(0.0, 0.22), -5.0, 5.0))
                elif r < 0.82:
                    c.weight = float(np.clip(rng.normal(0.0, 1.0), -5.0, 5.0))
            for nd in self.nodes.values():
                if nd.kind != "input" and rng.random() < 0.35:
                    nd.bias = float(np.clip(nd.bias + rng.normal(0.0, 0.18), -4.0, 4.0))

        # 2. Structural growth: split an enabled connection to sprout a new hidden neuron!
        if rng.random() < add_node_rate and self.n_hidden < max_hidden:
            enabled_list = [c for c in self.conns.values() if c.enabled]
            if enabled_list:
                chosen = enabled_list[int(rng.integers(0, len(enabled_list)))]
                n_in = self.nodes[chosen.in_id]
                n_out = self.nodes[chosen.out_id]
                if n_out.layer - n_in.layer > 1e-4:
                    chosen.enabled = False
                    new_id, i1, i2 = tracker.split_innovation(self.subnet, chosen.innovation)
                    mid_layer = 0.5 * (n_in.layer + n_out.layer)
                    if new_id not in self.nodes:
                        self.nodes[new_id] = NodeGene(
                            id=new_id, kind="hidden", bias=0.0, layer=mid_layer
                        )
                    self.conns[i1] = ConnGene(
                        in_id=chosen.in_id,
                        out_id=new_id,
                        weight=1.0,
                        enabled=True,
                        innovation=i1,
                    )
                    self.conns[i2] = ConnGene(
                        in_id=new_id,
                        out_id=chosen.out_id,
                        weight=chosen.weight,
                        enabled=True,
                        innovation=i2,
                    )

        # 3. Structural growth: add a new feed-forward acyclic connection
        if rng.random() < add_conn_rate:
            existing = {(c.in_id, c.out_id) for c in self.conns.values()}
            node_list = list(self.nodes.values())
            candidates = [
                (u.id, v.id)
                for u in node_list
                for v in node_list
                if u.layer < v.layer - 1e-5
                and v.kind != "input"
                and (u.id, v.id) not in existing
            ]
            if candidates:
                u_id, v_id = candidates[int(rng.integers(0, len(candidates)))]
                innov = tracker.conn_innovation(self.subnet, u_id, v_id)
                self.conns[innov] = ConnGene(
                    in_id=u_id,
                    out_id=v_id,
                    weight=float(rng.normal(0.0, 0.5)),
                    enabled=True,
                    innovation=innov,
                )

        # 4. Occasional synapse toggle
        if rng.random() < toggle_rate and self.conns:
            c_list = list(self.conns.values())
            c = c_list[int(rng.integers(0, len(c_list)))]
            c.enabled = not c.enabled

    def to_dict(self) -> dict[str, Any]:
        """Serialize topology + weights to JSON-safe dictionary (for replay & JS engine)."""
        ordered = sorted(self.nodes.values(), key=lambda nd: (nd.layer, nd.id))
        return {
            "subnet": self.subnet,
            "n_in": self.n_in,
            "n_out": self.n_out,
            "nodes": [
                {
                    "id": nd.id,
                    "kind": nd.kind,
                    "bias": round(nd.bias, 5),
                    "layer": round(nd.layer, 4),
                }
                for nd in ordered
            ],
            "conns": [
                {
                    "in": c.in_id,
                    "out": c.out_id,
                    "w": round(c.weight, 5),
                    "en": c.enabled,
                    "innov": c.innovation,
                }
                for c in sorted(self.conns.values(), key=lambda x: x.innovation)
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NeatNet:
        nodes = {
            int(nd["id"]): NodeGene(
                id=int(nd["id"]),
                kind=str(nd["kind"]),
                bias=float(nd["bias"]),
                layer=float(nd["layer"]),
            )
            for nd in data["nodes"]
        }
        conns = {
            int(c["innov"]): ConnGene(
                in_id=int(c["in"]),
                out_id=int(c["out"]),
                weight=float(c["w"]),
                enabled=bool(c["en"]),
                innovation=int(c["innov"]),
            )
            for c in data["conns"]
        }
        return cls(
            subnet=str(data["subnet"]),
            n_in=int(data["n_in"]),
            n_out=int(data["n_out"]),
            nodes=nodes,
            conns=conns,
        )


def net_distance(
    a: NeatNet,
    b: NeatNet,
    *,
    c_disjoint: float = 1.0,
    c_weight: float = 0.45,
) -> float:
    """Standard NEAT genomic compatibility distance between two networks."""
    keys_a = set(a.conns.keys())
    keys_b = set(b.conns.keys())
    n_genes = max(len(keys_a), len(keys_b), 1)
    matching = keys_a & keys_b
    disjoint = len(keys_a ^ keys_b)
    if matching:
        w_diff = sum(abs(a.conns[k].weight - b.conns[k].weight) for k in matching) / len(matching)
    else:
        w_diff = 2.0
    return c_disjoint * (disjoint / n_genes) + c_weight * w_diff


def crossover_net(fit_a: NeatNet, fit_b: NeatNet, rng: np.random.Generator) -> NeatNet:
    """NEAT crossover assuming ``fit_a`` has fitness >= ``fit_b``."""
    child_nodes = {nid: copy.copy(nd) for nid, nd in fit_a.nodes.items()}
    child_conns: dict[int, ConnGene] = {}

    for innov, gene_a in fit_a.conns.items():
        if innov in fit_b.conns:
            gene_b = fit_b.conns[innov]
            chosen = gene_a if rng.random() < 0.5 else gene_b
            g = copy.copy(chosen)
            if not gene_a.enabled or not gene_b.enabled:
                g.enabled = bool(rng.random() >= 0.75)
            child_conns[innov] = g
        else:
            child_conns[innov] = copy.copy(gene_a)

    # Also average matching node biases randomly
    for nid, nd_a in child_nodes.items():
        if nid in fit_b.nodes and nd_a.kind != "input" and rng.random() < 0.5:
            nd_a.bias = fit_b.nodes[nid].bias

    return NeatNet(
        subnet=fit_a.subnet,
        n_in=fit_a.n_in,
        n_out=fit_a.n_out,
        nodes=child_nodes,
        conns=child_conns,
    )


@dataclass
class OrganismGenome:
    """Complete Hadron organism combining a growing NEAT Head Cortex and Tail IK Reflex."""

    genome_id: int
    head: NeatNet
    ik: NeatNet
    fitness: float = -1e9
    species_id: int = 0

    @classmethod
    def create_minimal(
        cls,
        genome_id: int,
        tracker: InnovationTracker,
        rng: np.random.Generator,
    ) -> OrganismGenome:
        return cls(
            genome_id=genome_id,
            head=NeatNet.create_minimal("head", N_HEAD_IN, N_HEAD_OUT, tracker, rng),
            ik=NeatNet.create_minimal("ik", N_IK_IN, N_IK_OUT, tracker, rng),
        )

    @property
    def n_hidden(self) -> int:
        return self.head.n_hidden + self.ik.n_hidden

    @property
    def n_enabled_conns(self) -> int:
        return self.head.n_enabled_conns + self.ik.n_enabled_conns

    def compile(self) -> tuple[CompiledNeatNet, CompiledNeatNet]:
        return self.head.compile(), self.ik.compile()

    def clone(self, new_id: int) -> OrganismGenome:
        return OrganismGenome(
            genome_id=new_id,
            head=copy.deepcopy(self.head),
            ik=copy.deepcopy(self.ik),
            fitness=self.fitness,
            species_id=self.species_id,
        )

    def mutate(self, tracker: InnovationTracker, rng: np.random.Generator) -> None:
        self.head.mutate(tracker, rng, add_node_rate=0.09, add_conn_rate=0.16, max_hidden=14)
        self.ik.mutate(tracker, rng, add_node_rate=0.06, add_conn_rate=0.12, max_hidden=10)

    def to_dict(self) -> dict[str, Any]:
        return {
            "genome_id": self.genome_id,
            "species_id": self.species_id,
            "fitness": round(self.fitness, 5),
            "n_hidden": self.n_hidden,
            "n_conns": self.n_enabled_conns,
            "head": self.head.to_dict(),
            "ik": self.ik.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OrganismGenome:
        return cls(
            genome_id=int(data["genome_id"]),
            species_id=int(data.get("species_id", 0)),
            fitness=float(data.get("fitness", -1e9)),
            head=NeatNet.from_dict(data["head"]),
            ik=NeatNet.from_dict(data["ik"]),
        )


def organism_distance(a: OrganismGenome, b: OrganismGenome) -> float:
    """Genomic distance combining both NEAT circuits."""
    return 0.65 * net_distance(a.head, b.head) + 0.35 * net_distance(a.ik, b.ik)


def crossover_organism(
    p1: OrganismGenome,
    p2: OrganismGenome,
    new_id: int,
    rng: np.random.Generator,
) -> OrganismGenome:
    """Cross over two organisms, taking excess/disjoint genes from the fitter parent."""
    if p2.fitness > p1.fitness:
        p1, p2 = p2, p1
    return OrganismGenome(
        genome_id=new_id,
        head=crossover_net(p1.head, p2.head, rng),
        ik=crossover_net(p1.ik, p2.ik, rng),
    )


@dataclass
class Species:
    """NEAT species protecting structural innovations and maintaining behavioral diversity."""

    species_id: int
    representative: OrganismGenome
    members: list[OrganismGenome] = field(default_factory=list)
    best_fitness: float = -1e9
    stagnant_gens: int = 0
