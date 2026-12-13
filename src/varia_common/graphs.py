"""The three graphs of a Varia task: causal drivers, warehouse schema and KPI lineage."""

from __future__ import annotations

from collections import defaultdict
from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def _assert_acyclic(nodes: set[str], edges: list[tuple[str, str]], kind: str) -> None:
    """Raise ``ValueError`` if ``edges`` contain a cycle (Kahn's algorithm)."""
    children: dict[str, list[str]] = defaultdict(list)
    indegree = dict.fromkeys(nodes, 0)
    for parent, child in edges:
        children[parent].append(child)
        indegree[child] += 1
    queue = [n for n, d in indegree.items() if d == 0]
    seen = 0
    while queue:
        node = queue.pop()
        seen += 1
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if seen != len(nodes):
        raise ValueError(f"{kind} graph contains a cycle")


# --------------------------------------------------------------------------- #
# Causal driver graph
# --------------------------------------------------------------------------- #


class DriverOp(StrEnum):
    """How a driver node combines its children."""

    SUM = "sum"
    PRODUCT = "product"
    LEAF = "leaf"


class DriverNode(_Frozen):
    """A node of the KPI decomposition, e.g. ``revenue``, ``volume`` or ``price/South``."""

    id: str = Field(pattern=r"^[a-z0-9_]+(/[A-Za-z0-9_ -]+)*$")
    label: str
    op: DriverOp
    children: tuple[str, ...] = ()
    segment: dict[str, str] = Field(default_factory=dict)
    """Dimension filter this node is restricted to, e.g. ``{"region": "South"}``."""

    @model_validator(mode="after")
    def _leaf_has_no_children(self) -> Self:
        if (self.op is DriverOp.LEAF) != (len(self.children) == 0):
            raise ValueError("a node has children if and only if it is not a leaf")
        return self


class DriverGraph(_Frozen):
    """DAG decomposing the KPI, e.g. revenue = sum over segments of volume x price x fx."""

    kpi: str
    root: str
    nodes: tuple[DriverNode, ...]

    @model_validator(mode="after")
    def _check(self) -> Self:
        ids = {n.id for n in self.nodes}
        if len(ids) != len(self.nodes):
            raise ValueError("duplicate driver node ids")
        if self.root not in ids:
            raise ValueError(f"root {self.root!r} is not a node")
        edges = [(n.id, c) for n in self.nodes for c in n.children]
        unknown = {c for _, c in edges} - ids
        if unknown:
            raise ValueError(f"unknown children: {sorted(unknown)}")
        _assert_acyclic(ids, edges, "driver")
        return self

    def node(self, node_id: str) -> DriverNode:
        """Return the node with this id."""
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def path_to(self, node_id: str) -> list[str]:
        """Return the node ids from the root down to ``node_id`` (depth-first search)."""

        def dfs(current: str, trail: list[str]) -> list[str] | None:
            trail = [*trail, current]
            if current == node_id:
                return trail
            for child in self.node(current).children:
                found = dfs(child, trail)
                if found:
                    return found
            return None

        path = dfs(self.root, [])
        if path is None:
            raise KeyError(f"{node_id!r} is not reachable from the root")
        return path


# --------------------------------------------------------------------------- #
# Warehouse schema graph
# --------------------------------------------------------------------------- #


class ColumnRole(StrEnum):
    KEY = "key"
    DIMENSION = "dimension"
    MEASURE = "measure"
    TIME = "time"
    OTHER = "other"


class Column(_Frozen):
    name: str
    dtype: str
    role: ColumnRole = ColumnRole.OTHER
    description: str | None = None
    examples: tuple[str, ...] = ()


class TableKind(StrEnum):
    FACT = "fact"
    DIMENSION = "dimension"
    STAGING = "staging"
    DECOY = "decoy"


class Table(_Frozen):
    name: str
    kind: TableKind
    columns: tuple[Column, ...]
    description: str | None = None
    row_count: int | None = None

    def column(self, name: str) -> Column:
        for c in self.columns:
            if c.name == name:
                return c
        raise KeyError(f"{self.name}.{name}")


class ForeignKey(_Frozen):
    """``from_table.from_column`` references ``to_table.to_column``."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str


class SchemaGraph(_Frozen):
    """Tables and columns are nodes, foreign keys are edges."""

    tables: tuple[Table, ...]
    foreign_keys: tuple[ForeignKey, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> Self:
        names = {t.name for t in self.tables}
        if len(names) != len(self.tables):
            raise ValueError("duplicate table names")
        for fk in self.foreign_keys:
            for table, column in ((fk.from_table, fk.from_column), (fk.to_table, fk.to_column)):
                if table not in names:
                    raise ValueError(f"foreign key references unknown table {table!r}")
                self.table(table).column(column)
        return self

    def table(self, name: str) -> Table:
        for t in self.tables:
            if t.name == name:
                return t
        raise KeyError(name)

    def column_ids(self) -> list[str]:
        """All ``table.column`` identifiers, the node set of the schema linker."""
        return [f"{t.name}.{c.name}" for t in self.tables for c in t.columns]


# --------------------------------------------------------------------------- #
# Lineage graph
# --------------------------------------------------------------------------- #


class LineageNode(_Frozen):
    """A table or KPI produced by a transformation of upstream objects (a dbt-like model)."""

    id: str
    upstream: tuple[str, ...] = ()
    sql: str | None = None
    description: str | None = None


class LineageGraph(_Frozen):
    nodes: tuple[LineageNode, ...]

    @model_validator(mode="after")
    def _check(self) -> Self:
        ids = {n.id for n in self.nodes}
        edges = [(u, n.id) for n in self.nodes for u in n.upstream]
        unknown = {u for u, _ in edges} - ids
        if unknown:
            raise ValueError(f"unknown upstream objects: {sorted(unknown)}")
        _assert_acyclic(ids, edges, "lineage")
        return self

    def upstream_of(self, node_id: str) -> list[str]:
        """All transitive upstream objects of ``node_id``, nearest first."""
        index = {n.id: n for n in self.nodes}
        result: list[str] = []
        frontier = list(index[node_id].upstream)
        while frontier:
            current = frontier.pop(0)
            if current not in result:
                result.append(current)
                frontier.extend(index[current].upstream)
        return result


class TaskGraphs(_Frozen):
    """The three graphs bundled with a task."""

    drivers: DriverGraph
    schema_: SchemaGraph = Field(alias="schema")
    lineage: LineageGraph

    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)
