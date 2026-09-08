"""Deterministic mock tools over per-episode in-memory sandboxes.

One environment instance per episode, fully determined by (domain, seed):
same seed -> byte-identical initial state, tool semantics are pure functions
of (state, args). Success is therefore programmatically checkable and every
trajectory is reproducible. No I/O, no network, no wall-clock dependence.

`env.call(tool, args)` is the single choke point used by the agent loop
(Phase 2), the fault injector (perturb/faults.py) and trace replay in tests.
It returns {"ok": True, "result": ...} or {"ok": False, "error": ...} and
never raises for agent-caused errors.
"""

from __future__ import annotations

import inspect
import random
from copy import deepcopy

from arh.tasks.schema import ToolSpec, make_spec

REGIONS = ["north", "south", "east", "west"]
CATEGORIES = ["alpha", "beta", "gamma"]
LOG_TAGS = ["ERROR", "WARN", "INFO", "OK"]
TIERS = ["bronze", "silver", "gold"]

_FILTER_OPS = {
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "gt": lambda a, b: a > b,
    "gte": lambda a, b: a >= b,
    "lt": lambda a, b: a < b,
    "lte": lambda a, b: a <= b,
}
_AGG_FNS = ("sum", "count", "avg", "min", "max")


class ToolError(Exception):
    """Deterministic, agent-visible tool failure."""


class EnvBase:
    domain: str = ""
    TOOL_NAMES: tuple[str, ...] = ()

    def __init__(self, seed: int):
        self.seed = seed
        self.state: dict = {}
        self._build(random.Random(seed))

    def _build(self, rng: random.Random) -> None:
        raise NotImplementedError

    def call(self, tool: str, args: dict) -> dict:
        if tool not in self.TOOL_NAMES:
            return {"ok": False, "error": f"unknown tool '{tool}'"}
        fn = getattr(self, tool)
        # Bind first, so a signature mismatch is diagnosed as one. A bare
        # `except TypeError` around the call cannot tell "you passed the wrong
        # argument names" from "the body raised TypeError comparing a str to an
        # int" — and it reported both as the former. An agent whose argument
        # names were already correct was told they were wrong, so it had no
        # edit to make and re-emitted a byte-identical call until its retries
        # ran out. See PROGRESS.md 2026-08-01.
        try:
            inspect.signature(fn).bind(**args)
        except TypeError as exc:
            expected = self._spec_args(tool)
            return {"ok": False,
                    "error": f"invalid arguments for '{tool}': {exc}; expected {expected}"}
        try:
            result = fn(**args)
            return {"ok": True, "result": result}
        except ToolError as exc:
            return {"ok": False, "error": str(exc)}
        except TypeError as exc:
            # Raised inside the tool. The message is the observation the agent
            # needs; naming the argument names here would be actively wrong.
            return {"ok": False, "error": f"{tool} failed on these argument values: {exc}"}

    def snapshot(self) -> dict:
        raise NotImplementedError

    def checkpoint(self) -> dict:
        """Complete internal state, JSON-serialisable — the unit of rollback.

        Deliberately not `snapshot()`. A snapshot is the checker-facing *view* of
        the world and omits internal bookkeeping (`next_order`, source datasets
        an agent cannot reach), so restoring one would leave the environment
        subtly inconsistent with itself. Rollback needs everything.
        """
        return deepcopy(self.state)

    def restore(self, checkpoint: dict) -> None:
        self.state = deepcopy(checkpoint)

    @classmethod
    def _spec_args(cls, tool: str) -> list[str]:
        for spec in TOOL_SPECS[cls.domain]:
            if spec.name == tool:
                return list(spec.parameters["properties"])
        return []


# --------------------------------------------------------------------------- pipeline


class PipelineEnv(EnvBase):
    """Named tables workspace. Sources are read-only seeded datasets."""

    domain = "pipeline"
    TOOL_NAMES = (
        "load_dataset",
        "filter_rows",
        "aggregate",
        "join_tables",
        "sort_table",
        "get_table",
    )

    _TOPICS = ["sales", "returns", "leads", "signups", "renewals",
               "refunds", "quotes", "trials", "upgrades", "invoices"]

    def _build(self, rng: random.Random) -> None:
        sources: dict[str, list[dict]] = {}
        for topic in self._TOPICS:
            name = f"{topic}_q{rng.randint(1, 4)}"
            n_rows = rng.randint(10, 14)
            sources[name] = [
                {
                    "id": f"R{i:03d}",
                    "region": rng.choice(REGIONS),
                    "category": rng.choice(CATEGORIES),
                    "amount": rng.randint(50, 500),
                    "units": rng.randint(1, 20),
                }
                for i in range(1, n_rows + 1)
            ]
        self.state = {"sources": sources, "tables": {}}

    def snapshot(self) -> dict:
        return deepcopy(self.state)

    def _table(self, name: str) -> list[dict]:
        if name not in self.state["tables"]:
            raise ToolError(f"no such table '{name}'")
        return self.state["tables"][name]

    def load_dataset(self, source: str, dest: str) -> dict:
        if source not in self.state["sources"]:
            raise ToolError(f"no such source dataset '{source}'")
        self.state["tables"][dest] = deepcopy(self.state["sources"][source])
        return {"table": dest, "rows": len(self.state["tables"][dest])}

    def filter_rows(self, src: str, dest: str, column: str, op: str, value) -> dict:
        rows = self._table(src)
        if op not in _FILTER_OPS:
            raise ToolError(f"unknown filter op '{op}'; use one of {sorted(_FILTER_OPS)}")
        if rows and column not in rows[0]:
            raise ToolError(f"no such column '{column}' in table '{src}'")
        kept = [deepcopy(r) for r in rows if _FILTER_OPS[op](r[column], value)]
        self.state["tables"][dest] = kept
        return {"table": dest, "rows": len(kept)}

    def aggregate(self, src: str, dest: str, group_by: str, column: str, fn: str) -> dict:
        rows = self._table(src)
        if fn not in _AGG_FNS:
            raise ToolError(f"unknown aggregate fn '{fn}'; use one of {sorted(_AGG_FNS)}")
        for col in (group_by, column):
            if rows and col not in rows[0]:
                raise ToolError(f"no such column '{col}' in table '{src}'")
        groups: dict = {}
        for r in rows:
            groups.setdefault(r[group_by], []).append(r[column])
        out_col = f"{fn}_{column}"
        out = []
        for key in sorted(groups):
            vals = groups[key]
            if fn == "sum":
                v = sum(vals)
            elif fn == "count":
                v = len(vals)
            elif fn == "avg":
                v = round(sum(vals) / len(vals), 2)
            elif fn == "min":
                v = min(vals)
            else:
                v = max(vals)
            out.append({group_by: key, out_col: v})
        self.state["tables"][dest] = out
        return {"table": dest, "rows": len(out), "column": out_col}

    def join_tables(self, left: str, right: str, dest: str, on: str) -> dict:
        lrows, rrows = self._table(left), self._table(right)
        for name, rows in ((left, lrows), (right, rrows)):
            if rows and on not in rows[0]:
                raise ToolError(f"no such column '{on}' in table '{name}'")
        out = []
        for lr in lrows:
            for rr in rrows:
                if lr[on] == rr[on]:
                    out.append({**deepcopy(lr), **deepcopy(rr)})
        self.state["tables"][dest] = out
        return {"table": dest, "rows": len(out)}

    def sort_table(self, src: str, dest: str, column: str, order: str) -> dict:
        rows = self._table(src)
        if order not in ("asc", "desc"):
            raise ToolError("order must be 'asc' or 'desc'")
        if rows and column not in rows[0]:
            raise ToolError(f"no such column '{column}' in table '{src}'")
        self.state["tables"][dest] = sorted(
            deepcopy(rows), key=lambda r: r[column], reverse=(order == "desc")
        )
        return {"table": dest, "rows": len(self.state["tables"][dest])}

    def get_table(self, name: str) -> dict:
        return {"table": name, "rows": deepcopy(self._table(name))}


# --------------------------------------------------------------------------- files


class FilesEnv(EnvBase):
    """Simulated flat filesystem: absolute paths, explicit directories."""

    domain = "files"
    TOOL_NAMES = (
        "make_dir",
        "write_file",
        "append_line",
        "read_file",
        "grep_file",
        "copy_file",
        "move_file",
        "delete_file",
        "list_dir",
    )

    _NAMES = ["app", "web", "db", "auth", "cache", "queue", "mail", "sync", "cron", "api"]

    def _build(self, rng: random.Random) -> None:
        files: dict[str, str] = {}
        for name in self._NAMES:
            lines = []
            for j in range(1, rng.randint(8, 12) + 1):
                tag = rng.choice(LOG_TAGS)
                lines.append(f"{tag} evt={name}{j:02d} code={rng.randint(100, 999)}")
            files[f"/data/{name}.log"] = "\n".join(lines)
        self.state = {"files": files, "dirs": {"/data"}}

    def snapshot(self) -> dict:
        return {"files": deepcopy(self.state["files"]), "dirs": sorted(self.state["dirs"])}

    def checkpoint(self) -> dict:
        # `dirs` is a set; sort it so the checkpoint stays JSON-serialisable.
        return {"files": dict(self.state["files"]), "dirs": sorted(self.state["dirs"])}

    def restore(self, checkpoint: dict) -> None:
        self.state = {"files": dict(checkpoint["files"]), "dirs": set(checkpoint["dirs"])}

    @staticmethod
    def _parent(path: str) -> str:
        return path.rsplit("/", 1)[0]  # "" for top-level entries like "/out1"

    def _require_file(self, path: str) -> str:
        if path not in self.state["files"]:
            raise ToolError(f"no such file '{path}'")
        return self.state["files"][path]

    def _require_parent(self, path: str) -> None:
        parent = self._parent(path)
        if parent and parent not in self.state["dirs"]:
            raise ToolError(f"no such directory '{parent}'")

    def make_dir(self, path: str) -> dict:
        if not path.startswith("/"):
            raise ToolError("path must be absolute")
        if path in self.state["dirs"]:
            raise ToolError(f"directory '{path}' already exists")
        self._require_parent(path)
        self.state["dirs"].add(path)
        return {"dir": path}

    def write_file(self, path: str, content: str) -> dict:
        self._require_parent(path)
        self.state["files"][path] = content
        return {"path": path, "bytes": len(content)}

    def append_line(self, path: str, text: str) -> dict:
        self._require_file(path)
        self.state["files"][path] += "\n" + text
        return {"path": path, "bytes": len(self.state["files"][path])}

    def read_file(self, path: str) -> dict:
        return {"path": path, "content": self._require_file(path)}

    def grep_file(self, path: str, substring: str) -> dict:
        content = self._require_file(path)
        lines = [line for line in content.split("\n") if substring in line]
        return {"path": path, "lines": lines, "count": len(lines)}

    def copy_file(self, src: str, dst: str) -> dict:
        content = self._require_file(src)
        self._require_parent(dst)
        self.state["files"][dst] = content
        return {"src": src, "dst": dst}

    def move_file(self, src: str, dst: str) -> dict:
        self.copy_file(src=src, dst=dst)
        del self.state["files"][src]
        return {"src": src, "dst": dst}

    def delete_file(self, path: str) -> dict:
        self._require_file(path)
        del self.state["files"][path]
        return {"deleted": path}

    def list_dir(self, path: str) -> dict:
        if path not in self.state["dirs"]:
            raise ToolError(f"no such directory '{path}'")
        entries = sorted(
            {p for p in self.state["files"] if self._parent(p) == path}
            | {d for d in self.state["dirs"] if self._parent(d) == path}
        )
        return {"dir": path, "entries": entries}


# --------------------------------------------------------------------------- orders


class OrdersEnv(EnvBase):
    """Mock order/CRM backend: customers, products with stock, orders."""

    domain = "orders"
    TOOL_NAMES = (
        "find_customer",
        "list_products",
        "get_order",
        "create_order",
        "add_item",
        "apply_discount",
        "submit_order",
        "cancel_order",
        "update_status",
    )

    _FIRST = ["ava", "ben", "cara", "dev", "elif", "farid", "gina", "hugo", "iris", "jon"]
    _LAST = ["lopez", "meyer", "novak", "osei", "patel", "quinn", "rossi", "sato", "tran", "usman"]

    def _build(self, rng: random.Random) -> None:
        firsts = self._FIRST[:]
        lasts = self._LAST[:]
        rng.shuffle(firsts)
        rng.shuffle(lasts)
        customers = {}
        for i, (first, last) in enumerate(zip(firsts, lasts), start=1):
            cid = f"CUST-{i:03d}"
            customers[cid] = {
                "customer_id": cid,
                "email": f"{first}.{last}@example.com",
                "name": f"{first.capitalize()} {last.capitalize()}",
                "tier": rng.choice(TIERS),
            }
        products = {}
        for i in range(8):
            sku = f"SKU-{chr(65 + i)}{rng.randint(1, 9)}"
            products[sku] = {"sku": sku, "price": rng.randint(5, 60), "stock": rng.randint(60, 120)}
        orders = {}
        for i in range(1, 11):
            oid = f"ARCH-{100 + i}"
            items = [
                {"sku": rng.choice(sorted(products)), "qty": rng.randint(1, 4)}
                for _ in range(rng.randint(1, 3))
            ]
            discount = rng.choice([0, 0, 5, 10])
            subtotal = sum(products[it["sku"]]["price"] * it["qty"] for it in items)
            orders[oid] = {
                "order_id": oid,
                "customer_id": rng.choice(sorted(customers)),
                "items": items,
                "discount": discount,
                "status": "archived",
                "total": round(subtotal * (100 - discount) / 100, 2),
            }
        self.state = {
            "customers": customers,
            "products": products,
            "orders": orders,
            "next_order": 1001,
        }

    def snapshot(self) -> dict:
        return {
            "customers": deepcopy(self.state["customers"]),
            "products": deepcopy(self.state["products"]),
            "orders": deepcopy(self.state["orders"]),
        }

    def _order(self, order_id: str) -> dict:
        if order_id not in self.state["orders"]:
            raise ToolError(f"no such order '{order_id}'")
        return self.state["orders"][order_id]

    def find_customer(self, email: str) -> dict:
        for cust in self.state["customers"].values():
            if cust["email"] == email:
                return deepcopy(cust)
        raise ToolError(f"no customer with email '{email}'")

    def list_products(self) -> dict:
        return {"products": deepcopy(list(self.state["products"].values()))}

    def get_order(self, order_id: str) -> dict:
        return deepcopy(self._order(order_id))

    def create_order(self, customer_id: str) -> dict:
        if customer_id not in self.state["customers"]:
            raise ToolError(f"no such customer '{customer_id}'")
        oid = f"ORD-{self.state['next_order']}"
        self.state["next_order"] += 1
        self.state["orders"][oid] = {
            "order_id": oid,
            "customer_id": customer_id,
            "items": [],
            "discount": 0,
            "status": "draft",
            "total": None,
        }
        return {"order_id": oid}

    def add_item(self, order_id: str, sku: str, qty: int) -> dict:
        order = self._order(order_id)
        if order["status"] != "draft":
            raise ToolError(f"order '{order_id}' is not a draft")
        if sku not in self.state["products"]:
            raise ToolError(f"no such product '{sku}'")
        if not isinstance(qty, int) or qty < 1:
            raise ToolError("qty must be a positive integer")
        if qty > self.state["products"][sku]["stock"]:
            raise ToolError(f"insufficient stock for '{sku}'")
        order["items"].append({"sku": sku, "qty": qty})
        return {"order_id": order_id, "items": len(order["items"])}

    def apply_discount(self, order_id: str, percent: int) -> dict:
        order = self._order(order_id)
        if order["status"] != "draft":
            raise ToolError(f"order '{order_id}' is not a draft")
        if not isinstance(percent, int) or not 1 <= percent <= 50:
            raise ToolError("percent must be an integer between 1 and 50")
        order["discount"] = percent
        return {"order_id": order_id, "discount": percent}

    def submit_order(self, order_id: str) -> dict:
        order = self._order(order_id)
        if order["status"] != "draft":
            raise ToolError(f"order '{order_id}' is not a draft")
        if not order["items"]:
            raise ToolError("cannot submit an empty order")
        needed: dict[str, int] = {}
        for it in order["items"]:
            needed[it["sku"]] = needed.get(it["sku"], 0) + it["qty"]
        for sku, qty in needed.items():
            if qty > self.state["products"][sku]["stock"]:
                raise ToolError(f"insufficient stock for '{sku}'")
        for sku, qty in needed.items():
            self.state["products"][sku]["stock"] -= qty
        subtotal = sum(
            self.state["products"][it["sku"]]["price"] * it["qty"] for it in order["items"]
        )
        order["total"] = round(subtotal * (100 - order["discount"]) / 100, 2)
        order["status"] = "submitted"
        return {"order_id": order_id, "status": "submitted", "total": order["total"]}

    def cancel_order(self, order_id: str) -> dict:
        order = self._order(order_id)
        if order["status"] != "submitted":
            raise ToolError(f"only submitted orders can be cancelled, '{order_id}' is {order['status']}")
        for it in order["items"]:
            self.state["products"][it["sku"]]["stock"] += it["qty"]
        order["status"] = "cancelled"
        return {"order_id": order_id, "status": "cancelled"}

    def update_status(self, order_id: str, status: str) -> dict:
        order = self._order(order_id)
        allowed = {"submitted": "shipped", "shipped": "delivered"}
        if allowed.get(order["status"]) != status:
            raise ToolError(f"cannot move order '{order_id}' from {order['status']} to {status}")
        order["status"] = status
        return {"order_id": order_id, "status": status}


# --------------------------------------------------------------------------- registry

ENVS: dict[str, type[EnvBase]] = {
    "pipeline": PipelineEnv,
    "files": FilesEnv,
    "orders": OrdersEnv,
}


def make_env(domain: str, seed: int) -> EnvBase:
    return ENVS[domain](seed)


TOOL_SPECS: dict[str, list[ToolSpec]] = {
    "pipeline": [
        make_spec("load_dataset", "Copy a source dataset into the workspace as a new table.",
                  {"source": "string", "dest": "string"}),
        make_spec("filter_rows", "Filter rows of a table by comparing one column (op: eq|ne|gt|gte|lt|lte) to a value; write result to a new table.",
                  {"src": "string", "dest": "string", "column": "string", "op": "string",
                   "value": ["string", "number"]}),
        make_spec("aggregate", "Group a table by a column and aggregate another column (fn: sum|count|avg|min|max); output column is '<fn>_<column>'.",
                  {"src": "string", "dest": "string", "group_by": "string", "column": "string",
                   "fn": "string"}),
        make_spec("join_tables", "Inner-join two tables on a column; right columns override left on clash.",
                  {"left": "string", "right": "string", "dest": "string", "on": "string"}),
        make_spec("sort_table", "Sort a table by a column ('asc' or 'desc') into a new table.",
                  {"src": "string", "dest": "string", "column": "string", "order": "string"}),
        make_spec("get_table", "Return all rows of a workspace table.", {"name": "string"}),
    ],
    "files": [
        make_spec("make_dir", "Create a directory (parent must exist).", {"path": "string"}),
        make_spec("write_file", "Create or overwrite a file with exact content (parent dir must exist).",
                  {"path": "string", "content": "string"}),
        make_spec("append_line", "Append a newline followed by the given text to an existing file.",
                  {"path": "string", "text": "string"}),
        make_spec("read_file", "Read a file's content.", {"path": "string"}),
        make_spec("grep_file", "Return the lines of a file containing a substring, in order.",
                  {"path": "string", "substring": "string"}),
        make_spec("copy_file", "Copy a file to a new path (destination parent must exist).",
                  {"src": "string", "dst": "string"}),
        make_spec("move_file", "Move a file to a new path (destination parent must exist).",
                  {"src": "string", "dst": "string"}),
        make_spec("delete_file", "Delete a file.", {"path": "string"}),
        make_spec("list_dir", "List entries directly under a directory.", {"path": "string"}),
    ],
    "orders": [
        make_spec("find_customer", "Look up a customer record by email.", {"email": "string"}),
        make_spec("list_products", "List all products with price and current stock.", {}),
        make_spec("get_order", "Fetch an order (works for archived orders too).", {"order_id": "string"}),
        make_spec("create_order", "Create a new draft order for a customer id; returns the order id.",
                  {"customer_id": "string"}),
        make_spec("add_item", "Add qty units of a sku to a draft order.",
                  {"order_id": "string", "sku": "string", "qty": "integer"}),
        make_spec("apply_discount", "Set a percent discount (1-50) on a draft order.",
                  {"order_id": "string", "percent": "integer"}),
        make_spec("submit_order", "Submit a draft order: decrements stock, computes the total.",
                  {"order_id": "string"}),
        make_spec("cancel_order", "Cancel a submitted order and restock its items.", {"order_id": "string"}),
        make_spec("update_status", "Advance a submitted order to 'shipped', or shipped to 'delivered'.",
                  {"order_id": "string", "status": "string"}),
    ],
}

TOOL_NAMES: dict[str, list[str]] = {d: [s.name for s in specs] for d, specs in TOOL_SPECS.items()}
