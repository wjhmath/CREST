"""Replay the audited single-partition inference on one fixed k=10 graph per pair."""
import ast
import copy
import hashlib
import inspect
import json
import logging
import random
import runpy
import sys
import textwrap
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

LOG = logging.getLogger("matched_input_leiden")


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def file_sha(path):
    out = hashlib.sha256()
    with Path(path).open("rb") as fin:
        for chunk in iter(lambda: fin.read(1048576), b""):
            out.update(chunk)
    return out.hexdigest()


def one_candidate(function):
    """The same two literal-grid substitutions as historical REAL10, with variable r."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    need(len(defs) == 1 and not defs[0].decorator_list, "Unexpected frozen inference function")
    counts = {"k": 0, "r": 0}
    symbol = "_crest_matched_leiden_resolution"
    class Grids(ast.NodeTransformer):
        def visit_List(self, node):
            if all(isinstance(x, ast.Constant) for x in node.elts):
                values = tuple(x.value for x in node.elts)
                if values == (5, 10, 15):
                    counts["k"] += 1
                    node.elts = [ast.Constant(value=10)]
                elif values == (0.1, 0.2, 0.3, 0.5, 0.8):
                    counts["r"] += 1
                    node.elts = [ast.Name(id=symbol, ctx=ast.Load())]
            return self.generic_visit(node)
        visit_Tuple = visit_List
    Grids().visit(tree)
    need(counts == {"k": 1, "r": 1}, "Frozen k/resolution grids differ from the audited source")
    ns = dict(function.__globals__)
    ast.fix_missing_locations(tree)
    exec(compile(tree, function.__code__.co_filename, "exec"), ns)
    return ns[function.__name__], symbol


def rng_state(np, torch):
    return random.getstate(), np.random.get_state(), torch.random.get_rng_state()


def set_rng(state, np, torch):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.random.set_rng_state(state[2])


def archived_rng(path, np, torch):
    entry = json.loads(Path(path).read_text())["T5"]
    v, seq, g = entry["python"]
    alg, keys, pos, has_g, numpy_g = entry["numpy"]
    return ((v, tuple(seq), g), (alg, np.asarray(keys, dtype=np.uint32), pos, has_g, numpy_g),
            torch.tensor(entry["torch_cpu"], dtype=torch.uint8))


def replay_legacy_rng(pair, frozen, fused, np, post_audit):
    frozen["setup_seed"](pair["seed"])
    ds = frozen["ScDataset"](pair["data_path"], **post_audit["preprocessing"])
    x = ds.data.numpy().copy()
    del ds
    cl_path = Path(pair["arms"]["FULL"]["prediction"]).with_name("embeddings_cl.npy")
    need(file_sha(cl_path) == post_audit["inputs_sha256"][str(cl_path)], "CL cache digest changed")
    cl = np.load(cl_path, allow_pickle=False)
    z, _, _ = frozen["adaptive_dim_fusion"](cl, x, log=LOG)
    need(z.shape == fused.shape and np.allclose(z, fused, rtol=1e-5, atol=1e-6),
         "Could not reproduce the historical pre-inference RNG via the frozen C5 step")


def array_digest(h, values, np):
    arr = np.ascontiguousarray(values)
    h.update(str(arr.shape).encode() + b"/" + str(arr.dtype).encode() + b"/")
    h.update(memoryview(arr).cast("B"))


def matrix_digest(matrix, np):
    from scipy import sparse
    h = hashlib.sha256()
    if sparse.issparse(matrix):
        csr = matrix.tocsr()
        array_digest(h, np.asarray(csr.shape, dtype=np.int64), np)
        for value in (csr.indptr, csr.indices, csr.data):
            array_digest(h, value, np)
    else:
        array_digest(h, matrix, np)
    return h.hexdigest()


def igraph_digest(graph, np):
    h = hashlib.sha256()
    array_digest(h, np.asarray([graph.vcount(), graph.is_directed()], dtype=np.int64), np)
    array_digest(h, np.asarray(graph.get_edgelist(), dtype=np.int64), np)
    if "weight" in graph.es.attributes():
        array_digest(h, np.asarray(graph.es["weight"]), np)
    return h.hexdigest()


def same_partition(labels, expected, pd):
    pairs = pd.DataFrame({"a": labels, "b": expected}).drop_duplicates()
    return pairs.a.is_unique and pairs.b.is_unique


class NoSmallCommunity(BaseException):
    """An ordinary Leiden partition has no small cluster; the caller returns zero flags."""
    def __init__(self, labels):
        self.labels = labels


class FixedGraph:
    """Reuse Scanpy matrices, or pin the graph at a direct igraph/Leiden solver boundary."""
    def __init__(self, np, torch):
        self.np, self.torch = np, torch
        self.enabled = True
        self.reset()

    def reset(self):
        self.recipe = None
        self.raw_graph = None
        self.raw_weight_sha = None
        self.custom_graph = None
        self.in_solver = False
        self.raw_sha = None
        self.graph_sha = None
        self.backend = None
        self.resolution = 0.5
        self.neighbor_calls = 0
        self.solver_calls = 0
        self.raw_rebuilt = False
        self.cutoff_count = None

    def check_empty_calls(self, labels):
        if self.resolution == 0.5 or self.cutoff_count is None:
            return
        labels = self.np.asarray(labels).astype(str)
        sizes = self.np.unique(labels, return_counts=True)[1]
        if len(sizes) and sizes.min() >= self.cutoff_count:
            # At low r the original ensemble can switch to a fallback partition.
            # The comparator calls the actual requested partition, with no rare cells.
            raise NoSmallCommunity(labels)

    def neighbors(self, fn):
        def run(adata, *args, **kwargs):
            if not self.enabled:
                return fn(adata, *args, **kwargs)
            sig = inspect.signature(fn)
            bound = sig.bind(adata, *args, **kwargs)
            bound.apply_defaults()
            params = bound.arguments
            need(params.get("n_neighbors") == 10 and not params.get("copy", False),
                 "Unexpected frozen Scanpy neighbors recipe")
            self.neighbor_calls += 1
            key = params.get("key_added") or "neighbors"
            if self.recipe is None:
                result = fn(adata, *args, **kwargs)
                meta = copy.deepcopy(adata.uns[key])
                conn = meta.get("connectivities_key", "connectivities")
                dist = meta.get("distances_key", "distances")
                graphs = {name: adata.obsp[name] for name in (conn, dist) if name in adata.obsp}
                need(conn in graphs, "Frozen neighbors did not produce a connectivity graph")
                self.graph_sha = matrix_digest(graphs[conn], self.np)
                self.recipe = (key, meta, graphs, conn, rng_state(self.np, self.torch))
                return result
            prev_key, meta, graphs, _, after = self.recipe
            need(key == prev_key, "Native Scanpy graph key changed")
            adata.uns[key] = copy.deepcopy(meta)
            for name, graph in graphs.items():
                adata.obsp[name] = graph
            set_rng(after, self.np, self.torch)
            return None
        return run

    def scanpy_solver(self, fn):
        def run(adata, *args, **kwargs):
            if not self.enabled:
                return fn(adata, *args, **kwargs)
            params = inspect.signature(fn).bind(adata, *args, **kwargs)
            params.apply_defaults()
            cfg = params.arguments
            need(float(cfg["resolution"]) == self.resolution, "Unexpected Scanpy resolution")
            self.solver_calls += 1
            explicit = cfg.get("adjacency") is not None
            if explicit:
                adj = cfg["adjacency"]
            else:
                neighbors_key = cfg.get("neighbors_key") or "neighbors"
                obsp_key = cfg.get("obsp") or adata.uns[neighbors_key].get(
                    "connectivities_key", "connectivities")
                adj = adata.obsp[obsp_key]
            current_sha = matrix_digest(adj, self.np)
            if self.recipe is not None:
                self.backend = "Scanpy Leiden"
                need(current_sha == self.graph_sha, "Native Scanpy connectivity graph changed")
            else:
                self.backend = "Scanpy Leiden (native supplied adjacency)"
                if self.custom_graph is None:
                    self.custom_graph, self.graph_sha = adj, current_sha
                need(current_sha == self.graph_sha, "Native Scanpy supplied adjacency changed")
                self.raw_rebuilt |= adj is not self.custom_graph
                if explicit:
                    cfg["adjacency"] = self.custom_graph
                else:
                    adata.obsp[obsp_key] = self.custom_graph
            self.in_solver = True
            try:
                result = fn(*params.args, **params.kwargs)
            finally:
                self.in_solver = False
            if self.custom_graph is not None:
                need(matrix_digest(self.custom_graph, self.np) == self.graph_sha,
                     "Leiden modified the fixed adjacency")
            output = result if cfg.get("copy") else adata
            label_key = cfg.get("key_added") or "leiden"
            if label_key in output.obs:
                self.check_empty_calls(output.obs[label_key])
            return result
        return run

    def raw_solver(self, fn):
        def run(graph, *args, **kwargs):
            if not self.enabled or self.in_solver:
                return fn(graph, *args, **kwargs)
            bound = inspect.signature(fn).bind(graph, *args, **kwargs)
            bound.apply_defaults()
            params = bound.arguments
            extra = params.get("kwargs", {})
            resolution = kwargs.get("resolution_parameter", params.get("resolution",
                                     extra.get("resolution_parameter")))
            need(resolution is not None and float(resolution) == self.resolution,
                 "Unrecognized native Leiden resolution argument")
            self.solver_calls += 1
            sha = igraph_digest(graph, self.np)
            weights = params.get("weights", kwargs.get("weights"))
            if isinstance(weights, str):
                weights = graph.es[weights]
            weight_sha = None
            if weights is not None:
                h = hashlib.sha256()
                array_digest(h, self.np.asarray(weights, dtype=self.np.float64), self.np)
                weight_sha = h.hexdigest()
            if self.raw_graph is None:
                self.raw_graph, self.raw_sha, self.raw_weight_sha = graph, sha, weight_sha
                self.graph_sha = hashlib.sha256((sha + "/" + str(weight_sha)).encode()).hexdigest()
                self.backend = ("leidenalg.find_partition" if fn.__name__ == "find_partition"
                                else "igraph.Graph.community_leiden")
            need(sha == self.raw_sha and weight_sha == self.raw_weight_sha,
                 "Direct Leiden graph or solver weights changed")
            self.raw_rebuilt |= graph is not self.raw_graph
            self.in_solver = True
            try:
                result = fn(self.raw_graph, *args, **kwargs)
            finally:
                self.in_solver = False
            if hasattr(result, "membership"):
                self.check_empty_calls(result.membership)
            return result
        return run

    @contextmanager
    def hooks(self):
        with ExitStack() as stack:
            try:
                import scanpy as sc
            except ImportError:
                sc = None
            if sc is not None:
                stack.enter_context(patch.object(sc.pp, "neighbors", self.neighbors(sc.pp.neighbors)))
                stack.enter_context(patch.object(sc.tl, "leiden", self.scanpy_solver(sc.tl.leiden)))
            try:
                import leidenalg
            except ImportError:
                leidenalg = None
            if leidenalg is not None:
                stack.enter_context(patch.object(leidenalg, "find_partition",
                                                 self.raw_solver(leidenalg.find_partition)))
            try:
                import igraph
            except ImportError:
                igraph = None
            if igraph is not None and hasattr(igraph.Graph, "community_leiden"):
                stack.enter_context(patch.object(igraph.Graph, "community_leiden",
                                                 self.raw_solver(igraph.Graph.community_leiden)))
            yield


def sweep(pair, fused_path, cached_single, post_audit, core, resolutions, evidence=None):
    import numpy as np
    import pandas as pd
    import torch
    core = Path(core).resolve()
    source = core / "run_rarecell.py"
    expected = post_audit["inputs_sha256"]
    need(file_sha(source) == expected[str(source)], f"Frozen inference source changed: {source}")
    fused_path = Path(fused_path)
    need(file_sha(fused_path) == expected[str(fused_path)], "Fused embedding SHA-256 changed")
    fused = np.load(fused_path, allow_pickle=False)
    n = len(cached_single)
    need(fused.ndim == 2 and len(fused) == n and np.isfinite(fused).all(), "Invalid fused input")
    exp_labels = cached_single["predicted_label"].astype(str).to_numpy()
    exp_flags = cached_single["is_rare_pred"].astype(str).str.strip().str.lower().map(
        {"0": 0, "0.0": 0, "false": 0, "1": 1, "1.0": 1, "true": 1})
    need(exp_flags.notna().all(), "Invalid audited single-Leiden flags")
    levels = [float(r) for r in resolutions]
    need(0.5 in levels and len(set(levels)) == len(levels), "Invalid resolution sweep")
    cutoff = float(post_audit["rare_threshold"])
    graph = FixedGraph(np, torch)
    # Limit patched module scope to this pair (the compute driver uses separate processes).
    sys.path.insert(0, str(core))
    try:
        with graph.hooks():
            frozen = runpy.run_path(str(source), run_name="_crest_matched_input_frozen")
            frozen["setup_seed"](pair["seed"])
            method, rkey = one_candidate(frozen["unsupervised_leiden_t5"])
            snapshot = post_audit.get("rng_snapshot")
            origin = "frozen task seed; default prediction verified"
            state = rng_state(np, torch)
            if snapshot:
                need(file_sha(snapshot) == expected[str(snapshot)], "T5 RNG snapshot changed")
                state = archived_rng(snapshot, np, torch)
                origin = "archived T5 RNG snapshot"

            def single(level):
                graph.resolution = level
                graph.neighbor_calls = graph.solver_calls = 0
                method.__globals__[rkey] = level
                set_rng(state, np, torch)
                graph.cutoff_count = n * cutoff
                try:
                    raw_flags, raw_labels = method(fused, rare_threshold=cutoff, log=LOG)
                except NoSmallCommunity as empty:
                    raw_labels, raw_flags = empty.labels, np.zeros(n, dtype=int)
                flags, labels = np.asarray(raw_flags), np.asarray(raw_labels).astype(str)
                need(graph.solver_calls >= 1 and graph.graph_sha is not None,
                     "Unrecognized frozen graph/Leiden call; inspect " + str(source))
                if graph.recipe is not None and graph.backend == "Scanpy Leiden":
                    _, _, graphs, conn, _ = graph.recipe
                    need(matrix_digest(graphs[conn], np) == graph.graph_sha,
                         "Frozen Leiden modified the connectivity matrix")
                elif graph.raw_graph is not None:
                    need(igraph_digest(graph.raw_graph, np) == graph.raw_sha,
                         "Frozen Leiden modified its graph")
                need(labels.shape == (n,) and flags.shape == (n,) and np.isin(flags, [0, 1]).all(),
                     "Invalid native partition or rare calls")
                need(not np.isin(np.char.lower(labels), ["", "-1", "nan", "none"]).any(),
                     "Missing native Leiden membership")
                _, inv, sizes = np.unique(labels, return_inverse=True, return_counts=True)
                counts = sizes[inv]
                need(any(np.array_equal(flags, m) for m in (counts < n*cutoff, counts < int(n*cutoff))),
                     f"Native single partition/rareness rule mismatch at resolution {level}")
                return labels, flags.astype(int)

            def matches(pred):
                return same_partition(pred[0], exp_labels, pd) and np.array_equal(pred[1], exp_flags)

            default = single(0.5)
            if not matches(default) and snapshot is None:
                graph.reset()
                # C5 may itself call Leiden. Restore the real functions during this RNG replay.
                # It is preprocessing-only and the resulting Z must equal the saved fused input.
                with patch.object(graph, "enabled", False):
                    replay_legacy_rng(pair, frozen, fused, np, post_audit)
                state = rng_state(np, torch)
                origin = "frozen preprocessing and C5 RNG replay"
                default = single(0.5)
            need(matches(default), "Default r=0.5 did not reproduce audited partition and rare flags")
            for level in levels:
                labels, flags = default if level == 0.5 else single(level)
                if evidence is not None:
                    evidence.update(backend=graph.backend, graph_sha256=graph.graph_sha,
                                    n_neighbors=10, default_partition_and_flags_match=True,
                                    rng_source=origin, rare_threshold=cutoff,
                                    direct_graph_rematerialized=graph.raw_rebuilt)
                yield level, labels, flags
    finally:
        sys.path.remove(str(core))
