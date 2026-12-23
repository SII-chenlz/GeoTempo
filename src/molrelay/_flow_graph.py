"""Opt-in CUDA graph for one cached Flow evaluation."""

from dataclasses import replace
from functools import cache

import torch

from .features import relative_pairs


@cache
def _capture_stream(device):
    # Reusing one side stream per device also reuses its cuBLAS workspace
    # across batches. Never cache a graph or the model's tensors here.
    return torch.cuda.Stream(device=device)


class FlowGraph:
    """One graph per rollout. Only capture when the history stops growing."""

    def __init__(self, model, history, mask, history_frames, use_cache, cell, pbc):
        if not use_cache or model.config.local_attention or model.config.flow_history_query != "same_atom":
            raise ValueError("cuda_graph requires cache, same_atom and local_attention=false")
        if cell is not None or pbc is not None:
            raise ValueError("cuda_graph requires nonperiodic batches")
        if not history.is_cuda or history.dtype != torch.float32:
            raise ValueError("cuda_graph requires CUDA float32 inference")
        self.model = model
        self.history_frames = history_frames
        self.cache = None
        self.graph = None
        self.warmups = 0
        self.q = torch.empty_like(history[:, -1], memory_format=torch.contiguous_format)
        self.clocks = history.new_empty(len(history))
        # nonzero() cannot run inside capture. Only fix the candidate indices.
        # Distances, directions and cutoff weights still follow every ODE stage.
        self.edges = relative_pairs(history[:, -1], mask).edge_index

    def bind(self, cache):
        if cache.frames < self.history_frames:
            return cache
        if self.cache is None:
            # The anchor may alias the input trajectory. All projections and the
            # reference are newly allocated by encode_history for this rollout.
            self.cache = replace(cache, anchor=cache.anchor.clone())
        else:
            self.cache.anchor.copy_(cache.anchor)
            self.cache.anchor_reference.copy_(cache.anchor_reference)
            for dst, src in zip(self.cache.kv, cache.kv):
                for previous, current in zip(dst, src):
                    previous.copy_(current)
        return self.cache

    def _predict(self):
        return self.model.predict_cached(self.q, self.clocks, self.cache, candidate_edges=self.edges)

    def replay(self, q, clocks):
        self.q.copy_(q)
        self.clocks.copy_(clocks)
        if self.graph is None:
            with torch.cuda.device(q.device):
                stream = _capture_stream(q.device)
                current = torch.cuda.current_stream(q.device)
                stream.wait_stream(current)
                if self.warmups < 3:
                    # Use real solver stages for warmup, keeping the NFE count.
                    with torch.cuda.stream(stream):
                        velocity = self._predict()
                    current.wait_stream(stream)
                    velocity.record_stream(current)
                    self.warmups += 1
                    return velocity
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph, stream=stream):
                    self.velocity = self._predict()
        self.graph.replay()
        # The integrator projects this into fresh storage before the next call.
        return self.velocity
