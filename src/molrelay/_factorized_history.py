"""Frame-wise spatial attention followed by causal same-atom attention."""

from .causal import attend_values


class FactorizedHistoryAttention:
    """Use the same projected queries and keys in both attention stages."""

    def __init__(self, valid, visible_frames, *, frame_attention=None):
        self.batch, self.frames, self.atoms = valid.shape
        self.frame_attention = frame_attention
        if frame_attention is None:
            self.space_mask = (valid[..., :, None] & valid[..., None, :]).flatten(0, 1)
        atom_valid = valid.transpose(1, 2)
        self.time_mask = (atom_valid[..., :, None] & atom_valid[..., None, :] & visible_frames).flatten(0, 1)

    def _by_frame(self, tensor):
        return tensor.unflatten(2, (self.frames, self.atoms)).transpose(1, 2).flatten(0, 1)

    def _by_atom(self, tensor):
        return tensor.unflatten(2, (self.frames, self.atoms)).permute(0, 3, 1, 2, 4).flatten(0, 1)

    def __call__(self, query, key, scalar, vector):
        if self.frame_attention is None:
            spatial_inputs = [self._by_frame(tensor) for tensor in (query, key, scalar, vector)]
            frame_values = attend_values(*spatial_inputs, self.space_mask)
            spatial_values = [
                value.unflatten(0, (self.batch, self.frames)).transpose(1, 2).flatten(2, 3)
                for value in frame_values
            ]
        else:
            spatial_values = self.frame_attention(query, key, scalar, vector)

        # Temporal values already contain the same-frame spatial interactions.
        time_inputs = [self._by_atom(tensor) for tensor in (query, key, *spatial_values)]
        time_values = attend_values(*time_inputs, self.time_mask)
        return tuple(
            value.unflatten(0, (self.batch, self.atoms)).permute(0, 2, 3, 1, 4).flatten(2, 3)
            for value in time_values
        )
