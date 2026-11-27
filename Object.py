import numpy as np


class Object:
    def __init__(self, pos, plot_color="b", track_id=None, ts=None):
        assert pos.shape[0] == 2  # [x,y] x n_timesteps
        assert np.all(np.isfinite(pos)), "No nans allowed"
        self.pos = pos
        self.plot_color = plot_color  # matplotlib format
        self.track_id = track_id  # int representing the ground truth track id
        self.set_ts(list(range(pos.shape[1]))) if ts is None else self.set_ts(ts)

    def set_ts(self, ts):
        ts = list(ts) if isinstance(ts, np.ndarray) else ts
        assert isinstance(ts, list)
        assert len(ts) == self.pos.shape[1]
        assert np.all(np.isfinite(ts)), "No nans allowed"
        self.ts = ts

    def __repr__(self):
        # Show ts as a range if it has no gaps, else as its first and last value.
        # Do not assert here: Jupyter calls repr() to display a list of objects.
        ts = self.ts
        if len(ts) == 0:
            ts_str = "[]"
        elif list(ts) == list(range(int(ts[0]), int(ts[0]) + len(ts))):
            ts_str = f"range({int(ts[0])},{int(ts[0]) + len(ts)})"
        else:
            ts_str = f"[{ts[0]}, ..., {ts[-1]}] ({len(ts)} values, not consecutive)"
        return f"Object(pos={str(self.pos.shape)}, plot_color={self.plot_color}, track_id={self.track_id}, ts={ts_str})"


class ObjectWithUncertainty(Object):
    def __init__(self, pos, cov=None, samples=None, plot_color="b", track_id=None, ts=None):
        super().__init__(pos, plot_color, track_id, ts)
        self._set_uncertainty(cov, samples)

    def _set_uncertainty(self, cov, samples):
        self.cov = None
        self.samples = None

        if cov is not None:
            assert self.pos.shape[1] == cov.shape[2]  # n_timesteps must match
            assert self.pos.shape[0] == cov.shape[0] and self.pos.shape[0] == cov.shape[1]  # dimensions must match
            self.cov = cov
        if samples is not None:
            assert self.pos.shape[1] == samples.shape[2]  # n_timesteps must match
            self.samples = samples
