"""Overlap data preparation with the training step via one producer thread.

The streaming parquet loader does ~46 ms of CPU work per micro-batch (parquet
read + ``to_pylist`` + tokenization) while the GPU step takes ~1 s.  Running that
work in the training thread serializes it with forward/backward, so the GPU sits
idle for those 46 ms every micro-batch.

Why a thread and not ``DataLoader(num_workers=K)``:

* the dataset has a checkpointable ``(pq_idx, rg_idx)`` cursor that each rank
  derives from its own rank id, so real worker processes would need a new
  sharding scheme (``rg_idx = ddp_rank + worker_id * world_size``, stride
  ``world_size * K``) and per-worker cursors, and any state a worker keeps is
  invisible to the main process at checkpoint time;
* we do not need extra *parallelism*.  The pipeline can produce ~700k tokens/s
  while training consumes ~31k tokens/s per rank; we only need the production to
  happen concurrently with the ~1 s GPU step.  One thread suffices because both
  pyarrow and the HuggingFace fast tokenizer release the GIL, and the training
  thread spends that step issuing CUDA launches (also GIL-released).

The queue is bounded, so the producer can never run arbitrarily far ahead: it
blocks when ``depth`` batches are ready.  This matters for resume, where reading
too far ahead would silently consume data that a restart would re-read.
"""

import queue
import threading
import weakref

__all__ = ["PrefetchIterator"]


class PrefetchIterator:
    """Turn an iterator into one that is filled by a background thread.

    ``depth`` batches are kept ready at any time.  Iteration order, contents and
    the per-batch state dict are exactly those of ``source``; the only difference
    is which thread executes the producer side.
    """

    _STOP = object()

    def __init__(self, source, depth: int = 4):
        self._source = source
        self._queue = queue.Queue(maxsize=max(1, int(depth)))
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._produce, name="prefetch-data", daemon=True
        )
        self._thread.start()
        # A dropped iterator (epoch end, `max_steps`, an exception in the training
        # loop) must not leave a producer blocked on a full queue forever.
        weakref.finalize(self, self._stop.set)

    # -- producer side (runs in the background thread) ----------------------

    def _emit(self, item) -> bool:
        """Put ``item``, giving up if the consumer went away."""
        while True:
            try:
                self._queue.put(item, timeout=0.5)
                return True
            except queue.Full:
                if self._stop.is_set():
                    return False

    def _produce(self):
        try:
            for batch in self._source:
                if not self._emit(batch):
                    break
        except BaseException as exc:  # noqa: BLE001 - must reach the main thread
            # A failure in parquet/tokenization has to surface where the training
            # loop can fail loudly, not vanish in a daemon thread and hang the run
            # on an empty queue.
            self._emit(exc)
        finally:
            # Close the source from the thread that owns it (closing a generator
            # from another thread raises "generator already executing").
            close = getattr(self._source, "close", None)
            if close is not None:
                try:
                    close()
                except BaseException:  # noqa: BLE001
                    pass
            self._emit(self._STOP)

    # -- consumer side (runs in the training thread) -----------------------

    def __iter__(self):
        return self

    def __next__(self):
        item = self._queue.get()
        if item is self._STOP:
            raise StopIteration
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self._stop.set()
        # Unblock a producer waiting for queue space so it can observe the flag.
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass

    def __del__(self):
        try:
            self.close()
        except BaseException:  # noqa: BLE001
            pass
