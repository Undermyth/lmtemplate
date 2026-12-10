import os
from collections import deque
from typing import Dict, Optional
import pyarrow.parquet as pq

import torch
from torch.utils.data import IterableDataset

try:  # imported as ``data.stream_parquet`` (train.py / test.py)
    from .prefetch import PrefetchIterator
except ImportError:  # run as a plain script with the repo root on sys.path
    from data.prefetch import PrefetchIterator

def is_ddp():
    # TODO is there a proper way
    return int(os.environ.get('RANK', -1)) != -1

def get_dist_info():
    if is_ddp():
        assert all(var in os.environ for var in ['RANK', 'LOCAL_RANK', 'WORLD_SIZE'])
        ddp_rank = int(os.environ['RANK'])
        ddp_local_rank = int(os.environ['LOCAL_RANK'])
        ddp_world_size = int(os.environ['WORLD_SIZE'])
        return True, ddp_rank, ddp_local_rank, ddp_world_size
    else:
        return False, 0, 0, 1

def list_parquet_files(data_dir):
    """ Looks into a data dir and returns full paths to all parquet files. """
    parquet_files = sorted([
        f for f in os.listdir(data_dir)
        if f.endswith('.parquet') and not f.endswith('.tmp')
    ])
    parquet_paths = [os.path.join(data_dir, f) for f in parquet_files]
    return parquet_paths


class StreamingParquet(IterableDataset):
    
    def __init__(
        self,
        parquet_dir: str,
        batch_size: int,
        seq_len: int,
        tokenizer,
        ddp_rank: int,
        world_size: int,
        device: str = 'cuda',
        tokenizer_batch_size: int = 128,    # just for tokenizer efficiency, will not influence training batch size
        tokenizer_threads: int = 8,
        split: str = 'train',
        state_dict: Optional[Dict[str, int]] = None,
        prefetch_batches: int = 4,          # ready-made batches kept ahead by the
                                            # prefetch thread; 0 disables prefetching
    ):
        super().__init__()
        self.parquet_dir = parquet_dir
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        self.device = device
        self.split = split
        self.tokenizer_batch_size = tokenizer_batch_size
        self.tokenizer_threads = tokenizer_threads
        self.pq_idx = state_dict['pq_idx'] if state_dict is not None else 0
        self.rg_idx = state_dict['rg_idx'] if state_dict is not None else None
        if state_dict is not None:
            print(f'[streaming parquet] start loader at pq_idx = {self.pq_idx}, rg_idx = {self.rg_idx}')

        self.ddp_rank = ddp_rank
        self.world_size = world_size
        self.prefetch_batches = prefetch_batches
        # NOTE: the document iterator is deliberately *not* stored on the instance.
        # It used to live here (`self.inf_batch_document_iterator`), which made every
        # iterator created from this dataset share one underlying generator: calling
        # `iter(dataset)` twice (dataloader re-open, a probe pass, DataLoader with
        # num_workers>0) then raised "generator already executing" or silently
        # duplicated data. Each `__iter__` now owns its own document stream.

    def load_state_dict(self, state_dict: Dict[str, int]):
        self.pq_idx = state_dict['pq_idx']
        self.rg_idx = state_dict['rg_idx']
        print(f'[streaming parquet] start loader at pq_idx = {self.pq_idx}, rg_idx = {self.rg_idx}')
        # No generator to rebuild: `__iter__` reads this cursor when it is called.

    def document_batches(self, start_pq_idx: Optional[int] = None,
                         start_rg_idx: Optional[int] = None):
        parquet_paths = list_parquet_files(self.parquet_dir)
        parquet_paths = parquet_paths[:-1] if self.split == "train" else parquet_paths[-1:]
        if len(parquet_paths) == 0:
            raise RuntimeError(f'No parquet files found in {self.parquet_dir}')
        resume_pq_idx = self.pq_idx if start_pq_idx is None else start_pq_idx
        resume_rg_idx = self.rg_idx if start_rg_idx is None else start_rg_idx
        pq_idx = resume_pq_idx # we kick off parquet files at the resume index (or by default just 0)
        while True: # iterate infinitely (multi-epoch)
            # If we've exhausted known files, re-scan for new ones
            if pq_idx >= len(parquet_paths):
                current_paths = list_parquet_files(self.parquet_dir)
                current_paths = current_paths[:-1] if self.split == "train" else current_paths[-1:]
                # Verify existing files haven't changed (new files only appended at end)
                if len(current_paths) >= len(parquet_paths) and current_paths[:len(parquet_paths)] == parquet_paths:
                    new_count = len(current_paths) - len(parquet_paths)
                    if new_count > 0:
                        print(f'[streaming parquet] found {new_count} new parquet file(s), extending epoch')
                    else:
                        print(f'[streaming parquet] starting new epoch from file 0')
                        pq_idx = 0
                    parquet_paths = current_paths
                else:
                    print(f'[streaming parquet] WARNING: existing file list changed, restarting from beginning')
                    parquet_paths = current_paths
                    pq_idx = 0
            while pq_idx < len(parquet_paths): # iterate over all parquet files
                filepath = parquet_paths[pq_idx]
                pf = pq.ParquetFile(filepath)
                # Start from resume point if resuming on same file, otherwise from DDP rank
                if resume_rg_idx is not None:
                    base_idx = resume_rg_idx // self.world_size # in units of ddp_world_size
                    base_idx += 1 # advance by 1 so that we definitely don't repeat data after resuming
                    rg_idx = base_idx * self.world_size + self.ddp_rank
                    resume_rg_idx = None # set to None as we only want to do this a single time
                else:
                    rg_idx = self.ddp_rank
                while rg_idx < pf.num_row_groups:
                    rg = pf.read_row_group(rg_idx)
                    batch = rg.column('text').to_pylist() # each batch is a parquet group, e.g. 1024 rows
                    # the tokenizer encode might want to go in even smaller batches, e.g. 128 rows
                    for i in range(0, len(batch), self.tokenizer_batch_size):
                        yield batch[i:i+self.tokenizer_batch_size], (pq_idx, rg_idx)
                    rg_idx += self.world_size # advance to the next row group (in DDP)
                pq_idx += 1 # advance to the next parquet file
                

    def __iter__(self):
        # The resume cursor is consumed by exactly one iterator: a second iterator
        # on the same dataset (another epoch) must continue from the stream, not
        # re-apply the checkpoint's row-group offset and skip data again.
        start_pq_idx, start_rg_idx = self.pq_idx, self.rg_idx
        self.rg_idx = None
        source = self._token_batches(start_pq_idx, start_rg_idx)
        if self.prefetch_batches > 0:
            # See data/prefetch.py: one producer thread overlaps parquet reads and
            # tokenization with the training step. Batches, their order and their
            # state dicts are unchanged; num_workers stays 0 (see train_dataloader).
            return PrefetchIterator(source, depth=self.prefetch_batches)
        return source

    def _token_batches(self, start_pq_idx: Optional[int], start_rg_idx: Optional[int]):
        # Now emit batches of tokens.
        needed_tokens = self.batch_size * self.seq_len + 1 # +1 is because we also need the target at the last token
        # get the tokenizer and the bos token
        # bos_token = self.tokenizer.get_bos_token_id()
        bos_token = self.tokenizer.bos_token
        # scratch buffer holds the tokens for one iteration
        token_buffer = deque() # we stream tokens on the right and pop from the left
        # per-iterator document stream: never shared between iterators (see __init__)
        doc_iterator = self.document_batches(start_pq_idx, start_rg_idx)
        while True:
            # Accumulate enough tokens for one iteration before yielding.
            while len(token_buffer) < needed_tokens:
                doc_batch, (pq_idx, rg_idx) = next(doc_iterator)
                # token_lists = self.tokenizer.encode(doc_batch, prepend=bos_token, num_threads=self.tokenizer_threads)
                token_lists = self.tokenizer(doc_batch, add_special_tokens=True).input_ids
                for tokens in token_lists:
                    token_buffer.extend(tokens)
            # Move tokens from the deque into the scratch buffer
            tokens = [token_buffer.popleft() for _ in range(needed_tokens)]
            # CUDA supports memory pinning for asynchronous transfers between CPU and GPU
            scratch = torch.tensor(tokens, dtype=torch.long) # in PyTorch, long=int64
            # Create the inputs/targets as 1D tensors
            inputs_cpu = scratch[:-1]
            targets_cpu = scratch[1:]
            # Reshape to 2D and move to GPU async
            inputs = inputs_cpu.view(self.batch_size, self.seq_len)
            targets = targets_cpu.view(self.batch_size, self.seq_len)
            state_dict = {"pq_idx": pq_idx, "rg_idx": rg_idx} # we need this in case we wish to approximately resume training
            # print(self.ddp_rank, state_dict)
            yield inputs, targets, state_dict

if __name__ == '__main__':
    from transformers import AutoTokenizer
    from torch.utils.data import DataLoader
    tokenizer = AutoTokenizer.from_pretrained('/home/csy/tokenizer/llama2-7b/', legacy=False)
    dataset = StreamingParquet(
        parquet_dir='/nas/datasets/karpathy--fineweb-edu-100b/',
        batch_size=4,
        seq_len=2048,
        tokenizer=tokenizer
    )
    loader = DataLoader(dataset)
    iterator = enumerate(loader)
    x, y, state_dict = next(iterator)[1]
    print(x.shape, y.shape, state_dict)
