
from dataclasses import asdict
from typing import List, Literal, Optional

import lightning as L
import lm_eval
import torch
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from rich.pretty import pprint
from torch.utils.data import DataLoader

from data.stream_parquet import StreamingParquet
from module.modeling import ModelForCausalLM
from dion import Muon as DionMuon
from nan_tracer import NanTrapMixin
from optim_utils import (
    OptimizerConfig,
    build_param_groups,
    validate_param_coverage,
)
from train_utils import create_warmup_cosine_scheduler, get_optimizer_steps


# recommended optimize config for AdamW:
# peak_lr = 3e-4
# weight_decay = 1e-3


class LanguageModel(NanTrapMixin, L.LightningModule):
    def __init__(
        self, 
        model: ModelForCausalLM, 
        tokenizer, 
        parquet_path: str, 
        seq_len: int, 
        batch_size: int, 
        grad_accum_steps: int, 
        n_gpus: int,
        optimize_tokens: int,
        eval_tasks: List[str],
        optimizer: Literal["adam", "muon"] = "muon",
        optimize_config: OptimizerConfig = None,
        use_gradient_checkpoint: bool = False,
        use_parallel: bool = True,              # distributed (multi-GPU) optimizer
        parallel: str = "ddp",                  # "ddp" | "fsdp"
        fsdp_reshard_after_forward: Optional[bool] = None,
        # FSDP2 resharding policy after forward; None = torch default (True for
        # non-root modules, False for the root). False keeps unsharded params
        # between forward and backward (skips the backward all-gather, costs
        # ~full-param extra memory); True resharding maximizes memory saving.
        # Gradient sync / optimizer state sharding are unaffected: FSDP2 always
        # reduce-scatters gradients in post-backward and always reshards there.
        nan_dump_dir: Optional[str] = None,     # dir to dump the NaN trigger point; None disables NanTrap
        nan_dump_optimizer: bool = False,       # whether to also save optimizer state on dump (large)
        prefetch_batches: int = 4,              # batches kept ready by the data prefetch
                                                # thread; 0 disables prefetching
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.parquet_path = parquet_path
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.grad_accum = grad_accum_steps
        self.n_gpus = n_gpus
        self.optimize_tokens = optimize_tokens
        self.eval_tasks = eval_tasks
        self.optimizer = optimizer
        self.optimize_config = optimize_config if optimize_config is not None else OptimizerConfig()
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.use_gradient_checkpoint = use_gradient_checkpoint
        self.use_parallel = use_parallel
        self.parallel = parallel
        self.fsdp_reshard_after_forward = fsdp_reshard_after_forward
        self.prefetch_batches = prefetch_batches

        # resume training dataset
        self.pq_idx = 0
        self.rg_idx = None

        self.automatic_optimization = True
        self.stream_loss = 0
        # norms sampled at on_before_optimizer_step (see training_step); None until
        # the first optimizer step has passed
        self._last_grad_norm = None
        self._last_param_norm = None

        # NanTrap: capture the first NaN/Inf trigger point (all no-ops when nan_dump_dir is None)
        self._nan_dir = nan_dump_dir
        self._nan_dump_optimizer = nan_dump_optimizer
        self._nan_window = []
        self._nan_last_state = {}

    def setup(self, stage=None):
        if stage == 'fit' or stage is None:
            ddp_rank = self.global_rank
            world_size = self.trainer.world_size
            self.train_dataset = StreamingParquet(self.parquet_path, self.batch_size, self.seq_len, self.tokenizer, ddp_rank=ddp_rank, world_size=world_size, split='train', prefetch_batches=self.prefetch_batches)
            # self.test_dataset = StreamingParquet(self.parquet_path, self.batch_size, self.seq_len, self.tokenizer, ddp_rank=ddp_rank, world_size=world_size, split='test')
        
    def train_dataloader(self):
        # num_workers stays 0 on purpose: the parquet+tokenizer work per batch is
        # overlapped by the dataset's own prefetch thread (data/prefetch.py), which
        # keeps the checkpointable (pq_idx, rg_idx) cursor in this process instead of
        # splitting it across worker processes. Lightning's "does not have many
        # workers" speed hint is expected and not actionable here.
        return DataLoader(self.train_dataset, batch_size=1, num_workers=0)    # distributed sampling and batching done within StreamingParquet

    def val_dataloader(self):
         # return DataLoader(self.test_dataset, batch_size=1)    # dummy
         return [1]

    def training_step(self, batch, batch_idx):
        x, y, state_dict = batch
        x = x.squeeze(0)
        y = y.squeeze(0)
        self.pq_idx = state_dict['pq_idx']
        self.rg_idx = state_dict['rg_idx']
        output = self.model(input_ids=x, label=y, use_gradient_checkpoint=self.use_gradient_checkpoint)
        loss = output.loss
        aux_loss = output.aux_loss
        if aux_loss is not None:
            loss = loss + 0.1 * aux_loss

        # NanTrap check 1: check loss (incl. aux) after forward, before backward/step
        self._nan_track_sample(x, y, batch_idx, state_dict)
        self._nan_trap("loss", loss=loss, aux=aux_loss)

        self.stream_loss += loss.item() / self.grad_accum
        if (batch_idx + 1) % self.grad_accum == 0:
            # Norms are sampled in `on_before_optimizer_step` (all four micro-batch
            # gradients exist there and FSDP2 params are in their sharded state) and
            # cached for the next accumulation boundary; the first boundary logs
            # nothing instead of a fake 0. Same one-accumulation-group lag the ZeRO
            # path had before the migration.
            if self._last_grad_norm is not None:
                self.log('train/grad_norm', self._last_grad_norm, on_step=True, prog_bar=False, logger=True, sync_dist=True)
            if self._last_param_norm is not None:
                self.log('train/param_norm', self._last_param_norm, on_step=True, prog_bar=False, logger=True, sync_dist=True)
            self.log('train/loss', self.stream_loss, on_step=True, prog_bar=True, logger=True, sync_dist=True)
            if aux_loss is not None:
                self.log('train/aux_loss', aux_loss, on_step=True, prog_bar=True, logger=True, sync_dist=True)
            self.stream_loss = 0

        self.log('train/pq_idx', self.pq_idx.item(), on_step=True, prog_bar=True, logger=False)
        self.log('train/rg_idx', self.rg_idx.item(), on_step=True, prog_bar=True, logger=False)
        return loss

    def _local_squared_norm_sums(self):
        """(param, grad) sums of squared local L2 norms over all parameters.

        Under FSDP2 params/grads are DTensors sharded across ranks, so only the
        local shard contributes (``.to_local()``). Under DDP they are full
        replicas. Returns plain tensors so nothing DTensor-typed reaches
        ``self.log`` / ``sync_dist``.
        """
        p2, g2 = None, None
        for p in self.model.parameters():
            lp = p.to_local() if hasattr(p, "to_local") else p.detach()
            v = torch.norm(lp.detach().float(), 2) ** 2
            p2 = v if p2 is None else p2 + v
            if p.grad is not None:
                lg = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad.detach()
                v = torch.norm(lg.float(), 2) ** 2
                g2 = v if g2 is None else g2 + v
        return p2, g2

    def _reduce_squared_sum(self, x, reduction: str):
        """All-reduce a sum of squared norms; reduction is 'sum' (FSDP2: shards
        are disjoint, so the sum is the global value) or 'mean' (DDP: ranks hold
        identical replicas)."""
        ws = self.trainer.world_size if self.trainer is not None else 1
        if ws > 1 and torch.distributed.is_available() and torch.distributed.is_initialized():
            if reduction == "mean":
                x = x / ws
            torch.distributed.all_reduce(x, op=torch.distributed.ReduceOp.SUM)
        return x

    def backward(self, loss, *args, **kwargs):
        loss.backward(*args, **kwargs)
        # NanTrap check 2: check gradients after backward, before grad clip / step
        self._nan_trap("grad")

    def on_before_optimizer_step(self, optimizer):
        """Sample grad/param norms after the closure's backward (all micro-batch
        gradients accumulated) and before the optimizer step. Under FSDP2 params
        and grads are sharded DTensors here, so local norms + a SUM all-reduce
        give the true global norms; under DDP ranks hold replicas, so MEAN."""
        p2, g2 = self._local_squared_norm_sums()
        reduction = "sum" if self.parallel == "fsdp" else "mean"
        if g2 is not None:
            self._last_grad_norm = float(self._reduce_squared_sum(g2, reduction).sqrt())
        if p2 is not None:
            self._last_param_norm = float(self._reduce_squared_sum(p2, reduction).sqrt())

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        # The closure must always be passed: grad clipping and the on_before_optimizer_step hook
        # run inside _after_closure (i.e. within the closure); omitting it disables grad clip.
        optimizer.step(closure=optimizer_closure)
        # NanTrap check 3 (fallback): check weights for corruption after the optimizer step
        self._nan_trap("weight")
        if self._nan_dir:
            self._nan_window.clear()

    def validation_step(self, batch, idx):
        pass

    def on_validation_epoch_end(self):
        # The full-state-dict gather inside _eval_model_for_rank0 is a collective:
        # ALL ranks must enter it, even though only rank 0 runs the evaluation.
        eval_model = self._eval_model_for_rank0() if self.eval_tasks else None
        if self.global_rank == 0 and self.eval_tasks:
            try:
                self._run_eval_and_log(eval_model)
            except Exception:
                # rank0-only eval must never kill the training run: a failure here (e.g. an
                # offline HF dataset raising ConnectionError) previously propagated out of
                # this hook, crashed rank0 and tore down NCCL for every rank
                # ("broken pipe"). Log NaN placeholders instead so the metric keys still
                # exist in the dashboard, and let all ranks reach the barrier below.
                import traceback

                traceback.print_exc()
                self.print('[eval] mid-training evaluation failed; logging NaN placeholders and continuing training')
                for task_name in self.eval_tasks:
                    self.log(f'{task_name}/acc', float('nan'), logger=True)
                    self.log(f'{task_name}/perplexity', float('nan'), logger=True)
        # all ranks must reach this barrier so that rank0's eval time does not desync the
        # training loop
        self.trainer.strategy.barrier()

    def _eval_model_for_rank0(self):
        """Full (non-DTensor) model copy for rank-0 eval; None on other ranks.

        Under FSDP2 params are DTensors while module/decoding.py captures CUDA
        decode graphs against plain-tensor weights, so lm_eval / generate run on
        a freshly built full copy instead of the sharded module. The
        full-state-dict gather is a collective: every rank must call this.
        Under DDP this simply returns ``self.model``.
        """
        if self.parallel != "fsdp":
            eval_model = self.model
        else:
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_model_state_dict,
            )
            sd = get_model_state_dict(
                self.model, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
            )
            if self.global_rank != 0:
                return None
            eval_model = ModelForCausalLM(self.model.config).to(torch.bfloat16)
            eval_model.load_state_dict(sd, strict=True)
            eval_model = eval_model.cuda()
        # lm_eval's HFLM does `self._device = self._model.device` for an
        # already-built model, but a plain nn.Module has no `device` attribute
        # (transformers' PreTrainedModel exposes it as a property). It must be
        # set on BOTH backends: this used to live inside the FSDP-only branch,
        # so under --parallel ddp HFLM raised AttributeError and the caught
        # exception turned every mid-training eval into NaN placeholders.
        eval_model.device = self.device
        return eval_model

    def _run_eval_and_log(self, eval_model):
        model = HFLM(
            pretrained=eval_model,
            tokenizer=self.tokenizer,
            backend='causal',
            add_bos_token=True,
            max_length=16384,
        )
        task_manager = TaskManager(
            metadata={
                "max_seq_lengths": [1024, 2048, 4096],
                "tokenizer": self.tokenizer,
                "shuffle": True,
                "enable_cache": True,
                "num_samples": 100,
            },
        )
        results = lm_eval.simple_evaluate(
            model=model,
            task_manager=task_manager,
            tasks=self.eval_tasks,
            batch_size=4,
            apply_chat_template=False
        )        
        pprint(results['results'], expand_all=True, indent_guides=True)
        for task_name, result in results['results'].items():
            if 'niah' in task_name:
                for metric_name, metric in result.items():
                    if metric_name.split(',')[0].isdigit():
                        self.log(f'{task_name}/{metric_name.split(",")[0]}-acc', metric, logger=True)
            else:
                if 'acc,none' in result.keys():
                    self.log(f'{task_name}/acc', result['acc,none'], logger=True)
                if 'perplexity,none' in result.keys():
                    self.log(f'{task_name}/perplexity', result['perplexity,none'], logger=True)
            
        
    def on_save_checkpoint(self, checkpoint):
        # record the model scale spec so test.py can rebuild the matching
        # ModelConfig without an explicit --model-config
        checkpoint['model_config'] = asdict(self.model.config)
        pq_idx = torch.tensor([self.pq_idx], device=self.device)        
        rg_idx = torch.tensor([self.rg_idx], device=self.device)
        pq_idx = self.all_gather(pq_idx)
        rg_idx = self.all_gather(rg_idx)
        if self.global_rank == 0:
            checkpoint['dataset_state_dict'] = {'pq_idx': pq_idx, 'rg_idx': rg_idx}

    def on_load_checkpoint(self, checkpoint):
        pq_idx = checkpoint['dataset_state_dict']['pq_idx']
        rg_idx = checkpoint['dataset_state_dict']['rg_idx']
        self.pq_idx = pq_idx[self.global_rank].item()
        self.rg_idx = rg_idx[self.global_rank].item()
        self.print(f'resume to dataset at pq_idx = {self.pq_idx}, rg_idx = {self.rg_idx}')
        state_dict = {'pq_idx': pq_idx[self.global_rank].item(), 'rg_idx': rg_idx[self.global_rank].item()}
        self.train_dataset.load_state_dict(state_dict)
        # self.tune_optimizer(checkpoint)

    def tune_optimizer(self, state_dict):
        state_dict['lr_schedulers'][0]['_schedulers'][1]['T_max'] = 53893
        state_dict['lr_schedulers'][1]['_schedulers'][1]['T_max'] = 53893
    
    def build_muon_optimizers(self, distributed: bool = True):    # unified dion Muon for DDP and FSDP2. Only support single scheduler
        peak_lr = self.optimize_config.peak_lr
        optimizer_steps = get_optimizer_steps(
            n_optimize_tokens=self.optimize_tokens,
            n_grad_accum_steps=self.grad_accum,
            n_gpus=self.n_gpus,
            micro_batch_size=self.batch_size,
            seq_len=self.seq_len
        )
        warmup_steps = self.optimize_config.warmup_ratio * optimizer_steps

        param_groups, uncovered = build_param_groups(
            model=self.model,
            specs=self.optimize_config.param_groups,
            peak_lr=peak_lr,
            global_weight_decay=self.optimize_config.weight_decay,
            optimizer_type="muon",
        )
        validate_param_coverage(self.model, param_groups, uncovered)

        mesh = self._dion_distributed_mesh() if distributed else None
        optimizer = DionMuon(
            param_groups,
            distributed_mesh=mesh,
            nesterov=self.optimize_config.muon_nesterov,
            adjust_lr=self.optimize_config.muon_adjust_lr,
            use_polar_express=self.optimize_config.muon_use_polar_express,
        )
        scheduler = create_warmup_cosine_scheduler(
            optimizer=optimizer, warmup_epochs=warmup_steps, total_epochs=optimizer_steps, eta_min=self.optimize_config.min_lr_frac * peak_lr
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}

    def _dion_distributed_mesh(self):
        """``distributed_mesh`` for dion optimizers.

        FSDP2: the strategy's 1D DeviceMesh (DTensor params must be sharded over
        exactly this mesh). DDP: the DDP-wrapped module's process group, falling
        back to the default WORLD group.
        """
        if self.parallel == "fsdp":
            return self._fsdp_mesh()
        ddp = self.trainer.strategy.model
        pg = getattr(ddp, "process_group", None)
        return pg if pg is not None else torch.distributed.group.WORLD

    def build_adam_optimizers(self):
        peak_lr = self.optimize_config.peak_lr
        optimizer_steps = get_optimizer_steps(
            n_optimize_tokens=self.optimize_tokens,
            n_grad_accum_steps=self.grad_accum,
            n_gpus=self.n_gpus,
            micro_batch_size=self.batch_size,
            seq_len=self.seq_len
        )
        warmup_steps = self.optimize_config.warmup_ratio * optimizer_steps

        param_groups, uncovered = build_param_groups(
            model=self.model,
            specs=self.optimize_config.param_groups,
            peak_lr=peak_lr,
            global_weight_decay=self.optimize_config.weight_decay,
            optimizer_type="adam",
        )
        validate_param_coverage(self.model, param_groups, uncovered)

        optimizer = torch.optim.AdamW(param_groups)
        scheduler = create_warmup_cosine_scheduler(
            optimizer=optimizer, warmup_epochs=warmup_steps, total_epochs=optimizer_steps, eta_min=self.optimize_config.min_lr_frac * peak_lr
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step", "frequency": 1}}
        
    def configure_optimizers(self):
        if self.optimizer == "muon":
            distributed = self.use_parallel and (self.trainer is None or self.trainer.world_size > 1)
            return self.build_muon_optimizers(distributed=distributed)
        elif self.optimizer == "adam":
            return self.build_adam_optimizers()

    def configure_model(self):
        """Apply FSDP2 (torch.distributed.fsdp.fully_shard) sharding under --parallel fsdp.

        Standard FSDP2 recipe: shard every transformer layer, then the input
        embedding, then the inner model and the root module. Requires the
        strategy's 1D DeviceMesh, so it is a no-op under DDP.
        """
        if self.parallel != "fsdp":
            return
        from torch.distributed.fsdp import fully_shard

        # The strategy mesh is 2D ("data_parallel", "tensor_parallel"); with pure
        # data parallelism (tensor_parallel_size=1) sharding + gradient sync must
        # run over the data-parallel sub-mesh, NOT the 2D mesh (sharding over the
        # size-1 tp dim would leave params replicated and gradients unsynced).
        # dion must receive exactly the same sub-mesh (see _dion_distributed_mesh).
        mesh = self._fsdp_mesh()
        raf = self.fsdp_reshard_after_forward
        kw = {} if raf is None else {"reshard_after_forward": raf}
        for layer in self.model.model.layers:
            fully_shard(layer, mesh=mesh, **kw)
        fully_shard(self.model.model.emb, mesh=mesh, **kw)
        fully_shard(self.model.model, mesh=mesh, **kw)
        fully_shard(self.model, mesh=mesh, **kw)

    def _fsdp_mesh(self):
        """1D data-parallel sub-mesh used for both fully_shard and dion."""
        return self.trainer.strategy.device_mesh["data_parallel"]
        
