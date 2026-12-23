import contextlib
import functools
import glob
import inspect
import math
import os
import random
import re
import shutil
import sys
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union
import copy
from metrics import f1
import numpy as np
from tqdm.auto import tqdm
from transformers import Trainer
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV

# Integrations must be imported before ML frameworks:
from transformers.integrations import ( 
    get_reporting_integration_callbacks,
    hp_params,
    is_optuna_available,
    is_ray_tune_available,
    is_sigopt_available,
    is_wandb_available,
    run_hp_search_optuna,
    run_hp_search_ray,
    run_hp_search_sigopt,
    run_hp_search_wandb,
)

import numpy as np
import torch
import torch.distributed as dist
from packaging import version
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from huggingface_hub import Repository

from transformers import __version__
from transformers.configuration_utils import PretrainedConfig
from transformers.data.data_collator import DataCollator, DataCollatorWithPadding, default_data_collator
from transformers.debug_utils import DebugOption, DebugUnderflowOverflow
from transformers.dependency_versions_check import dep_version_check
from transformers.modelcard import TrainingSummary
from transformers.modeling_utils import PreTrainedModel, load_sharded_checkpoint, unwrap_model
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES, MODEL_MAPPING_NAMES
from transformers.optimization import Adafactor, get_scheduler
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import (
    CallbackHandler,
    DefaultFlowCallback,
    PrinterCallback,
    ProgressCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    #ExportableState,
)
from transformers.trainer_pt_utils import (
    DistributedLengthGroupedSampler,
    DistributedSamplerWithLoop,
    DistributedTensorGatherer,
    IterableDatasetShard,
    LabelSmoother,
    LengthGroupedSampler,
    SequentialDistributedSampler,
    ShardSampler,
    distributed_broadcast_scalars,
    distributed_concat,
    find_batch_size,
    get_module_class_from_name,
    get_parameter_names,
    nested_concat,
    nested_detach,
    nested_numpify,
    nested_truncate,
    nested_xla_mesh_reduce,
    reissue_pt_warnings,
)
from transformers.trainer_utils import (
    PREFIX_CHECKPOINT_DIR,
    BestRun,
    EvalLoopOutput,
    EvalPrediction,
    FSDPOption,
    HPSearchBackend,
    HubStrategy,
    IntervalStrategy,
    PredictionOutput,
    RemoveColumnsCollator,
    TrainerMemoryTracker,
    TrainOutput,
    default_compute_objective,
    denumpify_detensorize,
    enable_full_determinism,
    find_executable_batch_size,
    get_last_checkpoint,
    has_length,
    number_of_arguments,
    seed_worker,
    set_seed,
    speed_metrics,
)
from transformers.training_args import OptimizerNames, ParallelMode, TrainingArguments
from transformers.utils import (
    CONFIG_NAME,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
    find_labels,
    get_full_repo_name,
    is_apex_available,
    is_datasets_available,
    is_in_notebook,
    is_ipex_available,
    is_sagemaker_dp_enabled,
    is_sagemaker_mp_enabled,
    is_torch_tensorrt_fx_available,
    is_torchdynamo_available,
    logging,
)
from transformers.utils.generic import ContextManagers
from lr_scheduler import zo_lr_scheduler
from Hessian_smooth_scheduler import Hessian_smooth_scheduler

DEFAULT_CALLBACKS = [DefaultFlowCallback]
DEFAULT_PROGRESS_CALLBACK = ProgressCallback

if is_in_notebook():
    from .utils.notebook import NotebookProgressCallback

    DEFAULT_PROGRESS_CALLBACK = NotebookProgressCallback

if is_apex_available():
    from apex import amp

if is_datasets_available():
    import datasets

def is_torch_tpu_available(check_device=True):
    return False

if is_sagemaker_mp_enabled():
    import smdistributed.modelparallel.torch as smp
    from smdistributed.modelparallel import __version__ as SMP_VERSION

    IS_SAGEMAKER_MP_POST_1_10 = version.parse(SMP_VERSION) >= version.parse("1.10")

    from .trainer_pt_utils import smp_forward_backward, smp_forward_only, smp_gather, smp_nested_concat
else:
    IS_SAGEMAKER_MP_POST_1_10 = False

if TYPE_CHECKING:
    import optuna

logger = logging.get_logger(__name__)
# Name of the files used for checkpointing
TRAINING_ARGS_NAME = "training_args.bin"
TRAINER_STATE_NAME = "trainer_state.json"
OPTIMIZER_NAME = "optimizer.pt"
SCHEDULER_NAME = "scheduler.pt"
SCALER_NAME = "scaler.pt"


class OurTrainer(Trainer):

    from transformers.trainer_pt_utils import _get_learning_rate, log_metrics, metrics_format, save_metrics, save_state
    
    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        """
        We overload the original training loop to add linear probing and MeZO. Search key word "MeZO added"
        for those updates.
        """
        self._train_batch_size = batch_size
        self.do_grad_scaling = self.args.do_grad_scaling
        self.best_eval_loss = 100.0
        train_dataloader = self.get_train_dataloader()
        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number of training steps per epoch: num_update_steps_per_epoch
        # total number of training steps to execute: max_steps
        total_train_batch_size = args.train_batch_size * args.gradient_accumulation_steps * args.world_size #16*1*1

        len_dataloader = None
        if has_length(train_dataloader): 
            len_dataloader = len(train_dataloader) 
            num_update_steps_per_epoch = len_dataloader // args.gradient_accumulation_steps
            num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
            num_examples = self.num_examples(train_dataloader) 
            if args.max_steps > 0: 
                max_steps = args.max_steps #20000
                num_train_epochs = args.max_steps // num_update_steps_per_epoch + int(
                    args.max_steps % num_update_steps_per_epoch > 0
                ) #318
                # May be slightly incorrect if the last batch in the training dataloader has a smaller size but it's
                # the best we can do.
                num_train_samples = args.max_steps * total_train_batch_size 
            else:
                max_steps = math.ceil(args.num_train_epochs * num_update_steps_per_epoch)
                num_train_epochs = math.ceil(args.num_train_epochs)
                num_train_samples = self.num_examples(train_dataloader) * args.num_train_epochs
        elif args.max_steps > 0:  # Rely on max_steps when dataloader does not have a working size
            max_steps = args.max_steps
            # Setting a very large number of epochs so we go as many times as necessary over the iterator.
            num_train_epochs = sys.maxsize
            num_update_steps_per_epoch = max_steps
            num_examples = total_train_batch_size * args.max_steps
            num_train_samples = args.max_steps * total_train_batch_size
        else:
            raise ValueError(
                "args.max_steps must be set to a positive value if dataloader does not have a length, was"
                f" {args.max_steps}"
            )

        if DebugOption.UNDERFLOW_OVERFLOW in self.args.debug:
            if self.args.n_gpu > 1:
                # nn.DataParallel(model) replicates the model, creating new variables and module
                # references registered here no longer work on other gpus, breaking the module
                raise ValueError(
                    "Currently --debug underflow_overflow is not supported under DP. Please use DDP"
                    " (torch.distributed.launch)."
                )
            else:
                debug_overflow = DebugUnderflowOverflow(self.model)  # noqa

        delay_optimizer_creation = False
        self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        self.state = TrainerState()
        self.state.is_hyper_param_search = trial is not None

        # Activate gradient checkpointing if needed
        if args.gradient_checkpointing: 
            self.model.gradient_checkpointing_enable()

        model = self._wrap_model(self.model_wrapped)

        if is_sagemaker_mp_enabled() and resume_from_checkpoint is not None: 
            self._load_from_checkpoint(resume_from_checkpoint, model)

        # for the rest of this function `model` is the outside model, whether it was wrapped or not
        if model is not self.model: 
            self.model_wrapped = model

        if delay_optimizer_creation: 
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)
        self._load_optimizer_and_scheduler(resume_from_checkpoint)
        # Train!
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {num_examples}")
        logger.info(f"  Num Epochs = {num_train_epochs}")
        logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {max_steps}")
        logger.info(
            f"  Number of trainable parameters = {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
        )

        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        steps_trained_progress_bar = None

        # Check if continuing training from a checkpoint
        if resume_from_checkpoint is not None and os.path.isfile(
            os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME)
        ): 
            self.state = TrainerState.load_from_json(os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME))
            epochs_trained = self.state.global_step // num_update_steps_per_epoch
            if not args.ignore_data_skip:
                steps_trained_in_current_epoch = self.state.global_step % (num_update_steps_per_epoch)
                steps_trained_in_current_epoch *= args.gradient_accumulation_steps
            else:
                steps_trained_in_current_epoch = 0

            logger.info("  Continuing training from checkpoint, will skip to saved global_step")
            logger.info(f"  Continuing training from epoch {epochs_trained}")
            logger.info(f"  Continuing training from global step {self.state.global_step}")
            if not args.ignore_data_skip:
                logger.info(
                    f"  Will skip the first {epochs_trained} epochs then the first {steps_trained_in_current_epoch} "
                    "batches in the first epoch. If this takes a lot of time, you can add the `--ignore_data_skip` "
                    "flag to your launch command, but you will resume the training on data already seen by your model."
                )
                if self.is_local_process_zero() and not args.disable_tqdm:
                    steps_trained_progress_bar = tqdm(total=steps_trained_in_current_epoch)
                    steps_trained_progress_bar.set_description("Skipping the first batches")

        # Update the references
        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader
        if self.hp_name is not None and self._trial is not None: 
            # use self._trial because the SigOpt/Optuna hpo only call `_hp_search_setup(trial)` instead of passing trial
            # parameter to Train when using DDP.
            self.state.trial_name = self.hp_name(self._trial)
        if trial is not None:
            assignments = trial.assignments if self.hp_search_backend == HPSearchBackend.SIGOPT else trial
            self.state.trial_params = hp_params(assignments)
        else: 
            self.state.trial_params = None
        # This should be the same if the state has been saved but in case the training arguments changed, it's safer
        # to set this after the load.
        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        # tr_loss is a tensor to avoid synchronization of TPUs through .item()
        tr_loss = torch.tensor(0.0).to(args.device)
        # _total_loss_scalar is updated everytime .item() has to be called on tr_loss and stores the sum of all losses
        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        model.zero_grad()

        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)
        self.training_start_time = time.time()
        # Skip the first epochs_trained epochs to get the random state of the dataloader at the right point.
        if not args.ignore_data_skip: 
            for epoch in range(epochs_trained):
                is_random_sampler = hasattr(train_dataloader, "sampler") and isinstance(
                    train_dataloader.sampler, RandomSampler
                )
                if  not is_random_sampler:
                    # We just need to begin an iteration to create the randomization of the sampler.
                    # That was before PyTorch 1.11 however...
                    for _ in train_dataloader:
                        break
                else:
                    # Otherwise we need to call the whooooole sampler cause there is some random operation added
                    # AT THE VERY END!
                    _ = list(train_dataloader.sampler)
        self.perturb_type = "Gaussian"
        self.HIZOO_L = (args.hizoo_l == "True") or (args.hizoo_l == True)
        self.Single = (args.single == "True") or (args.single == True)
        self.Hessian_matrix = {}
        self.Hessian_matrix_R = {}
        self.Hessian_matrix_C = {}
        
        # 初始化 Hessian 统计信息记录
        self.verbose = False#getattr(args, 'verbose', True)  # 是否记录 Hessian 统计信息，默认为 False
        self.hessian_stats_file = getattr(args, 'hessian_stats_file', f'./hessian_stats/quantile_hessian_stats_{args.hessian_smooth_type}.json')  # JSON 文件路径，可从外部定义
        self.hessian_track_params = getattr(args, 'hessian_track_params', []) if hasattr(args, 'hessian_track_params') else ['model.layers.5.self_attn.q_proj.weight']  # 要记录统计信息的参数名称列表
        self.hessian_stats = []  # 存储所有步骤的统计信息
        self.hessian_stats_save_interval = getattr(args, 'hessian_stats_save_interval', 10)  # 每 N 步保存一次
        
        # 初始化 loss 记录
        #self.loss_stats_file = getattr(args, 'loss_stats_file', './loss_stats/SST2_1e-8_quantile_loss_stats.json')  # loss 记录文件路径
        #self.loss_stats = []  # 存储所有步骤的 loss 记录
        #self.loss_stats_save_interval = getattr(args, 'loss_stats_save_interval', 10)  # 每 N 步保存一次 loss
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                if not self.HIZOO_L or len(param.data.size()) != 2:
                    if not self.Single:
                        self.Hessian_matrix[name] = torch.ones(size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
                    else:
                        self.Hessian_matrix[name] = torch.tensor(1.0, device=param.data.device, dtype=param.data.dtype)
                else:
                    n, m = param.data.size()
                    self.Hessian_matrix_R[name] = torch.ones(size=(n,),device=param.data.device,dtype=param.data.dtype)
                    self.Hessian_matrix_C[name] = torch.ones(size=(m,),device=param.data.device,dtype=param.data.dtype)
        self.hessian_fixed_flat_indices: Dict[str, List[int]] = {}
        if not self.HIZOO_L:
            _rng_h = np.random.default_rng(getattr(args, "hessian_coord_sample_seed", 42))
            for _name in self.hessian_track_params:
                if _name not in self.Hessian_matrix:
                    continue
                _n = int(self.Hessian_matrix[_name].numel())
                if _n == 0:
                    continue
                _k = min(5, _n)
                _pick = _rng_h.choice(_n, size=_k, replace=False)
                self.hessian_fixed_flat_indices[_name] = [int(x) for x in _pick.tolist()]
        for epoch in range(epochs_trained, num_train_epochs):
            

            zo_learning_rate = zo_lr_scheduler(self.args.learning_rate, self.args.zo_lr_scheduler_type, self.args.warmup_step, self.args.decay_step, self.state.global_step, int(num_train_epochs))
            Hessian_smooth = Hessian_smooth_scheduler(self.args.hessian_smooth_type, self.state.global_step, int(num_train_epochs))
            
            if isinstance(train_dataloader, DataLoader) and isinstance(train_dataloader.sampler, DistributedSampler):
                train_dataloader.sampler.set_epoch(epoch)
            elif hasattr(train_dataloader, "dataset") and isinstance(train_dataloader.dataset, IterableDatasetShard):
                train_dataloader.dataset.set_epoch(epoch)

            if is_torch_tpu_available():
                parallel_loader = pl.ParallelLoader(train_dataloader, [args.device]).per_device_loader(args.device)
                epoch_iterator = parallel_loader
            else:
                epoch_iterator = train_dataloader

            # Reset the past mems state at the beginning of each epoch if necessary.
            if args.past_index >= 0:
                self._past = None

            steps_in_epoch = (
                len(epoch_iterator)
                if len_dataloader is not None
                else args.max_steps * args.gradient_accumulation_steps
            )
            self.control = self.callback_handler.on_epoch_begin(args, self.state, self.control)

            if epoch == epochs_trained and resume_from_checkpoint is not None and steps_trained_in_current_epoch == 0:
                self._load_rng_state(resume_from_checkpoint)

            step = -1
            for step, inputs in enumerate(epoch_iterator):
                # Skip past any already trained steps if resuming training
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    if steps_trained_progress_bar is not None:
                        steps_trained_progress_bar.update(1)
                    if steps_trained_in_current_epoch == 0:
                        self._load_rng_state(resume_from_checkpoint)
                    continue
                elif steps_trained_progress_bar is not None:
                    steps_trained_progress_bar.close()
                    steps_trained_progress_bar = None

                if step % args.gradient_accumulation_steps == 0:
                    self.control = self.callback_handler.on_step_begin(args, self.state, self.control)
                if not self.Single:
                    tr_loss_step = self.zo_Hessian_step_update(model, inputs, zo_learning_rate, Hessian_smooth)
                else:
                    tr_loss_step = self.single_Hessian_step_update(model, inputs, zo_learning_rate, Hessian_smooth)
                if (
                    args.logging_nan_inf_filter
                    and not is_torch_tpu_available()
                    and (torch.isnan(tr_loss_step) or torch.isinf(tr_loss_step))
                ):
                    # if loss is nan or inf simply add the average of previous logged losses
                    tr_loss += tr_loss / (1 + self.state.global_step - self._globalstep_last_logged)
                else:  
                    tr_loss += tr_loss_step
                
                # 记录每个 step 的 loss
                loss_value = tr_loss_step.item() if isinstance(tr_loss_step, torch.Tensor) else float(tr_loss_step)
                #self.loss_stats.append({
                #    'step': self.state.global_step + 1,  # 因为 global_step 会在后面 +1
                #    'epoch': epoch + (step + 1) / steps_in_epoch,
                #    'loss': loss_value
                #})

                self.current_flos += float(self.floating_point_ops(inputs))


                self.state.global_step += 1
                self.state.epoch = epoch + (step + 1) / steps_in_epoch
                self.control = self.callback_handler.on_step_end(args, self.state, self.control)
                
                # 定期保存 loss 统计信息到 JSON 文件
                #if self.loss_stats_file and len(self.loss_stats) > 0:
                #    if self.state.global_step % self.loss_stats_save_interval == 0:
                #        self._save_loss_stats()

                # 检查是否达到100步，如果是则停止训练并统计时间
                '''
                if self.state.global_step == 100:
                    training_end_time = time.time()
                    wall_clock_time = (training_end_time - self.training_start_time) / 100
                    logger.info(f"\n前100步训练完成！")
                    logger.info(f"Wall clock time: {wall_clock_time:.2f} 秒 ({wall_clock_time/60:.2f} 分钟)")
                    self.control.should_training_stop = True
                    sys.exit()
                '''
                self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break

            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)

            if DebugOption.TPU_METRICS_DEBUG in self.args.debug:
                if is_torch_tpu_available():
                    # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
                    xm.master_print(met.metrics_report())
                else:
                    logger.warning(
                        "You enabled PyTorch/XLA debug metrics but you don't have a TPU "
                        "configured. Check your training configuration if this is unexpected."
                    )
            if self.control.should_training_stop:
                break

        if args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of training
            delattr(self, "_past")

        logger.info("\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n")

        # 训练结束时保存一次 Hessian 统计信息
        if self.verbose and hasattr(self, 'hessian_stats_file') and self.hessian_stats_file and len(self.hessian_stats) > 0:
            self._save_hessian_stats()
            logger.info(f"最终 Hessian 统计信息已保存到: {self.hessian_stats_file} (共 {len(self.hessian_stats)} 条记录)")
        
        # 训练结束时保存一次 loss 统计信息
        #if hasattr(self, 'loss_stats_file') and self.loss_stats_file and len(self.loss_stats) > 0:
        #    self._save_loss_stats()
        #    logger.info(f"最终 loss 统计信息已保存到: {self.loss_stats_file} (共 {len(self.loss_stats)} 条记录)")

        self._load_best_model()

        # add remaining tr_loss
        self._total_loss_scalar += tr_loss.item()
        train_loss = self._total_loss_scalar / self.state.global_step

        metrics = speed_metrics("train", start_time, num_samples=num_train_samples, num_steps=self.state.max_steps)
        self.store_flos()
        metrics["total_flos"] = self.state.total_flos
        metrics["train_loss"] = train_loss

        self.is_in_train = False

        self._memory_tracker.stop_and_update_metrics(metrics)

        self.log(metrics)

        run_dir = self._get_output_dir(trial)
        checkpoints_sorted = self._sorted_checkpoints(use_mtime=False, output_dir=run_dir)
        
        # Delete the last checkpoint when save_total_limit=1 if it's different from the best checkpoint.
        if self.state.best_model_checkpoint is not None and self.args.save_total_limit == 1:
            for checkpoint in checkpoints_sorted:
                if checkpoint != self.state.best_model_checkpoint:
                    logger.info(f"Deleting older checkpoint [{checkpoint}] due to args.save_total_limit")
                    shutil.rmtree(checkpoint)
        logger.info(f"Best model checkpoint [{self.state.best_model_checkpoint}]")
        self.control = self.callback_handler.on_train_end(args, self.state, self.control)
        
        return TrainOutput(self.state.global_step, train_loss, metrics)
    
    def Random_noise(self,size,device,dtype,type='Gaussian'):
        import math
        def binary_sample( size, dtype,device,p=(5-math.sqrt(5)) / 10, a=(1 + math.sqrt(5)) / 2, b=(1 - math.sqrt(5)) / 2):
            """
            生成一个 tensor，其元素以概率 p 为 a，概率 1-p 为 b
            """
            p_tensor = torch.full(size, p, dtype=dtype,device=device)
            mask = torch.bernoulli(p_tensor)  # 1 with prob p, 0 with prob 1-p
            return mask * a + (1 - mask) * b
        def binary_sample_randint(size, device=None, dtype=None,p=(5-math.sqrt(5)) / 10, a=(1 + math.sqrt(5)) / 2, b=(1 - math.sqrt(5)) / 2):
            threshold = int(p * 100000000)  # 精度提升到千分之一
            rand = torch.randint(0, 100000000, size, device=device)  # 更快
            mask = rand < threshold
            out = torch.full(size, b, device=device, dtype=dtype)
            out[mask] = a
            return out
        if type == 'Gaussian':
            return torch.normal(mean=0,std=1,size=size,device=device,dtype=dtype)
        elif type == 'Rademacher':
            return torch.randint(0,2,size=size,device=device,dtype=dtype) * 2 - 1
        elif type == 'Third':
            return binary_sample(size=size,dtype=dtype,device=device)
        else:
            raise NotImplementedError
        
    def efficient_Hessian_perturb_parameters(self, model: nn.Module, random_seed, Hessian_matrix=None, scaling_factor=1):
        torch.manual_seed(random_seed)
        for name, param in self.named_parameters_to_optim:
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type=self.perturb_type)
            if not self.HIZOO_L or len(param.data.size()) != 2:
                param.data = param.data + scaling_factor / torch.sqrt(Hessian_matrix[name]) * z * self.args.zo_eps
            else:
                param.data = param.data + scaling_factor / torch.sqrt(torch.outer(1 / self.Hessian_matrix_R[name],1 / self.Hessian_matrix_C[name])) * z * self.args.zo_eps
        return model
        
    def zo_Hessian_step_update(self, model, inputs, zo_learning_rate, Hessian_smooth):
        # --- TEMP TIMING ---
        if not hasattr(self, "_timing_hizoo_steps"):
            if getattr(self.args, "enable_timing", False):
                self._timing_hizoo_steps = 0
                self._timing_hizoo_total = 0.0
        _do_time = (getattr(self.args, "enable_timing", False)
                    and getattr(self, "_timing_hizoo_steps", 0) < 100)
        if _do_time:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            _t_hizoo = time.time()
        # --- END TEMP TIMING ---

        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))

        random_seed = np.random.randint(1000000000)
        with torch.no_grad():
            loss_original = self.zo_forward(model, inputs)

            # first function evaluation
            model = self.efficient_Hessian_perturb_parameters(model, random_seed, self.Hessian_matrix, scaling_factor=1)
            loss1 = self.zo_forward(model, inputs)

            # second function evaluation
            model = self.efficient_Hessian_perturb_parameters(model, random_seed, self.Hessian_matrix, scaling_factor=-2)
            loss2 = self.zo_forward(model, inputs)
                     
            model = self.efficient_Hessian_perturb_parameters(model, random_seed, self.Hessian_matrix, scaling_factor=1)
            
            torch.manual_seed(random_seed)
            for name, param in self.named_parameters_to_optim:
                z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type=self.perturb_type)
                
                if not self.HIZOO_L or len(param.data.size()) != 2:    
                    Hessian_temp = self.Hessian_matrix[name] * z * z
                    Hessian_estimator = (torch.abs(loss1+loss2-2 * loss_original)* Hessian_temp * Hessian_smooth /(2 * self.args.zo_eps*self.args.zo_eps))
                    self.Hessian_matrix[name] = ((1-Hessian_smooth) * self.Hessian_matrix[name] +  Hessian_estimator)
                    
                    # 记录指定参数的 Hessian 统计信息
                    if self.verbose and name in self.hessian_track_params:
                        hessian_vals = self.Hessian_matrix[name].detach().cpu()
                        #quantiles = torch.quantile(hessian_vals.flatten().float(), torch.tensor([0.95, 0.99, 0.999]))
                        stats = {
                            'step': self.state.global_step,
                            'epoch': self.state.epoch,
                            'param_name': name,
                            'min': float(hessian_vals.min().item()),
                            'max': float(hessian_vals.max().item()),
                            'mean': float(hessian_vals.mean().item()),
                            'std': float(hessian_vals.std().item()),
                            #'median': float(hessian_vals.median().item()),
                            #'percentile_90': float(quantiles[0].item()),
                            #'percentile_95': float(quantiles[0].item()),
                            #'percentile_99': float(quantiles[1].item()),
                            #'percentile_99_9': float(quantiles[2].item()),
                            'numel': int(hessian_vals.numel())
                        }
                        if not self.HIZOO_L:
                            flat_h = hessian_vals.reshape(-1)
                            _fixed_idx = self.hessian_fixed_flat_indices.get(name, [])
                            stats['random_coords'] = [
                                [int(x) for x in np.unravel_index(ii, hessian_vals.shape)]
                                for ii in _fixed_idx
                            ]
                            stats['random_coord_values'] = [
                                float(flat_h[ii].item()) for ii in _fixed_idx
                            ]
                        self.hessian_stats.append(stats)
                    
                    grad = (loss1-loss2)/(2 * self.args.zo_eps) * z / (torch.sqrt(self.Hessian_matrix[name]))
                    param.data = param.data - zo_learning_rate * (grad + self.args.weight_decay * param.data)
                    #if name == "model.decoder.layers.5.self_attn.out_proj.weight":
                    #    print(f"name is {name}; max is {torch.sqrt(self.Hessian_matrix[name]).max().item()};min is {torch.sqrt(self.Hessian_matrix[name]).min().item()};mean is {torch.sqrt(self.Hessian_matrix[name]).mean().item()}.")
                    #    print(f", diag_hessian:{(self.Hessian_matrix[name])}")
                else:
                    Hessian_temp = torch.outer(1 / self.Hessian_matrix_R[name],1 / self.Hessian_matrix_C[name]) * z * z
                    Hessian_estimator = (torch.abs(loss1+loss2-2 * loss_original)* Hessian_temp * Hessian_smooth /(2 * self.args.zo_eps*self.args.zo_eps))
                    #print(torch.sum(Hessian_estimator,dim=1),torch.sum(Hessian_estimator,dim=0))
                    self.Hessian_matrix_R[name] = ((1 - Hessian_smooth) * self.Hessian_matrix_R[name] + torch.sum(Hessian_estimator,dim=1))
                    self.Hessian_matrix_C[name] = ((1 - Hessian_smooth) * self.Hessian_matrix_C[name] + torch.sum(Hessian_estimator,dim=0))
                    #print(self.Hessian_matrix_R[name],self.Hessian_matrix_C[name])
                    
                    grad = (loss1-loss2)/(2 * self.args.zo_eps) * z / torch.sqrt(torch.outer(1 / self.Hessian_matrix_R[name],1 / self.Hessian_matrix_C[name])) #/ torch.sum(1 / self.Hessian_matrix_R[name])
                    param.data = param.data - zo_learning_rate * (grad + self.args.weight_decay * param.data)
                    if self.verbose and name in self.hessian_track_params:
                        hessian_vals = torch.outer(1 / self.Hessian_matrix_R[name],1 / self.Hessian_matrix_C[name]).detach().cpu()
                        #quantiles = torch.quantile(hessian_vals.flatten().float(), torch.tensor([0.95, 0.99, 0.999]))
                        stats = {
                            'step': self.state.global_step,
                            'epoch': self.state.epoch,
                            'param_name': name,
                            'min': float(hessian_vals.min().item()),
                            'max': float(hessian_vals.max().item()),
                            'mean': float(hessian_vals.mean().item()),
                            'std': float(hessian_vals.std().item()),
                            #'median': float(hessian_vals.median().item()),
                            #'percentile_90': float(quantiles[0].item()),
                            #'percentile_95': float(quantiles[0].item()),
                            #'percentile_99': float(quantiles[1].item()),
                            #'percentile_99_9': float(quantiles[2].item()),
                            'numel': int(hessian_vals.numel())
                        }
                        self.hessian_stats.append(stats)
            loss_out = self.zo_forward(model, inputs)

            # 定期保存 Hessian 统计信息到 JSON 文件
            if self.verbose and self.hessian_stats_file and len(self.hessian_stats) > 0:
                if self.state.global_step % self.hessian_stats_save_interval == 0:
                    self._save_hessian_stats()

        # --- TEMP TIMING ---
        if _do_time:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            self._timing_hizoo_total += time.time() - _t_hizoo
            self._timing_hizoo_steps += 1
            if self._timing_hizoo_steps == 100:
                print(
                    f"\n[TIMING zo_Hessian_step_update] First 100 steps total: {self._timing_hizoo_total:.4f}s\n",
                    flush=True,
                )
                sys.exit()
        # --- END TEMP TIMING ---
        return loss_out
    def single_Hessian_step_update(self, model, inputs, zo_learning_rate, Hessian_smooth):
        # --- TEMP TIMING ---
        _do_time = (getattr(self.args, "enable_timing", False)
                    and getattr(self, "_timing_hizoo_steps", 0) < 100)
        if _do_time:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            _t_hizoo = time.time()
        # --- END TEMP TIMING ---

        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))

        random_seed = np.random.randint(1000000000)
        with torch.no_grad():
            loss_original = self.zo_forward(model, inputs)

            # first function evaluation
            model = self.efficient_Hessian_perturb_parameters(model, random_seed, self.Hessian_matrix, scaling_factor=1)
            loss1 = self.zo_forward(model, inputs)

            # second function evaluation
            model = self.efficient_Hessian_perturb_parameters(model, random_seed, self.Hessian_matrix, scaling_factor=-2)
            loss2 = self.zo_forward(model, inputs)
                     
            model = self.efficient_Hessian_perturb_parameters(model, random_seed, self.Hessian_matrix, scaling_factor=1)
            
            torch.manual_seed(random_seed)
            for name, param in self.named_parameters_to_optim:
                z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type=self.perturb_type)
                Hessian_temp = self.Hessian_matrix[name]
                Hessian_estimator = (torch.abs(loss1+loss2-2 * loss_original)* Hessian_temp * Hessian_smooth /(2 * self.args.zo_eps*self.args.zo_eps))
                self.Hessian_matrix[name] = ((1-Hessian_smooth) * self.Hessian_matrix[name] +  Hessian_estimator)
                grad = (loss1-loss2)/(2 * self.args.zo_eps) * z / (torch.sqrt(self.Hessian_matrix[name]))
                param.data = param.data - zo_learning_rate * (grad + self.args.weight_decay * param.data)
            loss_out = self.zo_forward(model, inputs)

        # --- TEMP TIMING ---
        if _do_time:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            self._timing_hizoo_total += time.time() - _t_hizoo
            self._timing_hizoo_steps += 1
            if self._timing_hizoo_steps == 100:
                print(
                    f"\n[TIMING single_Hessian_step_update] First 100 steps total: {self._timing_hizoo_total:.4f}s\n",
                    flush=True,
                )
        # --- END TEMP TIMING ---
        return loss_out
    def _save_hessian_stats(self):
        """保存 Hessian 统计信息到 JSON 文件"""
        import json
        import os
        from pathlib import Path
        
        if not self.hessian_stats_file:
            return
        
        if len(self.hessian_stats) == 0:
            return
        
        # 确保目录存在
        output_path = Path(self.hessian_stats_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 保存统计信息
        with open(output_path, 'w') as f:
            json.dump(self.hessian_stats, f, indent=2)
        
        # 只在每 100 步打印一次日志，避免日志过多
        if self.state.global_step % 1000 == 0:
            logger.info(f"Hessian 统计信息已保存到: {self.hessian_stats_file} (共 {len(self.hessian_stats)} 条记录)")
    
    def _save_loss_stats(self):
        """保存 loss 统计信息到 JSON 文件"""
        import json
        import os
        from pathlib import Path
        
        if not self.loss_stats_file:
            return
        
        if len(self.loss_stats) == 0:
            return
        
        # 确保目录存在
        output_path = Path(self.loss_stats_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 保存统计信息
        with open(output_path, 'w') as f:
            json.dump(self.loss_stats, f, indent=2)
        
        # 只在每 1000 步打印一次日志，避免日志过多
        if self.state.global_step % 1000 == 0:
            logger.info(f"Loss 统计信息已保存到: {self.loss_stats_file} (共 {len(self.loss_stats)} 条记录)")


    def zo_perturb_parameters(self, random_seed=None, scaling_factor=1):
        """
        Perturb the parameters with random vector z.
        Input: 
        - random_seed: random seed for MeZO in-place perturbation (if it's None, we will use self.zo_random_seed)
        - scaling_factor: theta = theta + scaling_factor * z * eps
        """

        # Set the random seed to ensure that we sample the same z for perturbation/update
        torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
        
        for name, param in self.named_parameters_to_optim:
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type=self.perturb_type)
            param.data = param.data + scaling_factor * z * self.args.zo_eps


    def zo_forward(self, model, inputs):
        """
        Get (no gradient) loss from the model. Dropout is turned off too.
        """
        model.eval()
        with torch.inference_mode():
            inputs = self._prepare_inputs(inputs)
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            if self.args.n_gpu > 1:
                # Warning: this is copied from the original Huggingface Trainer. Untested.
                loss = loss.mean()  # mean() to average on multi-gpu parallel training
        return loss.detach()

    def zo_step(self, model, inputs):
        """
        Estimate gradient by MeZO. Return the loss from f(theta + z)
        """
        args = self.args

        # What parameters to optimize 
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))

        # Sample the random seed for sampling z
        self.zo_random_seed = np.random.randint(1000000000)

        # First function evaluation
        self.zo_perturb_parameters(scaling_factor=1)
        loss1 = self.zo_forward(model, inputs)

        # Second function evaluation
        self.zo_perturb_parameters(scaling_factor=-2)
        loss2 = self.zo_forward(model, inputs)

        self.projected_grad = ((loss1 - loss2) / (2 * self.args.zo_eps)).item()

        # No gradient accumulation support
        assert self.args.gradient_accumulation_steps == 1

        # Reset model back to its parameters at start of step
        self.zo_perturb_parameters(scaling_factor=1)
        
        return loss1


    def zo_update(self, model):
        args = self.args
        # Reset the random seed for sampling zs
        torch.manual_seed(self.zo_random_seed) 
        for name, param in self.named_parameters_to_optim:
            # Resample z
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type=self.perturb_type)
            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                param.data = param.data - self._get_learning_rate() * (self.projected_grad * z + args.weight_decay * param.data)
            else:
                param.data = param.data - self._get_learning_rate() * (self.projected_grad * z)
        self.lr_scheduler.step()


    ############## Misc overload functions ##############
    def _set_signature_columns_if_needed(self):
        """
        We overload this function for non-differentiable objective training to pass "gold" -- the gold text for the task
        """
        if self._signature_columns is None:
            # Inspect model forward signature to keep only the arguments it accepts.
            signature = inspect.signature(self.model.forward)
            self._signature_columns = list(signature.parameters.keys())
            # Labels may be named label or label_ids, the default data collator handles that.
            self._signature_columns += list(set(["label", "label_ids"] + self.label_names))
            self._signature_columns += ["gold"]

    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        if output_dir is None:
            output_dir = self.args.output_dir

        if is_torch_tpu_available():
            self._save_tpu(output_dir)
        elif self.args.should_save:
            self._save(output_dir)

        # Push to the Hub when `save_model` is called by the user.
        if self.args.push_to_hub and not _internal_call:
            self.push_to_hub(commit_message="Model save")

    def _maybe_log_save_evaluate(self, tr_loss, model, trial, epoch, ignore_keys_for_eval):

        if self.state.global_step%10==0: 
            logs: Dict[str, float] = {}
            tr_loss_scalar = self._nested_gather(tr_loss).mean().item()
            tr_loss -= tr_loss
            logs["train_loss"] = round(tr_loss_scalar / (10), 4)
            logs["learning_rate"] = self._get_learning_rate()
            self._total_loss_scalar += tr_loss_scalar
            self._globalstep_last_logged = self.state.global_step
            self.store_flos()
            self.log(logs)

        metrics = None
        if self.state.global_step%self.args.save_steps==0:
            metrics = self.evaluate(ignore_keys=ignore_keys_for_eval)
            self._report_to_hp_search(trial, self.state.global_step, metrics)

            # Run delayed LR scheduler now that metrics are populated
            if isinstance(self.lr_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                metric_to_check = self.args.metric_for_best_model
                if not metric_to_check.startswith("eval_"):
                    metric_to_check = f"eval_{metric_to_check}"
                self.lr_scheduler.step(metrics[metric_to_check])
        
            if metrics['eval_loss']<self.best_eval_loss:
                self.control.should_save = True
                self._save_checkpoint(model, trial, metrics)
                self.control = self.callback_handler.on_save(self.args, self.state, self.control)
                self.control.should_save = False


    def _save_checkpoint(self, model, trial, metrics=None):
        # In all cases, including ddp/dp/deepspeed, self.model is always a reference to the model we
        # want to save except FullyShardedDDP.
        # assert unwrap_model(model) is self.model, "internal model should be a reference to self.model"

        # Save model checkpoint
        checkpoint_folder = f"{PREFIX_CHECKPOINT_DIR}-{self.state.global_step}"

        if self.hp_search_backend is None and trial is None:
            self.store_flos()

        run_dir = self._get_output_dir(trial=trial)
        output_dir = os.path.join(run_dir, checkpoint_folder)
        self.save_model(output_dir, _internal_call=True)
        if self.deepspeed:
            # under zero3 model file itself doesn't get saved since it's bogus! Unless deepspeed
            # config `stage3_gather_16bit_weights_on_model_save` is True
            self.deepspeed.save_checkpoint(output_dir)

        if is_torch_tpu_available():
            xm.rendezvous("saving_optimizer_states")
            xm.save(self.optimizer.state_dict(), os.path.join(output_dir, OPTIMIZER_NAME))
            with warnings.catch_warnings(record=True) as caught_warnings:
                xm.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, SCHEDULER_NAME))
                reissue_pt_warnings(caught_warnings)
        elif is_sagemaker_mp_enabled():
            opt_state_dict = self.optimizer.local_state_dict(gather_if_shard=False)
            smp.barrier()
            if smp.rdp_rank() == 0 or smp.state.cfg.shard_optimizer_state:
                smp.save(
                    opt_state_dict,
                    os.path.join(output_dir, OPTIMIZER_NAME),
                    partial=True,
                    v3=smp.state.cfg.shard_optimizer_state,
                )
            if self.args.should_save:
                with warnings.catch_warnings(record=True) as caught_warnings:
                    torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, SCHEDULER_NAME))
                reissue_pt_warnings(caught_warnings)
                if self.do_grad_scaling:
                    torch.save(self.scaler.state_dict(), os.path.join(output_dir, SCALER_NAME))
        elif self.args.should_save and not self.deepspeed:
            # deepspeed.save_checkpoint above saves model/optim/sched
            torch.save(self.optimizer.state_dict(), os.path.join(output_dir, OPTIMIZER_NAME))
            with warnings.catch_warnings(record=True) as caught_warnings:
                torch.save(self.lr_scheduler.state_dict(), os.path.join(output_dir, SCHEDULER_NAME))
            reissue_pt_warnings(caught_warnings)
            if self.do_grad_scaling:
                torch.save(self.scaler.state_dict(), os.path.join(output_dir, SCALER_NAME))

        # Determine the new best metric / best model checkpoint
        if metrics is not None and self.args.metric_for_best_model is not None:
            metric_to_check = self.args.metric_for_best_model
            if not metric_to_check.startswith("eval_"):
                metric_to_check = f"eval_{metric_to_check}"
            metric_value = metrics[metric_to_check]

            operator = np.greater if self.args.greater_is_better else np.less
            if (
                self.state.best_metric is None
                or self.state.best_model_checkpoint is None
                or operator(metric_value, self.state.best_metric)
            ):
                self.state.best_metric = metric_value
                self.state.best_model_checkpoint = output_dir

        # Save the Trainer state
        if self.args.should_save:
            self.state.save_to_json(os.path.join(output_dir, TRAINER_STATE_NAME))

        # Save RNG state in non-distributed training
        rng_states = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "cpu": torch.random.get_rng_state(),
        }
        if torch.cuda.is_available():
            if self.args.local_rank == -1:
                # In non distributed, we save the global CUDA RNG state (will take care of DataParallel)
                rng_states["cuda"] = torch.cuda.random.get_rng_state_all()
            else:
                rng_states["cuda"] = torch.cuda.random.get_rng_state()

        if is_torch_tpu_available():
            rng_states["xla"] = xm.get_rng_state()

        # A process can arrive here before the process 0 has a chance to save the model, in which case output_dir may
        # not yet exist.
        os.makedirs(output_dir, exist_ok=True)

        if self.args.world_size <= 1:
            torch.save(rng_states, os.path.join(output_dir, "rng_state.pth"))
        else:
            torch.save(rng_states, os.path.join(output_dir, f"rng_state_{self.args.process_index}.pth"))

        if self.args.push_to_hub:
            self._push_from_checkpoint(output_dir)

        # Maybe delete some older checkpoints.
        if self.args.should_save:
            self._rotate_checkpoints(use_mtime=True, output_dir=run_dir)
