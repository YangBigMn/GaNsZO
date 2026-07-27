# TODO H-MeZO install but only reserve ZO logic and delete FO relevant parts
# coding=utf-8
# Copyright 2020-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The Trainer class, to easily train a 🤗 Transformers from scratch or finetune it on a new task.
"""
from utils import (
    forward_wrap_with_option_len,
    forward_wrap_with_option_len_pzo,
    forward_wrap_with_option_len_pzo_logits,
)
import contextlib
import functools
import glob
import inspect
import json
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

# Integrations must be imported before ML frameworks:
from transformers.integrations import (  # isort: split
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

import torch
import torch.distributed as dist
from torch.nn.utils.stateless import functional_call
from packaging import version
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from transformers import __version__
from transformers.configuration_utils import PretrainedConfig
from transformers.data.data_collator import DataCollator, DataCollatorWithPadding, default_data_collator
from transformers.debug_utils import DebugOption, DebugUnderflowOverflow
#from transformers.deepspeed import deepspeed_init, is_deepspeed_zero3_enabled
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
    #ShardedDDPOption,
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


class HMeZOTrainer(Trainer):
    from transformers.trainer_pt_utils import _get_learning_rate, log_metrics, metrics_format, save_metrics, save_state

    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        """
        We overload the original training loop to add linear probing and MeZO. Search key word "MeZO added"
        for those updates.
        """
        self._train_batch_size = batch_size
        # Data loader and number of training steps
        train_dataloader = self.get_train_dataloader()
        self.best_eval_loss = 100.0
        self.do_grad_scaling = False
        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number of training steps per epoch: num_update_steps_per_epoch
        # total number of training steps to execute: max_steps
        total_train_batch_size = args.train_batch_size * args.gradient_accumulation_steps * args.world_size

        self.Record_path = "./SST2_q_hessian_smooth.json"

        len_dataloader = None
        if has_length(train_dataloader):
            len_dataloader = len(train_dataloader)
            num_update_steps_per_epoch = len_dataloader // args.gradient_accumulation_steps
            num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
            num_examples = self.num_examples(train_dataloader)
            if args.max_steps > 0:
                max_steps = args.max_steps
                num_train_epochs = args.max_steps // num_update_steps_per_epoch + int(
                    args.max_steps % num_update_steps_per_epoch > 0
                )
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

        # Check if saved optimizer or scheduler states exist
        self._load_optimizer_and_scheduler(resume_from_checkpoint)

        # important: at this point:
        # self.model         is the Transformers Model
        # self.model_wrapped is DDP(Transformers Model), Deepspeed(Transformers Model), etc.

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
        self.coefficients = []
        self.momentum_fb_min = 0.0
        self.momentum_fb_max = 1.0
        self.pzo_single_forward = False
        self.grad_last = None
        self.o_last = None
        self.perturb_type = self.args.perturb_type
        self.Hessian_estimate = True
        self.adjust_lm_head = True if self.args.adjust_lm_head == "True" else False
        self.hmezo_l = True if self.args.hmezo_l == "True" else False
        self.q = 1.0
        self.step_interval = self.args.step_interval
        self.rank_r = self.args.rank_r
        # Gradient batch splitting to reduce autograd peak memory.
        # If the batch-first dimension is B and grad_bs=k, we compute autograd gradients on chunks of size k,
        # then merge them back to the full tensor.
        self.grad_bs = getattr(self.args, "grad_bs", 1)
        self.zHz = None
        self.zHz_jvp = None
        self.jvp = False #if str(getattr(self.args, "jvp", "False")) == "True" else False
        # z^T H z estimation config (set here directly, not from args)
        self.zhz_estimate_method = "none"  # options: "none", "hvp", "central_diff"
        self.zhz_center_diff_eps = self.args.zo_eps
        self.Hessian_matrix = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                if not self.hmezo_l:
                    self.Hessian_matrix[name] = torch.ones(size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
                else:
                    self.Hessian_matrix[name] = 1.0
        self.reset_momentum_fb(self.momentum_fb_max)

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

        # 记录前100步的开始时间
        self.training_start_time = time.time()

        # Skip the first epochs_trained epochs to get the random state of the dataloader at the right point.
        if not args.ignore_data_skip:
            for epoch in range(epochs_trained):
                is_random_sampler = hasattr(train_dataloader, "sampler") and isinstance(
                    train_dataloader.sampler, RandomSampler
                )
                if not is_random_sampler:
                    # We just need to begin an iteration to create the randomization of the sampler.
                    # That was before PyTorch 1.11 however...
                    for _ in train_dataloader:
                        break
                else:
                    # Otherwise we need to call the whooooole sampler cause there is some random operation added
                    # AT THE VERY END!
                    _ = list(train_dataloader.sampler)

        for epoch in range(epochs_trained, num_train_epochs):
            #self.reset_momentum_fb(self.momentum_fb_min + (self.momentum_fb_max - self.momentum_fb_min) * (epoch - epochs_trained) / (num_train_epochs - epochs_trained))
            if args.trainer == "hzo" or args.trainer == "zo":
                def fixed(x):
                    return x
                def cyclic_value(t,period):
                    radian = 2 * math.pi * (t % period) / period
                    return 1 - math.cos(radian)
                def hyperbola_value(t,k=0.2):
                    return (self.momentum_fb_max / (1 + k*t) if t < 5 else 0.0)
                def binary(t):
                    return 1.0 if t < 10 else 0.0
                def admm_0_1(t):
                    return 1.0 if t % 2 == 0 else 0.0
                def hyperbola_restart(t,k=0.2):
                    t = t % 5
                    if t == 4:
                        return 0.0
                    else:
                        return self.momentum_fb_max / (1 + k*t)
                def admm_4_1(t):
                    if t % 5 == 0:
                        return 1.0
                    else:
                        return 0.0
                def cyclic_hyperbola(t,T,k):
                    cyc = T // k
                    if t >= cyc * k:
                        return self.momentum_fb_min
                    t = t % cyc
                    return (self.momentum_fb_max / (1 + 10 * t) if t <= 50 else self.momentum_fb_min)
                #self.reset_momentum_fb((self.momentum_fb_min+self.momentum_fb_max)/2 * (cyclic_value(epoch-epochs_trained,(num_train_epochs-epochs_trained)/4.0)))
                #self.reset_momentum_fb(hyperbola_value(epoch - epochs_trained))
                #self.reset_momentum_fb(binary(epoch-epochs_trained))
                #self.reset_momentum_fb(admm_0_1(epoch-epochs_trained))
                #self.reset_momentum_fb(hyperbola_restart(epoch-epochs_trained))
                #self.reset_momentum_fb(admm_4_1(epoch-epochs_trained))
                self.reset_momentum_fb(fixed(1.0))
                #self.reset_momentum_fb(cyclic_hyperbola(epoch-epochs_trained,num_train_epochs-epochs_trained,2))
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

                # MeZO added: estimate gradient
                tr_loss_step = self.pzo_step(model,inputs)
                if (
                    args.logging_nan_inf_filter
                    and not is_torch_tpu_available()
                    and (torch.isnan(tr_loss_step) or torch.isinf(tr_loss_step))
                ):
                    # if loss is nan or inf simply add the average of previous logged losses
                    tr_loss += tr_loss / (1 + self.state.global_step - self._globalstep_last_logged)
                else:
                    tr_loss += tr_loss_step

                self.current_flos += float(self.floating_point_ops(inputs))

                # Optimizer step for deepspeed must be called on every step regardless of the value of gradient_accumulation_steps
                if self.deepspeed:
                    self.deepspeed.step()

                if (step + 1) % args.gradient_accumulation_steps == 0 or (
                    # last step in epoch but step is always smaller than gradient_accumulation_steps
                    steps_in_epoch <= args.gradient_accumulation_steps
                    and (step + 1) == steps_in_epoch
                ):
                    # MeZO added: update model with the estimated gradient
                    self.pzo_update(model)
                    ema_q = list((self.Hessian_matrix).values())[0]
                    hessian_information = {
                        "q":self.q.item(),
                        "hessian_matrix":ema_q if isinstance(ema_q,float) else ema_q.item(),
                        "zHz": self.zHz if self.zHz is not None else 0.0,
                        "zHz_jvp": self.zHz_jvp if self.zHz_jvp is not None else 0.0,
                        "zhz_method": self.zhz_estimate_method,
                    }

                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch
                    self.control = self.callback_handler.on_step_end(args, self.state, self.control)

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
                    self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval,hessian_inform=hessian_information)
                else:
                    self.control = self.callback_handler.on_substep_end(args, self.state, self.control)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break
            if step < 0:
                logger.warning(
                    "There seems to be not a single sample in your epoch_iterator, stopping training at step"
                    f" {self.state.global_step}! This is expected if you're using an IterableDataset and set"
                    f" num_steps ({max_steps}) higher than the number of available samples."
                )
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)
            self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)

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
        zero_step_samples = int(getattr(args, "zero_step_samples", 0))
        if args.trainer == "hzo" and zero_step_samples > 0:
            logger.info(f"Run post-training zero-step analysis with {zero_step_samples} samples.")
            self.run_zero_step_analysis(num_samples=zero_step_samples)
        self._load_best_model()

        # add remaining tr_loss
        self._total_loss_scalar += tr_loss.item()
        train_loss = self._total_loss_scalar / max(1, self.state.global_step)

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

    def run_zero_step_analysis(self, num_samples: int = 100):
        """
        Zero-step mode: do not update parameters, only run post-step statistics
        (zHz / zHz_jvp) on one fixed batch for multiple random z samples.
        """
        path = './json_files/OPT1.3B_zHz_zGz_1w.json'
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model = self.model
        model.eval()
        self.perturb_type = "coordinate"
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))
        self.num_Layer = len(self.named_parameters_to_optim)

        dataloader = self.get_train_dataloader()
        try:
            first_inputs = next(iter(dataloader))
        except StopIteration:
            logger.warning("No batch found in train dataloader for zero-step analysis.")
            return []

        results = []
        for i in range(num_samples):
            import copy
            inputs = copy.deepcopy(first_inputs)
            inputs_copy = copy.deepcopy(inputs)
            random_seed = np.random.randint(1000000000)

            loss, o0, grad_last = self.pzo_forward(model, inputs_copy, need_grad=True)

            if self.perturb_type == 'LOZO':
                self.LOZO_perturb_parameters(random_seed, 1)
            else:
                self.pzo_perturb_parameters(random_seed, 1)
            loss1, o1, _ = self.pzo_forward(model, inputs, need_grad=False)
            if self.perturb_type == 'LOZO':
                self.LOZO_perturb_parameters(random_seed, -1)
            else:
                self.pzo_perturb_parameters(random_seed, -1)

            self.grad_last = grad_last[0]
            o = o1 - o0
            self.o_last = o0

            delta_o_dot_grad = torch.sum(o * self.grad_last)
            self.delta_o_dot_grad = delta_o_dot_grad.detach()
            grad_update = torch.autograd.grad(delta_o_dot_grad, o0, retain_graph=False, create_graph=False)[0]
            self.grad_last = self.grad_last + grad_update
            self.q = torch.sum(self.grad_last * o) / (self.args.zo_eps)

            self.zHz = self.compute_zhz(
                model,
                inputs,
                random_seed=random_seed,
                method=self.zhz_estimate_method,
                loss0=loss,
                loss_plus=loss1,
            )

            if self.jvp:
                inputs_jvp = copy.deepcopy(inputs)
                _, o0_jvp, grad_last_jvp = self.pzo_forward(model, inputs_jvp, need_grad=True)
                grad_h_jvp = grad_last_jvp[0]
                u = self.compute_hidden_param_jvp(model, inputs_copy, random_seed)
                self.zHz_jvp = self.compute_zhz_from_hidden_jvp(o0_jvp, grad_h_jvp, u)
            else:
                self.zHz_jvp = None

            item = {
                "idx": i,
                "seed": int(random_seed),
                "loss0": float(loss.item()),
                "q": float(self.q.item()) if torch.is_tensor(self.q) else float(self.q),
                "zHz": float(self.zHz) if self.zHz is not None else 0.0,
                "zHz_jvp": float(self.zHz_jvp) if self.zHz_jvp is not None else 0.0,
            }
            logger.info(f"[zero-step] {item}")
            results.append(item)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        return results


    ############## MeZO ##############
    def my_compute_loss(self, model, inputs, return_outputs=False, need_grad=False, Hessian_estimate=False, adjust_lm_head=False):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Subclass and override for custom behavior.
        """
        if self.label_smoother is not None and "labels" in inputs:
            labels = inputs.pop("labels")
        else:
            labels = None
        
        outputs = model(need_grad, Hessian_estimate, adjust_lm_head,  **inputs)
        # Save past state if it exists
        # TODO: this needs to be fixed and made cleaner later.
        if self.args.past_index >= 0:
            self._past = outputs[self.args.past_index]

        if labels is not None:
            if unwrap_model(model)._get_name() in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        return (loss, outputs) if return_outputs else loss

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
        if self.args.non_diff:
            # Non-differentiable objective (may require autoregressive generation)
            return self.zo_forward_nondiff(model, inputs)

        with torch.inference_mode():
            inputs = self._prepare_inputs(inputs)
        
            with self.compute_loss_context_manager():
                loss = self.my_compute_loss(model, inputs)
            if self.args.n_gpu > 1:
                # Warning: this is copied from the original Huggingface Trainer. Untested.
                loss = loss.mean()  # mean() to average on multi-gpu parallel training
        return loss.detach()


    def zo_forward_nondiff(self, model, inputs):
        """
        Get (no gradient) non-diffiable loss from the model.
        """
        model.eval()
        assert self.args.task_name == "SQuAD", "Non differentiable objective only supports SQuAD for now."

        with torch.inference_mode():
            inputs = self._prepare_inputs(inputs)
            args = self.args
            outputs = self.model.generate(
                inputs["input_ids"], do_sample=args.sampling, temperature=args.temperature, 
                num_beams=args.num_beams, top_p=args.top_p, top_k=args.top_k, max_new_tokens=min(args.max_new_tokens, args.max_length - inputs["input_ids"].size(1)), 
                num_return_sequences=1, eos_token_id=[self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1], self.tokenizer.eos_token_id],
            )
            output_text = []
            for i in range(len(outputs)):
                output_text.append(self.tokenizer.decode(outputs[i][inputs["input_ids"].size(1):], skip_special_tokens=True).strip())
            f1s = [f1(output_text[i], inputs['gold'][i]) for i in range(len(output_text))]
        
        return -torch.tensor(np.mean(f1s), dtype=torch.float32)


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
        """
        Update the parameters with the estimated gradients.
        """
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

    ############## My Sliding Window ZO ##############
    
    def reset_momentum_fb(self,momentum_fb):
        pzo_ft_lr = 4e-7
        zo_ft_lr = 1e-7
        pzo_lora_lr = 2.5e-5
        zo_lora_lr = 5e-5
        pzo_prefix_lr = 1e-3
        pzo_prefix_lr = 1e-3
        self.momentum_fb = momentum_fb
        
        if self.momentum_fb == self.momentum_fb_min:
            self.args.trainer = "zo"
            #self.args.learning_rate = zo_ft_lr
            self.model.forward = forward_wrap_with_option_len.__get__(self.model, type(self.model))
        else:
            if self.momentum_fb == self.momentum_fb_max:
                self.args.trainer = "hzo"
            #    self.args.learning_rate = pzo_ft_lr  
                self.model.forward = forward_wrap_with_option_len_pzo.__get__(self.model, type(self.model)) if self.args.logits == "False" else forward_wrap_with_option_len_pzo_logits.__get__(self.model, type(self.model))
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
        elif type == 'Sphere':
            z = torch.normal(mean=0,std=1,size=size,device=device,dtype=dtype)
            return z / torch.norm(z) / math.sqrt(self.num_Layer)
        elif type == "Rand":
            return (torch.rand(size=size,dtype=dtype,device=device) - 0.5) * 2 * math.sqrt(3)
        else:
            raise NotImplementedError

    def Hessian_mode(self,model,inputs,random_seed):
        model.forward = forward_wrap_with_option_len.__get__(model, type(model))
        with torch.enable_grad():
            inputs = self._prepare_inputs(inputs)
            with self.compute_loss_context_manager():
                loss = self.my_compute_loss(model, inputs,need_grad=False, Hessian_estimate=self.Hessian_estimate,adjust_lm_head=self.adjust_lm_head)
            grad_params = torch.autograd.grad(loss, 
            [p for _,p in self.named_parameters_to_optim], 
            create_graph=True)
        def sample_direction_list(seed):
            torch.manual_seed(seed if seed is not None else self.zo_random_seed)
            perturb_mode = str(self.perturb_type).strip().lower()
            if perturb_mode == "coordinate":
                if len(self.named_parameters_to_optim) == 0:
                    return []
                param_idx = int(torch.randint(0, len(self.named_parameters_to_optim), (1,)).item())
                _, chosen_param = self.named_parameters_to_optim[param_idx]
                coord_idx = int(torch.randint(0, chosen_param.data.numel(), (1,)).item())
                z_list = []
                for idx, (_, param) in enumerate(self.named_parameters_to_optim):
                    z = torch.zeros_like(param.data)
                    if idx == param_idx:
                        z.view(-1)[coord_idx] = 1.0
                    z.requires_grad_(False)
                    z_list.append(z)
                return z_list
            z_list = []
            for _, param in self.named_parameters_to_optim:
                z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type=self.perturb_type)
                z.requires_grad_(False)
                z_list.append(z)
            return z_list

        z_list = sample_direction_list(random_seed)
        grad_z_dot = 0.0
        for z, g in zip(z_list, grad_params):
            #if torch.isnan(g).any():
            #    print(name,"g has NaN")
            grad_z_dot = grad_z_dot + torch.sum(z * g)
        #print("grad z dot: ",grad_z_dot.item())
        with torch.enable_grad():
            hvp = torch.autograd.grad(
                grad_z_dot,
                [p for _,p in self.named_parameters_to_optim],
                retain_graph=False,
                create_graph=False,
            )
        zHz = 0.0
        for z, hz in zip(z_list, hvp):
            #if torch.isnan(hz).any():
            #    print(name,"has NaN")
            #z = z / torch.norm(z)
            zHz += torch.sum(z * hz)
        model.forward = forward_wrap_with_option_len_pzo.__get__(model, type(model)) if self.args.logits == "False" else forward_wrap_with_option_len_pzo_logits.__get__(model, type(model))
        model.zero_grad(set_to_none=True)

        return zHz.item()
            
        

    def pzo_perturb_parameters(self,random_seed,scaling_factor=1):
        torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
        with torch.no_grad():
            perturb_mode = str(self.perturb_type).strip().lower()
            if perturb_mode == "coordinate":
                if len(self.named_parameters_to_optim) == 0:
                    return
                # Sample one parameter tensor index and one coordinate index reproducibly.
                param_idx = int(torch.randint(0, len(self.named_parameters_to_optim), (1,)).item())
                _, chosen_param = self.named_parameters_to_optim[param_idx]
                coord_idx = int(torch.randint(0, chosen_param.data.numel(), (1,)).item())
                for idx, (name, param) in enumerate(self.named_parameters_to_optim):
                    if idx == param_idx:
                        z = torch.zeros_like(param.data)
                        z.view(-1)[coord_idx] = 1.0
                    else:
                        z = torch.zeros_like(param.data)
                    param.data = param.data + scaling_factor * z * self.args.zo_eps
            else:
                for name, param in self.named_parameters_to_optim:
                    z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type=self.perturb_type)
                    param.data = param.data + scaling_factor * z * self.args.zo_eps
    
    def pzo_forward(self,model,inputs,need_grad=False):
        model.eval()
        with torch.no_grad():
            inputs = self._prepare_inputs(inputs)
            with self.compute_loss_context_manager():
                loss,lm_state,grad_last = self.my_compute_loss(model, inputs,need_grad=need_grad, Hessian_estimate=self.Hessian_estimate,adjust_lm_head=self.adjust_lm_head)
            if self.args.n_gpu > 1:
                # Warning: this is copied from the original Huggingface Trainer. Untested.
                loss = loss.mean()  # mean() to average on multi-gpu parallel training
        return loss.data,lm_state,grad_last

    def _pzo_grad_hvp_generation(self, model, inputs, o0, o, need_hvp):
        """
        Memory-efficient "top of the model" autodiff for GaNsZO on generation tasks
        (``num_options is None``).

        The two model forwards in ``pzo_step`` already produced the (detached)
        last_hidden_state ``o0`` and the activation delta ``o = o1 - o0``. Here we ONLY
        recompute ``lm_head`` + cross-entropy on ``o0`` -- no transformer body -- and we do
        it in batch chunks of size ``self.grad_bs`` so the full ``[B, S, V]`` logits tensor
        never materializes at once, and the ``create_graph=True`` graph is built and freed
        per chunk instead of being retained across both forwards.

        Returns ``(grad_last, grad_update)`` with the SAME values as the un-chunked
        ``forward_wrap_with_option_len_pzo`` + ``pzo_step`` path:
          - ``grad_last``   = dL/d(last_hidden_state)                         [B, S, H]
          - ``grad_update`` = (d^2 L / d o0^2) @ o   (Gauss-Newton HVP)       [B, S, H] or None

        Equivalence: CE uses reduction='mean' over all non-(-100) tokens, i.e. a global
        normalizer ``N``. The loss is separable across the batch, so per chunk we take a
        ``reduction='sum'`` grad/HVP and divide by the global ``N`` -- identical to
        differentiating the mean loss, since chunks are independent in ``o0``.
        """
        input_ids = inputs["input_ids"]
        option_len = inputs["option_len"]
        vocab = model.config.vocab_size
        pad_id = model.config.pad_token_id

        # Shifted / option-masked labels (identical to forward_wrap_with_option_len_pzo).
        shift_labels = torch.clone(input_ids)[..., 1:].contiguous()
        shift_labels[shift_labels == pad_id] = -100
        for _i, _len in enumerate(option_len):
            shift_labels[_i, :-_len] = -100
        shift_labels = shift_labels.to(o0.device)

        # Global mean-reduction normalizer (number of scored tokens across the whole batch).
        N = (shift_labels != -100).sum().clamp(min=1).to(o0.dtype)

        grad_last = torch.zeros_like(o0)
        grad_update = torch.zeros_like(o0) if need_hvp else None

        lm_head = model.get_output_embeddings()
        bs = o0.shape[0]
        chunk = max(1, int(getattr(self, "grad_bs", 1)))
        _t_grad_start = time.perf_counter()
        for s in range(0, bs, chunk):
            e = min(s + chunk, bs)
            o0_c = o0[s:e].detach().requires_grad_(True)
            with torch.enable_grad():
                # Shift so that tokens < n predict n (slice the last position off the logits).
                logits_c = lm_head(o0_c)[..., :-1, :]
                sum_nll = nn.functional.cross_entropy(
                    logits_c.reshape(-1, vocab),
                    shift_labels[s:e].reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                # dL_sum/d o0_c ; create_graph so a second backward can form the HVP.
                g_c = torch.autograd.grad(sum_nll, o0_c, create_graph=need_hvp)[0]
            grad_last[s:e] = (g_c / N).detach()
            if need_hvp:
                d_c = torch.sum(o[s:e] * g_c)
                hvp_c = torch.autograd.grad(d_c, o0_c, retain_graph=False)[0]
                grad_update[s:e] = (hvp_c / N).detach()
                del d_c, hvp_c
            del o0_c, logits_c, g_c, sum_nll
        self._mezo_first_grad_time_sec = float(time.perf_counter() - _t_grad_start)
        return grad_last, grad_update

    def pzo_step(self,model,inputs):
        if hasattr(self, "step"):
            self.step += 1
        else:
            self.step = 0
            self.v = {}

        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))
        self.num_Layer = len(self.named_parameters_to_optim)
        import copy
        inputs_copy = copy.deepcopy(inputs)

        random_seed = np.random.randint(1000000000)

        # Check multi_sample mode
        args = self.args
        use_multisample = (
            str(getattr(args, 'multiple_sample', 'False')).lower() == 'true'
            and int(getattr(args, 'num_samples', 1)) > 1
        )

        if use_multisample:
            num_samples = int(getattr(args, 'num_samples', 1))
            base_seed = random_seed

            # One shared forward pass with gradients at base point; keep graph for multiple autograd calls
            loss, o0, grad_last = self.pzo_forward(model, inputs_copy, need_grad=True)
            grad_last_base = grad_last[0]
            self.grad_last = grad_last_base
            self.o_last = o0

            pzo_seeds_samples = []
            q_list = []
            for i in range(num_samples):
                seed_i = base_seed + i
                if self.perturb_type == 'LOZO':
                    self.LOZO_perturb_parameters(seed_i, 1)
                else:
                    self.pzo_perturb_parameters(seed_i, 1)

                _, o1_i, _ = self.pzo_forward(model, inputs, need_grad=False)

                if self.perturb_type == 'LOZO':
                    self.LOZO_perturb_parameters(seed_i, -1)
                else:
                    self.pzo_perturb_parameters(seed_i, -1)

                o_i = o1_i - o0
                delta_o_dot_grad_i = torch.sum(o_i * grad_last_base)
                # Always retain_graph=True to keep the o0 trunk alive across samples.
                # Branch nodes (o_i, delta_o_dot_grad_i, grad_update_i) are freed
                # immediately via explicit del below, so peak memory stays bounded.
                grad_update_i = torch.autograd.grad(
                    delta_o_dot_grad_i, o0,
                    retain_graph=True, create_graph=False
                )[0]
                grad_last_corrected_i = grad_last_base + grad_update_i
                q_i = torch.sum(grad_last_corrected_i * o_i) / self.args.zo_eps

                pzo_seeds_samples.append((seed_i, delta_o_dot_grad_i.detach(), q_i.detach()))
                q_list.append(q_i.item())
                # Explicitly free all sample-specific intermediates so the branch is
                # released before the next sample is computed; trunk (o0) stays alive.
                del o1_i, o_i, delta_o_dot_grad_i, grad_update_i, grad_last_corrected_i, q_i

            self.pzo_seeds_samples = pzo_seeds_samples
            self.q = torch.tensor(sum(q_list) / len(q_list), dtype=torch.float32)
            self.q_list = q_list
            # Trunk no longer needed after all samples are done
            del o0, grad_last_base, grad_last
            return loss

        # ---- Single-sample path ----
        # For generation tasks (num_options is None) we take the memory-efficient route:
        # both forwards run WITHOUT retaining an autodiff graph, and the top-of-model
        # grad + Gauss-Newton HVP are recomputed chunk-by-chunk afterwards (see
        # _pzo_grad_hvp_generation). This keeps peak memory at MeZO levels instead of
        # holding the full [B, S, V] logits graph alive across both forwards.
        # Classification (num_options set) and adjust_lm_head keep the original path.
        num_options = inputs.get("num_options", None)
        use_efficient = (num_options is None) and (not self.adjust_lm_head)

        if use_efficient:
            # First forward at base params: only need loss (for logging) + o0.
            loss, o0, _ = self.pzo_forward(model, inputs_copy, need_grad=False)
        else:
            # First forward pass at original parameters (with gradients)
            loss, o0, grad_last = self.pzo_forward(model, inputs_copy, need_grad=True)

        # Perturb parameters: +eps
        if self.perturb_type == 'LOZO':
            self.LOZO_perturb_parameters(random_seed, 1)
        else:
            self.pzo_perturb_parameters(random_seed, 1)

        # Second forward pass at perturbed parameters (without gradients)
        loss1, o1, _ = self.pzo_forward(model, inputs, need_grad=False)

        # Reset parameters: -eps (back to original)
        if self.perturb_type == 'LOZO':
            self.LOZO_perturb_parameters(random_seed, -1)
        else:
            self.pzo_perturb_parameters(random_seed, -1)

        o = o1 - o0
        self.o_last = o0

        if use_efficient:
            grad_last_t, grad_update = self._pzo_grad_hvp_generation(
                model, inputs_copy, o0, o, need_hvp=self.Hessian_estimate)
            self.grad_last = grad_last_t
            delta_o_dot_grad = torch.sum(o * self.grad_last)
            if self.Hessian_estimate:
                self.delta_o_dot_grad = delta_o_dot_grad.detach()
                # grad_update from _pzo_grad_hvp_generation is already the FINAL corrected
                # gradient H@o (o treated as constant), matching grad_last_final = H@o in the
                # multisample / non-efficient paths. Assign it directly -- do NOT add the base
                # grad_last again, which would double-count the O(1) g.o/eps term.
                self.grad_last = grad_update
                self.q = torch.sum(self.grad_last * o) / (self.args.zo_eps)
        else:
            self.grad_last = grad_last[0]
            delta_o_dot_grad = torch.sum(o * self.grad_last)
            if self.Hessian_estimate:
                self.delta_o_dot_grad = delta_o_dot_grad.detach()
                grad_update = torch.autograd.grad(delta_o_dot_grad, o0, retain_graph=False, create_graph=False)[0]
                self.grad_last = self.grad_last + grad_update
                self.q = torch.sum(self.grad_last * o) / (self.args.zo_eps)

        self.random_seed = random_seed
        return loss
    def pzo_update(self,model,rho=1):
        with torch.no_grad():
            args = self.args
            lr = self._get_learning_rate()

            # ---- Multi-sample path: skip Hessian EMA, average updates across samples ----
            use_multisample = (
                str(getattr(args, 'multiple_sample', 'False')).lower() == 'true'
                and int(getattr(args, 'num_samples', 1)) > 1
            )
            if use_multisample:
                num_samples = len(self.pzo_seeds_samples)
                # Accumulate parameter gradient estimates across all samples, each divided by its own q
                grad_acc = {name: torch.zeros_like(param.data) for name, param in self.named_parameters_to_optim}
                for seed_i, project_value_i, q_i in self.pzo_seeds_samples:
                    torch.manual_seed(seed_i)
                    if self.perturb_type == 'LOZO':
                        for name, param in self.named_parameters_to_optim:
                            if param.data.ndim >= 2:
                                v = self.v[name]
                                u = self.Random_noise(size=(param.data.size(0), self.rank_r), device=param.data.device, dtype=param.data.dtype, type="Gaussian")
                                grad_acc[name] += u @ v.t() * project_value_i / q_i
                            else:
                                z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype, type="Gaussian")
                                grad_acc[name] += z.data * project_value_i / q_i
                    else:
                        for name, param in self.named_parameters_to_optim:
                            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype, type=self.perturb_type)
                            grad_acc[name] += z.data * project_value_i 

                for name, param in self.named_parameters_to_optim:
                    g = grad_acc[name] / num_samples / self.q
                    if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                        param.data -= lr * (g + args.weight_decay * param.data)
                    else:
                        param.data -= lr * g

                self.lr_scheduler.step()
                return

            # ---- Single-sample path (original logic) ----
            Hessian_smooth = args.hessian_smooth
            project_value = self.delta_o_dot_grad
            hess_value = self.q
            random_seed = self.random_seed

            for name, param in self.named_parameters_to_optim:
                self.Hessian_matrix[name] = (1 - Hessian_smooth) * self.Hessian_matrix[name]

            torch.manual_seed(random_seed)
            if self.perturb_type == 'LOZO':
                for name, param in self.named_parameters_to_optim:
                    self.Hessian_matrix[name] += rho * Hessian_smooth * hess_value
                    denom = self.Hessian_matrix[name]
                    if param.data.ndim >= 2:
                        v = self.v[name]
                        u = self.Random_noise(size=(param.data.size(0), self.rank_r), device=param.data.device, dtype=param.data.dtype, type="Gaussian")
                        if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                            param.data = param.data - lr * ((u @ v.t() * project_value / denom) + args.weight_decay * param.data)
                        else:
                            param.data = param.data - lr * (u @ v.t() * project_value / denom)
                    else:
                        z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype, type="Gaussian")
                        if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                            param.data = param.data - lr * ((z.data * project_value / denom) + args.weight_decay * param.data)
                        else:
                            param.data = param.data - lr * (z.data * project_value / denom)
            else:
                for name, param in self.named_parameters_to_optim:
                    z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype, type=self.perturb_type)
                    if self.hmezo_l:
                        self.Hessian_matrix[name] += rho * Hessian_smooth * hess_value
                    else:
                        self.Hessian_matrix[name] += rho * Hessian_smooth * hess_value * (z.data ** 2)
                    denom = self.Hessian_matrix[name]
                    if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                        param.data = param.data - lr * ((z.data * project_value / denom) + args.weight_decay * param.data)
                    else:
                        param.data = param.data - lr * (z.data * project_value / denom)

        self.lr_scheduler.step()
    ############## Misc overload functions ##############
    def LOZO_perturb_parameters(self,random_seed,scaling_factor=1):
        args = self.args
        step = self.step
        step_interval = self.step_interval
        rank_r = self.rank_r
        torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
        for name, param in self.named_parameters_to_optim:
            if param.data.ndim >= 2:
                if step % step_interval == 0:
                    v = self.Random_noise(size=(param.data.size(1),rank_r),device=param.data.device,dtype=param.data.dtype,type="Gaussian")
                    self.v[name] = v
                else:
                    v = self.v[name]
                u = self.Random_noise(size=(param.data.size(0),rank_r),device=param.data.device,dtype=param.data.dtype,type="Gaussian")
                param.data = param.data + scaling_factor * (u@v.t()) * self.args.zo_eps
            else:
                z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type="Gaussian")
                param.data = param.data + scaling_factor * z * self.args.zo_eps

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
    def _maybe_log_save_evaluate(self, tr_loss, model, trial, epoch, ignore_keys_for_eval,hessian_inform=None):

            if self.state.global_step%10==0: 
                logs: Dict[str, float] = {}
                tr_loss_scalar = self._nested_gather(tr_loss).mean().item()
                tr_loss -= tr_loss
                logs["train_loss"] = round(tr_loss_scalar / (10), 4)
                logs["learning_rate"] = self._get_learning_rate()
                if hessian_inform:
                    logs["hessian_matrix"] = hessian_inform["hessian_matrix"]
                    logs["q"] = hessian_inform["q"]
                    logs["zHz"] = hessian_inform["zHz"]
                    logs["zHz_jvp"] = hessian_inform["zHz_jvp"]
                    logs["zhz_method"] = hessian_inform["zhz_method"]
                self._total_loss_scalar += tr_loss_scalar
                self._globalstep_last_logged = self.state.global_step
                self.store_flos()
                self.log(logs)

            metrics = None
            if self.state.global_step%self.args.save_steps==0:

                # Evaluation needs a normal forward returning CausalLMOutputWithPast (scalar loss),
                # not the H-MeZO forward that returns the (loss, hidden, grad) tuple. Swap to the
                # standard wrapper for eval, then restore the H-MeZO forward.
                _hmezo_forward = self.model.forward
                self.model.forward = forward_wrap_with_option_len.__get__(self.model, type(self.model))
                metrics = self.evaluate(ignore_keys=ignore_keys_for_eval)
                self.model.forward = _hmezo_forward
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

    def compute_zhz(self, model, inputs, random_seed, method="none", loss0=None, loss_plus=None):
        method = (method or "none").lower()
        if method == "hvp":
            return self.Hessian_mode(model, inputs, random_seed)
        if method in ("central_diff", "center_diff", "central"):
            return self._compute_zhz_central_diff(
                model,
                inputs,
                random_seed,
                eps=self.zhz_center_diff_eps,
                loss0=loss0,
                loss_plus=loss_plus,
            )
        return None

    def _perturb_parameters_with_eps(self, random_seed, scaling_factor=1.0, eps=None):
        if eps is None:
            eps = self.args.zo_eps
        base_eps = self.args.zo_eps
        scaled = scaling_factor if base_eps == 0 else scaling_factor * (eps / base_eps)
        if self.perturb_type == "LOZO":
            self.LOZO_perturb_parameters(random_seed, scaled)
        else:
            self.pzo_perturb_parameters(random_seed, scaled)

    def _compute_zhz_central_diff(self, model, inputs, random_seed, eps, loss0=None, loss_plus=None):
        if eps is None or eps <= 0:
            eps = self.args.zo_eps

        # Reuse already computed f and f_plus whenever available.
        if loss0 is None:
            inputs_local = copy.deepcopy(inputs)
            loss0, _, _ = self.pzo_forward(model, inputs_local, need_grad=False)
        if loss_plus is None:
            self._perturb_parameters_with_eps(random_seed, scaling_factor=1.0, eps=eps)
            loss_plus, _, _ = self.pzo_forward(model, inputs, need_grad=False)
            self._perturb_parameters_with_eps(random_seed, scaling_factor=-1.0, eps=eps)

        # Parameters are currently at theta; move to theta-eps to get f_minus, then recover to theta.
        self._perturb_parameters_with_eps(random_seed, scaling_factor=-1.0, eps=eps)
        loss_minus, _, _ = self.pzo_forward(model, inputs, need_grad=False)
        self._perturb_parameters_with_eps(random_seed, scaling_factor=1.0, eps=eps)

        zhz = (loss_plus + loss_minus - 2.0 * loss0) / (eps ** 2)
        return zhz.item()

    def compute_zhz_from_hidden_jvp(self, h, grad_h, u):
        """
        Compute u^T * Hessian_g(h) * u where u = J_h(theta) z.
        Here `h` is last_hidden_state, `grad_h` is d(loss_outer)/d(h), and `u` is J_h z.
        """
        gu = (grad_h * u).sum()
        hvp_h = torch.autograd.grad(gu, h, retain_graph=False, create_graph=False)[0]
        zTGz = (hvp_h * u).sum()
        return zTGz.detach().item()

    def compute_hidden_param_jvp(self, model, inputs, random_seed):
        """
        Compute J_h(theta) v, where h is last_hidden_state and v is the perturbation
        vector sampled with `random_seed` (same shape as trainable params).
        """
        inputs_local = self._prepare_inputs(copy.deepcopy(inputs))
        param_names = [name for name, _ in self.named_parameters_to_optim]
        primals = tuple(param for _, param in self.named_parameters_to_optim)

        torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
        tangents = []
        perturb_mode = str(self.perturb_type).strip().lower()
        if perturb_mode == "coordinate":
            if len(self.named_parameters_to_optim) == 0:
                raise ValueError("No trainable parameters found for coordinate JVP direction.")
            param_idx = int(torch.randint(0, len(self.named_parameters_to_optim), (1,)).item())
            _, chosen_param = self.named_parameters_to_optim[param_idx]
            coord_idx = int(torch.randint(0, chosen_param.data.numel(), (1,)).item())
            for idx, (_, param) in enumerate(self.named_parameters_to_optim):
                v = torch.zeros_like(param.data)
                if idx == param_idx:
                    v.view(-1)[coord_idx] = 1.0
                v.requires_grad_(False)
                tangents.append(v)
        else:
            for _, param in self.named_parameters_to_optim:
                v = self.Random_noise(
                    size=param.data.size(),
                    device=param.data.device,
                    dtype=param.data.dtype,
                    type=self.perturb_type,
                )
                v.requires_grad_(False)
                tangents.append(v)
        tangents = tuple(tangents)

        # Do not use wrapped pzo forward here, since it contains no_grad/detach
        # and can break the dependency from params -> o.
        base_forward = model.forward
        model.forward = model.original_forward
        forward_kwargs = dict(inputs_local)
        forward_kwargs.pop("labels", None)
        forward_kwargs.pop("option_len", None)
        forward_kwargs.pop("num_options", None)
        forward_kwargs["output_hidden_states"] = True

        def pzo_o_fn(*params_tuple):
            param_dict = {name: p for name, p in zip(param_names, params_tuple)}
            outputs = functional_call(
                model,
                param_dict,
                args=(),
                kwargs=forward_kwargs,
            )
            o = outputs.hidden_states
            if isinstance(o, (tuple, list)):
                o = o[-1]
            return o

        try:
            _, u = torch.autograd.functional.jvp(
                pzo_o_fn,
                primals,
                tangents,
                create_graph=False,
                strict=False,
            )
        finally:
            model.forward = base_forward
        return u.detach()