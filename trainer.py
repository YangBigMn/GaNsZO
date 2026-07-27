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
from utils import forward_wrap_with_option_len, forward_wrap_with_option_len_pzo, build_transformer_perturb_graph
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
from functools import partial
from torch.func import functional_call, jvp


from tqdm.auto import tqdm
from transformers import Trainer
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV

# Integrations must be imported before ML frameworks:
from transformers.integrations import (  # isort: split
    #default_hp_search_backend,
    get_reporting_integration_callbacks,
    hp_params,
    #is_fairscale_available,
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


# ---- Muon 辅助函数（用于 GraphSubspace 低维梯度正交化） ----
def zeropower_via_newtonschulz5(G):
    """Newton-Schulz 迭代正交化，用于 Muon 优化器"""
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G
    if G.size(-2) > G.size(-1):
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(5):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


def zeropower_via_svd(G):
    """SVD 正交化，适用于 half-precision"""
    assert G.ndim >= 2
    transpose_needed = G.size(-2) > G.size(-1)
    if transpose_needed:
        G = G.mT
    orig_dtype = G.dtype
    if G.dtype in (torch.float16, torch.bfloat16):
        U, S, Vh = torch.linalg.svd(G.float(), full_matrices=False)
        X = (U @ Vh).to(orig_dtype)
    else:
        U, S, Vh = torch.linalg.svd(G, full_matrices=False)
        X = U @ Vh
    if transpose_needed:
        X = X.mT
    return X


class OurTrainer(Trainer):
    from transformers.trainer_pt_utils import _get_learning_rate, log_metrics, metrics_format, save_metrics, save_state
    '''
    @staticmethod
    def get_optimizer_cls_and_kwargs(args, model=None):
        """非 ZO（一阶反传）训练使用 SGD；MeZO 相关 trainer 仍走默认优化器（如 AdamW）。"""
        from copy import copy

        if getattr(args, "trainer", None) not in ("zo", "zosvrg", "zofg"):
            args = copy(args)
            args.optim = OptimizerNames.SGD
        return Trainer.get_optimizer_cls_and_kwargs(args, model)
    '''
    
    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        """
        We overload the original training loop to add linear probing and MeZO. Search key word "MeZO added"
        for those updates.
        """
        self._train_batch_size = batch_size
        self.best_eval_loss = 100.0
        self.do_grad_scaling = False
        # Data loader and number of training steps
        train_dataloader = self.get_train_dataloader()

        # MeZO added: Linear probing
        if self.args.linear_probing:

            def _get_token_prediction_layer(model):
                if model.config.model_type == "opt":
                    return model.lm_head
                else:
                    raise NotImplementedError(model.config.model_type)

            def _extract_features(model, *args, **kwargs):
                """some magic for getting features pre last layer"""
                features = {}
                def __hook(model_, input_, output_):
                    features["features"] = input_[0].detach()

                _get_token_prediction_layer(model).register_forward_hook(__hook)
                model.forward(*args, **kwargs)
                return features["features"]

            logger.info("Linear probing")
            logger.info("Starting to get features for training dataset")
            targets = []
            features = []
            with torch.inference_mode():
                for step, inputs in enumerate(tqdm(train_dataloader)):
                    for k, v in inputs.items():
                        if isinstance(v, torch.Tensor):
                            inputs[k] = v.to(self.model.device)
                        
                    feature = _extract_features(self.model, **inputs)
                    target = inputs["labels"]

                    # Shift the target (bc it's autoregressive LM) and add the corresponding part
                    assert not self.args.train_as_classification and self.args.only_train_option
                    feature, target = feature[:, :-1], target[:, 1:]
                    for _i, _len in enumerate(inputs["option_len"]):
                        features.append(feature[_i, -_len:])
                        targets.append(target[_i, -_len:])

            logger.info("Finished getting features for training dataset")

            features = torch.cat(features, dim=0).cpu().numpy()
            targets = torch.cat(targets, dim=0).cpu().numpy()
            # Whether to use bias
            if self.model.config.model_type in ["opt", "gpt2"]:
                use_bias = False
            else:
                raise NotImplementedError
            # Set early stopping
            tol = 0.01 if self.args.lp_early_stopping else 1e-4 # 1e-4 is scipy default
            max_iter = 1000 if self.args.lp_early_stopping else 5000

            logger.info("Fitting logistic regression...")
            reg = LogisticRegressionCV(max_iter=max_iter, fit_intercept=use_bias, multi_class="multinomial", random_state=0, tol=tol, n_jobs=-1).fit(features, targets)
            logger.info("Done")

            logger.info("Assigning weights to model")
            decoder = _get_token_prediction_layer(self.model)
            coef_torch = torch.tensor(reg.coef_, device=decoder.weight.device, dtype=decoder.weight.dtype)
            if use_bias:
                bias_torch = torch.tensor(reg.intercept_, device=decoder.weight.device, dtype=decoder.weight.dtype)
            if coef_torch.shape[0] == 1: # The regressor only detects two classes
                assert len(reg.classes_) == 2
                coef_torch = torch.cat([-coef_torch / 2, coef_torch / 2], dim=0)
                if use_bias:
                    bias_torch = torch.cat([-bias_torch / 2, bias_torch / 2], dim=0)

            for _i, token_id in enumerate(reg.classes_):
                decoder.weight.data[token_id] = coef_torch[_i]
                if use_bias:
                    decoder.bias.data[token_id] = bias_torch[_i]

            return None

        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number of training steps per epoch: num_update_steps_per_epoch
        # total number of training steps to execute: max_steps
        total_train_batch_size = args.train_batch_size * args.gradient_accumulation_steps * args.world_size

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

        delay_optimizer_creation = False#(
        #    self.sharded_ddp is not None
        #    and self.sharded_ddp != ShardedDDPOption.SIMPLE
        #    or is_sagemaker_mp_enabled()
        #    or self.fsdp is not None
        #)
        #if args.deepspeed:
        #    deepspeed_engine, optimizer, lr_scheduler = deepspeed_init(
        #        self, num_training_steps=max_steps, resume_from_checkpoint=resume_from_checkpoint
        #    )
        #    self.model = deepspeed_engine.module
        #    self.model_wrapped = deepspeed_engine
        #    self.deepspeed = deepspeed_engine
        #    self.optimizer = optimizer
        #    self.lr_scheduler = lr_scheduler
        #elif not delay_optimizer_creation:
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
     
        if args.trainer == "zosvrg":
            self.theta_bar = None
            self.eta1 = 5e-5
            self.eta2 = 1e-6
            self.inner_steps = 0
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
        self.training_start_time = time.time()
        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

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

        if args.perturb_type == 'LOZO':
            self.step_interval = args.step_interval
            self.rank_r = args.rank_r
        if args.perturb_type == 'GraphSubspace':
            self.step_interval = args.step_interval
            self.rank_r = args.rank_r
        self.projected_grad = None
        self.pred_seed = None
        self.pred_proj = None
        self.lr_min = 1e-7
        self.lr_max = 1e-4

        self.Graph = True if args.graph == "True" else False
        for epoch in range(epochs_trained, num_train_epochs):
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
            if args.trainer == "zosvrg":
                step_for_update = np.random.randint(0,steps_in_epoch)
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
                if args.trainer == "zo":
                    tr_loss_step = self.zo_step(model, inputs)
                elif args.trainer == "zosvrg":
                    #if (self.state.global_step % (steps_in_epoch + 1)) == 0 and self.state.global_step > 0:
                    if (epoch - epochs_trained) % 2 == 1:
                        if step == step_for_update:
                            tr_loss_step = self.zosvrg_step(model,inputs)
                        else:
                            tr_loss_step = torch.tensor(0.0)
                    else:
                        tr_loss_step = self.zosvrg_theta_step(model,inputs)
                elif args.trainer == "zofg":
                    tr_loss_step = self.forward_grad_step(model,inputs)
                else:
                    if (
                        ((step + 1) % args.gradient_accumulation_steps != 0)
                        and args.local_rank != -1
                        and args._no_sync_in_gradient_accumulation
                    ):
                        # Avoid unnecessary DDP synchronization since there will be no backward pass on this example.
                        with model.no_sync():
                            tr_loss_step = self.training_step(model, inputs)
                    else:
                        tr_loss_step = self.training_step(model, inputs)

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
                    if args.trainer == "zo":
                        self.zo_update(model)
                    elif args.trainer == "zosvrg":
                        #if (self.state.global_step % (steps_in_epoch + 1)) == steps_in_epoch:
                        if (epoch - epochs_trained) % 2 == 1 and step == step_for_update:
                            self.zosvrg_update(model)
                        #elif (self.state.global_step % (steps_in_epoch + 1)) == 0 and self.state.global_step > 0:
                    elif args.trainer == "zofg":
                        self.forward_grad_update(model)
                    else:
                        # Gradient clipping
                        if args.max_grad_norm is not None and args.max_grad_norm > 0 and not self.deepspeed:
                            # deepspeed does its own clipping

                            if self.do_grad_scaling:
                                # Reduce gradients first for XLA
                                if is_torch_tpu_available():
                                    gradients = xm._fetch_gradients(self.optimizer)
                                    xm.all_reduce("sum", gradients, scale=1.0 / xm.xrt_world_size())
                                # AMP: gradients need unscaling
                                self.scaler.unscale_(self.optimizer)

                            if is_sagemaker_mp_enabled() and args.fp16:
                                self.optimizer.clip_master_grads(args.max_grad_norm)
                            elif hasattr(self.optimizer, "clip_grad_norm"):
                                # Some optimizers (like the sharded optimizer) have a specific way to do gradient clipping
                                self.optimizer.clip_grad_norm(args.max_grad_norm)
                            elif hasattr(model, "clip_grad_norm_"):
                                # Some models (like FullyShardedDDP) have a specific way to do gradient clipping
                                model.clip_grad_norm_(args.max_grad_norm)
                            else:
                                # Revert to normal clipping otherwise, handling Apex or full precision
                                nn.utils.clip_grad_norm_(
                                    amp.master_params(self.optimizer) if self.use_apex else model.parameters(),
                                    args.max_grad_norm,
                                )

                        # Optimizer step
                        optimizer_was_run = True
                        if self.deepspeed:
                            pass  # called outside the loop
                        elif is_torch_tpu_available():
                            if self.do_grad_scaling:
                                self.scaler.step(self.optimizer)
                                self.scaler.update()
                            else:
                                xm.optimizer_step(self.optimizer)
                        elif self.do_grad_scaling:
                            scale_before = self.scaler.get_scale()
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            scale_after = self.scaler.get_scale()
                            optimizer_was_run = scale_before <= scale_after
                        else:
                            self.optimizer.step()

                        if optimizer_was_run and not self.deepspeed:
                            self.lr_scheduler.step()
                        model.zero_grad()

                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch
                    self.control = self.callback_handler.on_step_end(args, self.state, self.control)

                    
                    #if self.state.global_step == 100:
                    #    training_end_time = time.time()
                    #    wall_clock_time = (training_end_time - self.training_start_time) / 100
                    #    logger.info(f"\n前100步训练完成！")
                    #    logger.info(f"Wall clock time: {wall_clock_time:.2f} 秒 ({wall_clock_time/60:.2f} 分钟)")
                    #    self.control.should_training_stop = True
                    #    sys.exit()
                    

                    self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)
                else:
                    self.control = self.callback_handler.on_substep_end(args, self.state, self.control)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break
            if args.trainer == "zosvrg" and (epoch - epochs_trained) % 2 == 0:
                self.zosvrg_theta_update(model)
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
        if args.load_best_model_at_end and self.state.best_model_checkpoint is not None:
            # Wait for everyone to get here so we are sur the model has been saved by process 0.
            if is_torch_tpu_available():
                xm.rendezvous("load_best_model_at_end")
            elif args.local_rank != -1:
                print(args.local_rank)
                #dist.barrier()
            elif is_sagemaker_mp_enabled():
                smp.barrier()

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

        self.control = self.callback_handler.on_train_end(args, self.state, self.control)

        return TrainOutput(self.state.global_step, train_loss, metrics)


    ############## MeZO ##############

    def _flatten_noise(self, seed):
        flatten_noise = []
        torch.manual_seed(seed)
        for name,param in self.named_parameters_to_optim:
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type='Gaussian')
            flatten_noise.append(z.data.view(-1))
        z = torch.cat(flatten_noise)
        return z / z.norm()
    
    def BB_stepsize(self,mode='bb1'):
        if self.pred_seed is None or self.pred_proj is None:
            self.pred_seed = self.zo_random_seed
            self.pred_proj = self.projected_grad
            self.pred_lr = self._get_learning_rate()
            return self.pred_lr
        else:
            z_pred = self._flatten_noise(self.pred_seed)
        z_cur = self._flatten_noise(self.zo_random_seed)
        if mode == 'bb1':
            denom = (self.pred_proj ** 2) * (z_pred.norm() ** 2) - self.pred_proj * self.projected_grad * torch.dot(z_pred,z_cur)
            mol = self.pred_proj ** 2 * z_pred.norm() ** 2
            
        else:
            denom = torch.norm(self.pred_proj * z_pred - self.projected_grad * z_cur) ** 2
            mol = (self.pred_proj ** 2) * (z_pred.norm() ** 2) - self.pred_proj * self.projected_grad * torch.dot(z_pred,z_cur)
        bb_lr = (self.pred_lr * mol / (denom)).item()  
        print(f"pred_proj: {self.pred_proj}, projected_grad:{self.projected_grad},mol:{mol},denom:{denom},dot:{torch.dot(z_pred,z_cur).item()},lr: {bb_lr}")
        self.pred_seed = self.zo_random_seed
        self.pred_proj = self.projected_grad
        self.pred_lr = max(self.lr_min,min(self.lr_max,bb_lr))
        return max(self.lr_min,min(self.lr_max,bb_lr))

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
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type=self.args.perturb_type)
            param.data = param.data + scaling_factor * z * self.args.zo_eps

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
            
            # For RoBERTa models, filter out parameters that RoBERTa doesn't need
            is_roberta = hasattr(model, 'roberta') and hasattr(model, 'classifier')
            if is_roberta:
                inputs = {k: v for k, v in inputs.items() 
                         if k not in ['option_len', 'num_options']}
            
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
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
            # 显式构造 attention_mask，并传入 pad_token_id。
            # Llama3.1 的 model.config.pad_token_id == eos_token_id (198)，
            # generate() 无法从 pad==eos 推断 attention_mask，
            # 在 H20（MXCSR FP 异常未屏蔽）上会触发 SIGFPE。
            attention_mask = torch.ones_like(inputs["input_ids"])
            pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None \
                else self.tokenizer.eos_token_id
            outputs = self.model.generate(
                inputs["input_ids"],
                attention_mask=attention_mask,
                pad_token_id=pad_token_id,
                do_sample=args.sampling, temperature=args.temperature,
                num_beams=args.num_beams, top_p=args.top_p, top_k=args.top_k,
                max_new_tokens=min(args.max_new_tokens, args.max_length - inputs["input_ids"].size(1)),
                num_return_sequences=1,
                eos_token_id=[self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1], self.tokenizer.eos_token_id],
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
        if hasattr(self, "step"):
            self.step += 1
        else:
            self.step = 0
            self.v = {}
            # 重置 GraphSubspace P 矩阵缓存（epoch 重置时）
            if self.args.perturb_type == 'GraphSubspace':
                if hasattr(self, "group_P"):
                    del self.group_P
                if hasattr(self, "private_P"):
                    del self.private_P
            # --- TEMP TIMING ---
            if getattr(self.args, "enable_timing", False):
                self._timing_steps   = 0
                self._timing_zo_step = 0.0
                self._timing_zo_upd  = 0.0
            # --- END TEMP TIMING ---
        # What parameters to optimize
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))

        # Sample the random seed for sampling z
        self.zo_random_seed = np.random.randint(1000000000)

        # --- TEMP TIMING ---
        _do_time = (getattr(self.args, "enable_timing", False)
                    and getattr(self, "_timing_steps", 0) < 100)
        if _do_time:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            _t_step = time.time()
        # --- END TEMP TIMING ---

        # Multi-sample single-sided perturbation
        use_multisample = (
            str(getattr(args, 'multiple_sample', 'False')).lower() == 'true'
            and int(getattr(args, 'num_samples', 1)) > 1
        )

        if use_multisample:
            num_samples = int(args.num_samples)
            base_seed = self.zo_random_seed

            # Compute base loss f(θ) once (no perturbation)
            loss_base = self.zo_forward(model, inputs)

            self.zo_seeds_grads = []
            for i in range(num_samples):
                seed_i = base_seed + i
                # Perturb +ε
                if self.args.perturb_type == 'LOZO':
                    self.LOZO_perturb_parameters(random_seed=seed_i, scaling_factor=1)
                elif self.args.perturb_type == 'GraphSubspace':
                    self.gzo_perturb_parameters(random_seed=seed_i, scaling_factor=1)
                elif self.Graph:
                    self.pzo_perturb_parameters_graph(random_seed=seed_i, scaling_factor=1)
                else:
                    self.zo_perturb_parameters(random_seed=seed_i, scaling_factor=1)
                loss_p = self.zo_forward(model, inputs)
                grad_scalar = (loss_p - loss_base) / self.args.zo_eps
                # Restore θ
                if self.args.perturb_type == 'LOZO':
                    self.LOZO_perturb_parameters(random_seed=seed_i, scaling_factor=-1)
                elif self.args.perturb_type == 'GraphSubspace':
                    self.gzo_perturb_parameters(random_seed=seed_i, scaling_factor=-1)
                elif self.Graph:
                    self.pzo_perturb_parameters_graph(random_seed=seed_i, scaling_factor=-1)
                else:
                    self.zo_perturb_parameters(random_seed=seed_i, scaling_factor=-1)
                self.zo_seeds_grads.append((seed_i, grad_scalar))

            # No gradient accumulation support
            assert self.args.gradient_accumulation_steps == 1
            # --- TEMP TIMING ---
            if _do_time:
                if torch.cuda.is_available(): torch.cuda.synchronize()
                self._timing_zo_step += time.time() - _t_step
                self._timing_steps   += 1
                if self._timing_steps == 100:
                    print(
                        f"\n[TIMING zo_step] First 100 steps total: {self._timing_zo_step:.4f}s\n",
                        flush=True,
                    )
            # --- END TEMP TIMING ---
            return loss_base
        else:
            # Original two-point perturbation
            # First function evaluation
            if self.args.perturb_type == 'LOZO':
                self.LOZO_perturb_parameters(random_seed=self.zo_random_seed,scaling_factor=1)
            elif self.args.perturb_type == 'GraphSubspace':
                self.gzo_perturb_parameters(random_seed=self.zo_random_seed, scaling_factor=1)
            elif self.Graph:
                self.pzo_perturb_parameters_graph(random_seed=self.zo_random_seed,scaling_factor=1)
            else:
                self.zo_perturb_parameters(scaling_factor=1)
            loss1 = self.zo_forward(model, inputs)
            # Second function evaluation
            if self.args.perturb_type == 'LOZO':
                self.LOZO_perturb_parameters(random_seed=self.zo_random_seed,scaling_factor=-2)
            elif self.args.perturb_type == 'GraphSubspace':
                self.gzo_perturb_parameters(random_seed=self.zo_random_seed, scaling_factor=-2)
            elif self.Graph:
                self.pzo_perturb_parameters_graph(random_seed=self.zo_random_seed,scaling_factor=-2)
            else:
                self.zo_perturb_parameters(scaling_factor=-2)
            loss2 = self.zo_forward(model, inputs)

            self.projected_grad = ((loss1 - loss2) / (2 * self.args.zo_eps)).item()
            # No gradient accumulation support
            assert self.args.gradient_accumulation_steps == 1
            # Reset model back to its parameters at start of step
            if self.args.perturb_type == 'LOZO':
                self.LOZO_perturb_parameters(random_seed=self.zo_random_seed,scaling_factor=1)
            elif self.args.perturb_type == 'GraphSubspace':
                self.gzo_perturb_parameters(random_seed=self.zo_random_seed, scaling_factor=1)
            elif self.Graph:
                self.pzo_perturb_parameters_graph(random_seed=self.zo_random_seed,scaling_factor=1)
            else:
                self.zo_perturb_parameters(scaling_factor=1)
            # --- TEMP TIMING ---
            if _do_time:
                if torch.cuda.is_available(): torch.cuda.synchronize()
                self._timing_zo_step += time.time() - _t_step
                self._timing_steps   += 1
                if self._timing_steps == 100:
                    print(
                        f"\n[TIMING zo_step] First 100 steps total: {self._timing_zo_step:.4f}s\n",
                        flush=True,
                    )
            # --- END TEMP TIMING ---
            return loss1

    def _muon_ortho(self, G):
        """
        对梯度矩阵 G ∈ R^{m×n} 做 Muon 正交化。
        仅在 args.zo_optimizer == 'muon' 或 'muon_svd' 时生效；
        G 必须是 2D 且两个维度均 > 1，否则直接返回原张量。
        """
        if G.ndim < 2 or G.shape[0] <= 1 or G.shape[1] <= 1:
            return G
        opt_type = getattr(self.args, "zo_optimizer", "sgd").lower()
        if opt_type == "muon":
            try:
                return zeropower_via_newtonschulz5(G)
            except Exception:
                return G
        elif opt_type == "muon_svd":
            try:
                return zeropower_via_svd(G)
            except Exception:
                return G
        return G

    def zo_update(self, model):
        """
        Update the parameters with the estimated gradients.

        Muon 选项（args.zo_optimizer = 'muon' 或 'muon_svd'）：
        对每个 2D 参数的梯度矩阵 G 在写回之前先做正交化，
        使有效更新方向更接近 steepest-descent 流形。
        通过 self._muon_ortho(G) 统一调用，1D 参数不受影响。
        """
        args = self.args

        # --- TEMP TIMING ---
        _do_time_upd = (getattr(args, "enable_timing", False)
                        and getattr(self, "_timing_steps", 0) <= 100)
        if _do_time_upd:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            _t_upd = time.time()
        # --- END TEMP TIMING ---

        use_multisample = (
            str(getattr(args, 'multiple_sample', 'False')).lower() == 'true'
            and int(getattr(args, 'num_samples', 1)) > 1
        )

        if use_multisample:
            # Multi-sample single-sided: accumulate Σ g_s·z_s / S
            num_samples = len(self.zo_seeds_grads)
            lr = self._get_learning_rate()

            # Accumulate gradient contributions for each parameter
            grad_acc = {name: torch.zeros_like(param.data)
                        for name, param in self.named_parameters_to_optim}

            for seed_i, grad_scalar in self.zo_seeds_grads:
                if self.args.perturb_type == 'GraphSubspace':
                    # GraphSubspace accumulation handled separately below
                    pass
                elif self.args.perturb_type == 'LOZO':
                    torch.manual_seed(seed_i)
                    for name, param in self.named_parameters_to_optim:
                        if param.data.ndim >= 2:
                            v = self.v[name]
                            u = self.Random_noise(size=(param.data.size(0), self.rank_r),
                                                  device=param.data.device, dtype=param.data.dtype,
                                                  type='Gaussian')
                            grad_acc[name].add_(u @ v.t() * grad_scalar)
                        else:
                            z = self.Random_noise(size=param.data.size(),
                                                  device=param.data.device, dtype=param.data.dtype,
                                                  type='Gaussian')
                            grad_acc[name].add_(z * grad_scalar)
                elif self.Graph:
                    group_seeds = self.build_group_seeds(seed_i)
                    for name, param in self.named_parameters_to_optim:
                        z = self.build_param_graph_noise(name, param, group_seeds)
                        grad_acc[name].add_(z * grad_scalar)
                else:
                    torch.manual_seed(seed_i)
                    for name, param in self.named_parameters_to_optim:
                        z = self.Random_noise(size=param.data.size(),
                                              device=param.data.device, dtype=param.data.dtype,
                                              type=self.args.perturb_type)
                        grad_acc[name].add_(z * grad_scalar)

            if self.args.perturb_type == 'GraphSubspace':
                # Fall back to per-sample gzo_update_step calls
                for seed_i, grad_scalar in self.zo_seeds_grads:
                    # Temporarily set projected_grad for gzo_update_step
                    _saved = self.projected_grad if hasattr(self, 'projected_grad') else None
                    self.projected_grad = grad_scalar / num_samples
                    self.gzo_update_step(seed_i, self.projected_grad, args)
                    if _saved is not None:
                        self.projected_grad = _saved
            else:
                # Apply averaged gradient update (with optional Muon orthogonalization)
                for name, param in self.named_parameters_to_optim:
                    G = grad_acc[name] / num_samples
                    G = self._muon_ortho(G)   # no-op for 1D / when zo_optimizer == 'sgd'
                    if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                        param.data = param.data - lr * (G + args.weight_decay * param.data)
                    else:
                        param.data = param.data - lr * G

        else:
            # Original single-pair update
            torch.manual_seed(self.zo_random_seed)
            seed, project_grad = self.zo_random_seed, self.projected_grad
            if self.args.perturb_type == 'GraphSubspace':
                self.gzo_update_step(seed, project_grad, args)
            else:
                if not self.Graph:
                    torch.manual_seed(seed)
                else:
                    group_seeds = self.build_group_seeds(self.zo_random_seed)
                for name,param in self.named_parameters_to_optim:
                    if self.args.perturb_type == 'LOZO':
                        if param.data.ndim >= 2:
                            v = self.v[name]
                            u = self.Random_noise(size=(param.data.size(0),self.rank_r),device=param.data.device,dtype=param.data.dtype,type='Gaussian')
                            G = u @ v.t() * project_grad
                            G = self._muon_ortho(G)
                            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                                param.data = param.data - self._get_learning_rate() * (G + args.weight_decay * param.data)
                            else:
                                param.data = param.data - self._get_learning_rate() * G
                        else:
                            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type='Gaussian')
                            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                                param.data = param.data - self._get_learning_rate() * (project_grad * z + args.weight_decay * param.data)
                            else:
                                param.data = param.data - self._get_learning_rate() * (project_grad * z)
                    elif self.Graph:
                        z = self.build_param_graph_noise(name, param, group_seeds)
                        G = project_grad * z
                        G = self._muon_ortho(G)
                        if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                            param.data = param.data - self._get_learning_rate() * (G + args.weight_decay * param.data)
                        else:
                            param.data = param.data - self._get_learning_rate() * G
                    else:
                        z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type=self.args.perturb_type)
                        G = project_grad * z
                        G = self._muon_ortho(G)
                        if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                            param.data = param.data - self._get_learning_rate() * (G + args.weight_decay * param.data)
                        else:
                            param.data = param.data - self._get_learning_rate() * G

        # --- TEMP TIMING ---
        if _do_time_upd and getattr(self, "_timing_steps", 0) > 0:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            self._timing_zo_upd += time.time() - _t_upd
            if self._timing_steps == 100:
                print(
                    f"\n[TIMING zo_update] First 100 steps total: {(self._timing_zo_upd + self._timing_zo_step):.4f}s\n",
                    flush=True,
                )
                sys.exit()
        # --- END TEMP TIMING ---
        self.lr_scheduler.step()

    def Random_noise(self,size,device,dtype,type='Gaussian'):
        import math
        def binary_sample( size, dtype,device,p=(5-math.sqrt(5)) / 10, a=(1 + math.sqrt(5)) / 2, b=(1 - math.sqrt(5)) / 2):
            """
            generate a tensor, element-wise has prob. p as (a) and has prob. (1-p) as (b) 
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
    def zosvrg_perturb_parameters(self,random_seed=None,scaling_factor=1):
        torch.manual_seed(random_seed if random_seed is not None else self.theta_seed)
        
        for name, param in self.named_parameters_to_optim:
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type='Gaussian')
            param.data = param.data + scaling_factor * z * self.args.zo_eps
    def zosvrg_theta_step(self,model,inputs):
        if self.inner_steps == 0:
            self.theta_bar = {}
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.theta_bar[name] = param.data.clone()

            # Sample the random seed for sampling z
            self.theta_seed = np.random.randint(1000000000)
            self.loss_theta = 0.0
            self.inner_steps = 1
        else:
            self.inner_steps += 1
        # What parameters to optimize 
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))

        # First function evaluation
        self.zosvrg_perturb_parameters(scaling_factor=1)
        loss1 = self.zo_forward(model, inputs)

        # Second function evaluation
        self.zosvrg_perturb_parameters(scaling_factor=-2)
        loss2 = self.zo_forward(model, inputs)

        self.loss_theta += ((loss1 - loss2) / (2 * self.args.zo_eps)).item()
        # No gradient accumulation support
        assert self.args.gradient_accumulation_steps == 1
        # Reset model back to its parameters at start of step
        self.zosvrg_perturb_parameters(scaling_factor=1)
        
        return loss1
    def zosvrg_theta_update(self,model):
        args = self.args
        # Reset the random seed for sampling zs
        torch.manual_seed(self.theta_seed)     
        self.theta_projected_grad = self.loss_theta / self.inner_steps
        self.inner_steps = 0
        for name, param in self.named_parameters_to_optim:
            # Resample z
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type='Gaussian')
            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                param.data = param.data - self.eta1 * (self.theta_projected_grad * z + args.weight_decay * param.data)
            else:
                param.data = param.data - self.eta1 * (self.theta_projected_grad * z)
        self.lr_scheduler.step()
    def zosvrg_step(self,model,inputs):
        # What parameters to optimize 
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))

        # Sample the random seed for sampling z
        self.random_seed1 = np.random.randint(1000000000)
        self.random_seed2 = np.random.randint(1000000000)
        original_parameters = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                original_parameters[name] = param.data.clone()
        for name, param in self.named_parameters_to_optim:
            param.data.copy_(self.theta_bar[name])
        # First function evaluation
        self.zosvrg_perturb_parameters(random_seed=self.random_seed1,scaling_factor=1)
        loss1 = self.zo_forward(model, inputs)

        # Second function evaluation
        self.zosvrg_perturb_parameters(random_seed=self.random_seed1,scaling_factor=-2)
        loss2 = self.zo_forward(model, inputs)

        self.projected_grad1 = ((loss1 - loss2) / (2 * self.args.zo_eps)).item()
        self.zosvrg_perturb_parameters(random_seed=self.random_seed1,scaling_factor=1)
        for name,param in self.named_parameters_to_optim:
            param.data.copy_(original_parameters[name])
        self.zosvrg_perturb_parameters(random_seed=self.random_seed2,scaling_factor=1)
        loss1 = self.zo_forward(model, inputs)

        # Second function evaluation
        self.zosvrg_perturb_parameters(random_seed=self.random_seed2,scaling_factor=-2)
        loss2 = self.zo_forward(model, inputs)

        self.projected_grad2 = ((loss1 - loss2) / (2 * self.args.zo_eps)).item()
        self.zosvrg_perturb_parameters(random_seed=self.random_seed2,scaling_factor=1)
        # No gradient accumulation support
        assert self.args.gradient_accumulation_steps == 1
        # Reset model back to its parameters at start of step
        #self.zo_perturb_parameters(scaling_factor=1)
        
        return loss1
    def zosvrg_update(self, model):
        """
        Update the parameters with the estimated gradients.
        """
        args = self.args
        # Reset the random seed for sampling zs
        torch.manual_seed(self.random_seed1)     
        
        for name, param in self.named_parameters_to_optim:
            # Resample z
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type='Gaussian')
            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                param.data = param.data + self.eta2 * (self.projected_grad1 * z + args.weight_decay * param.data)
            else:
                param.data = param.data + self.eta2 * (self.projected_grad1 * z)
        
        torch.manual_seed(self.random_seed2)
        for name, param in self.named_parameters_to_optim:
            # Resample z
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type='Gaussian')
            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                param.data = param.data - self.eta2 * (self.projected_grad2 * z + args.weight_decay * param.data)
            else:
                param.data = param.data - self.eta2 * (self.projected_grad2 * z)
        torch.manual_seed(self.theta_seed)
        for name, param in self.named_parameters_to_optim:
            # Resample z
            z = self.Random_noise(size=param.data.size(), device=param.data.device, dtype=param.data.dtype,type='Gaussian')
            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                param.data = param.data - self.eta2 * (self.theta_projected_grad * z + args.weight_decay * param.data)
            else:
                param.data = param.data - self.eta2 * (self.theta_projected_grad * z)
        self.lr_scheduler.step()
    ####################### Forward Gradient #######################
    @staticmethod
    @torch.no_grad()
    def functional_call_loss(params, names, buffers, model, batch):
        params = {k: v for k, v in zip(names, params)}
        outputs = functional_call(model, (params, buffers), tuple(), kwargs=batch)
        return outputs

    def forward_grad_step(self, model, inputs):
        """
        Forward Gradient Method

        Paper: Gradients without Backpropagation
        https://arxiv.org/pdf/2202.08587.pdf
        """
        args = self.args
        # print(model.__dict__)
        # What parameters to optimize
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))
                param.grad = None
                # this is not memory efficient.
                # param.grad = torch.zeros_like(param.data)

        # Sample the random seed for sampling vs
        self.zo_random_seed = np.random.randint(1000000000)
        torch.manual_seed(self.zo_random_seed)

        loss = 0
        vs = [torch.randn_like(p) for _, p in self.named_parameters_to_optim]

        #assert args.q == 1, "q > 1"

        # fixme: this is a workaround for device map error when using jvp
        inputs = {
            k: v.to(device=model.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
        }
        #inputs = self._prepare_inputs(inputs)
        f = partial(
            self.functional_call_loss,
            names=[n for n, _ in self.named_parameters_to_optim], buffers=dict(model.named_buffers()),
            model=model, batch=inputs
        )
        # jvp profiling
        # torch.cuda.reset_peak_memory_stats()
        loss_, jvp_ = jvp(f, (list([p for _, p in self.named_parameters_to_optim]),), (vs,))
        # print(f"JVP peak memory usage: {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GB")

        # print(len(jvp_), jvp_[0], jvp_[1].shape, len(jvp_[2][0][0]))
        # for v, p in zip(vs, [p for _, p in self.named_parameters_to_optim]):
        #     p.grad += v * jvp_[0].to(p.device)
        jvp_ = jvp_[0]
        with torch.no_grad():
            for v, (n, p) in zip(vs, [(n, p) for n, p in self.named_parameters_to_optim]):
                # p.grad += v * jvp_[0].to(p.device)
                # p.grad.add_(v * jvp_[0].to(p.device))
                # grad = v * jvp_[0].to(p.device) / args.q

                if "bias" not in n and "layer_norm" not in n and "layernorm" not in n:
                    p.data.sub_(self._get_learning_rate() * (v * jvp_.to(p.device) + args.weight_decay * p.data))
                else:
                    p.data.sub_(self._get_learning_rate() * (v * jvp_.to(p.device)))
        loss += loss_[0].item()

        # for name, param in self.named_parameters_to_optim:
        #     param.grad = param.grad / args.q

        # for name, param in self.named_parameters_to_optim:
        #     if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
        #         param.data = param.data - self._get_learning_rate() * (param.grad + args.weight_decay * param.data)
        #     else:
        #         param.data = param.data - self._get_learning_rate() * (param.grad)

        return torch.tensor(loss)

    def forward_grad_update(self, model):
        """
        Update the parameters with the estimated gradients from forward_grad_step.
        """
        args = self.args
        # for name, param in self.named_parameters_to_optim:
        #     if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
        #         param.data = param.data - self._get_learning_rate() * (param.grad + args.weight_decay * param.data)
        #     else:
        #         param.data = param.data - self._get_learning_rate() * (param.grad)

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




    # 初始化 perturb graph
    def init_perturb_graph(self):
        self.param2groups, self.perturb_groups = build_transformer_perturb_graph(
            self.named_parameters_to_optim
        )

        # 每类 group 的系数
        # 说明：各分量独立采样后叠加，最终有效扰动 std ≈ sqrt(Σ scale_i²) * eps
        # 以 LLaMA Q_proj 为例（中间层）：sqrt(0.35²+0.25²+0.15²+1.0²) ≈ 1.10
        # 以 OPT   fc1   为例（中间层）：sqrt(0.35²+0.15²+1.0²)        ≈ 1.08
        self.group_scales = {
            "attn":          0.35,   # 同层 attention 内 Q/K/V/O 共享
            "qk":            0.25,   # Q/K 额外强耦合
            "mlp":           0.35,   # 同层 MLP 内共享
            "neighbor_attn": 0.15,   # 邻层 attention 间轻量共享
            "neighbor_mlp":  0.15,   # 邻层 MLP 间轻量共享
            "private":       1.00,   # 每个参数独立分量
        }
    def get_group_type(self, group_name: str):
        if group_name.startswith("private::"):
            return "private"
        elif group_name.endswith(".attn"):
            return "attn"
        elif group_name.endswith(".qk"):
            return "qk"
        elif group_name.endswith(".mlp"):
            return "mlp"
        elif group_name.endswith(".neighbor_attn"):
            return "neighbor_attn"
        elif group_name.endswith(".neighbor_mlp"):
            return "neighbor_mlp"
        else:
            return "private"
    def random_noise_with_generator(self, size, device, dtype, perturb_type, generator):
        import math
        if perturb_type == 'Gaussian':
            return torch.randn(size=size, device=device, dtype=dtype, generator=generator)

        elif perturb_type == 'Rademacher':
            return (torch.randint(0, 2, size=size, device=device, generator=generator).to(dtype) * 2 - 1)

        elif perturb_type == 'Third':
            p = (5 - math.sqrt(5)) / 10
            a = (1 + math.sqrt(5)) / 2
            b = (1 - math.sqrt(5)) / 2
            mask = torch.bernoulli(
                torch.full(size, p, device=device, dtype=torch.float32),
                generator=generator
            ).to(dtype)
            return mask * a + (1 - mask) * b

        elif perturb_type == 'Sphere':
            z = torch.randn(size=size, device=device, dtype=dtype, generator=generator)
            return z / (torch.norm(z) + 1e-12)

        elif perturb_type == "Rand":
            return (torch.rand(size=size, device=device, dtype=dtype, generator=generator) - 0.5) * 2 * math.sqrt(3)

        else:
            raise NotImplementedError
    def build_group_seeds(self, random_seed):
        base_seed = random_seed if random_seed is not None else self.zo_random_seed
        group_seeds = {}
        for i, group_name in enumerate(sorted(self.perturb_groups.keys())):
            # 简单可复现
            group_seeds[group_name] = base_seed * 1000003 + i * 9176 + 12345
        return group_seeds
    def build_param_graph_noise(self, name, param, group_seeds):
        device = param.data.device
        dtype = param.data.dtype
        size = param.data.size()

        z_total = torch.zeros_like(param.data)

        for group_name in self.param2groups.get(name, []):
            gtype = self.get_group_type(group_name)
            scale = self.group_scales.get(gtype, 0.0)
            if scale == 0:
                continue

            # 用 group seed + param name 派生出该参数对应的噪声
            seed = (group_seeds[group_name] + (hash(name) % 10000019)) & 0x7FFFFFFF
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)

            z = self.random_noise_with_generator(
                size=size,
                device=device,
                dtype=dtype,
                perturb_type=self.args.perturb_type,
                generator=gen,
            )

            z_total.add_(scale * z)

        return z_total
    def pzo_perturb_parameters_graph(self, random_seed=None, scaling_factor=1.0):
        if not hasattr(self, "param2groups"):
            self.init_perturb_graph()

        group_seeds = self.build_group_seeds(random_seed)

        for name, param in self.named_parameters_to_optim:
            z = self.build_param_graph_noise(name, param, group_seeds)

            # 可选：归一化，避免不同参数叠加组数不同导致尺度变化太大
            #z_norm = torch.norm(z)
            #if z_norm > 1e-12:
            #    z = z / z_norm * (param.numel() ** 0.5)

            param.data.add_(scaling_factor * self.args.zo_eps * z)

    # =========================================================
    # Graph + Subspace 混合方法 (GraphSubspace)
    # ---------------------------------------------------------
    # 核心思想：
    #   1. 对每个结构组（attn/mlp 等）维护一个共享正交投影矩阵 P ∈ R^{m×r}
    #   2. 扰动：δW = Σ_group  scale_g * P_group @ u_{name,group}  * ε
    #      其中 u_{name,group} ∈ R^{r×n} 是该参数在该组子空间内的低维扰动向量
    #   3. 梯度还原：G = Σ_group  scale_g * P_group @ (u_{name,group} * grad_scalar)
    #      可选对低维梯度 rge 做 Muon 正交化后再 lift 回原空间
    # =========================================================

    def _sample_orthogonal_P(self, m, r, device, dtype):
        """Haar 分布正交列矩阵 P ∈ R^{m×r}，r ≤ m"""
        A = torch.randn(m, r, device=device, dtype=torch.float32)
        Q, _ = torch.linalg.qr(A, mode="reduced")
        if dtype in (torch.float16, torch.bfloat16):
            return Q.to(dtype)
        elif dtype == torch.float64:
            return Q.to(torch.float64)
        else:
            return Q  # float32

    def init_group_P_matrices(self):
        """
        为每个结构组（非 private）初始化共享 P 矩阵。
        Key 为 (group_name, m)：同组内行维相同的参数共享一个 P ∈ R^{m×r}，
        行维不同的参数各用各的 P（但共享同一组的 seed 耦合），rank = args.rank_r。
        对于 private 组，每参数单独管理（在 perturb 时懒惰初始化）。
        """
        if not hasattr(self, "param2groups"):
            self.init_perturb_graph()

        rank_r = self.rank_r
        # group_P key: (group_name, m) -> P ∈ R^{m×r}
        self.group_P = {}

        # 收集所有 (group_name, m) 组合
        group_dim_set = set()
        for name, param in self.named_parameters_to_optim:
            if param.data.ndim < 2:
                continue
            for group_name in self.param2groups.get(name, []):
                gtype = self.get_group_type(group_name)
                if gtype == "private":
                    continue
                m = param.data.shape[0]
                group_dim_set.add((group_name, m))

        # 用第一个 2D 参数的 device/dtype 初始化（perturb 时会按需转设备）
        ref_device = None
        ref_dtype = None
        for _, param in self.named_parameters_to_optim:
            if param.data.ndim >= 2:
                ref_device = param.data.device
                ref_dtype = param.data.dtype
                break

        for (group_name, m) in group_dim_set:
            r = min(rank_r, m)
            self.group_P[(group_name, m)] = self._sample_orthogonal_P(m, r, ref_device, ref_dtype)

        # private P：key 为 param name，懒惰填充
        self.private_P = {}
        self._gzo_step_count = 0

    def _get_or_init_private_P(self, name, param):
        """懒惰初始化或复用 private P"""
        rank_r = self.rank_r
        m = param.data.shape[0]
        r = min(rank_r, m)
        if name not in self.private_P:
            self.private_P[name] = self._sample_orthogonal_P(
                m, r, param.data.device, param.data.dtype
            )
        return self.private_P[name]

    def _resample_group_P_if_needed(self):
        """每隔 step_interval 步重采样所有 P（_gzo_step_count 从 0 开始，第一步不重采样）"""
        if self._gzo_step_count == 0:
            return   # 第一步直接使用 init 时的 P
        if self._gzo_step_count % self.step_interval != 0:
            return
        # 重采样结构组 P
        for key, P in self.group_P.items():
            m, r = P.shape
            self.group_P[key] = self._sample_orthogonal_P(m, r, P.device, P.dtype)
        # 重采样 private P
        for name, P in self.private_P.items():
            m, r = P.shape
            self.private_P[name] = self._sample_orthogonal_P(m, r, P.device, P.dtype)

    def _gzo_get_group_P(self, group_name, param, name):
        """返回该 (group_name, m) 对应的 P，并确保其在 param 同设备同精度"""
        gtype = self.get_group_type(group_name)
        if gtype == "private":
            P = self._get_or_init_private_P(name, param)
        else:
            m = param.data.shape[0]
            key = (group_name, m)
            if key not in self.group_P:
                # 懒惰填充：处理 init 后新出现的 (group, m) 组合
                r = min(self.rank_r, m)
                self.group_P[key] = self._sample_orthogonal_P(
                    m, r, param.data.device, param.data.dtype
                )
            P = self.group_P[key]
            # 确保设备/精度一致（多 GPU 或混精度场景）
            if P.device != param.data.device or P.dtype != param.data.dtype:
                P = P.to(device=param.data.device, dtype=param.data.dtype)
                self.group_P[key] = P
        return P

    def gzo_perturb_parameters(self, random_seed=None, scaling_factor=1.0):
        """
        GraphSubspace 扰动：δW = Σ_group scale_g * P_group @ u_{name,group} * ε
        同时保存 u 供 update 阶段使用（仅 scaling_factor == 1 时保存）。
        """
        if not hasattr(self, "group_P"):
            self.init_group_P_matrices()

        args = self.args
        seed = random_seed if random_seed is not None else self.zo_random_seed

        # 只在第一次正向扰动时（scaling_factor==1）保存 u
        saving = (scaling_factor == 1)
        if saving:
            self.gzo_saved_u = {}   # name -> {group_name -> u tensor}
            self._resample_group_P_if_needed()
            self._gzo_step_count += 1

        for name, param in self.named_parameters_to_optim:
            if param.data.ndim < 2:
                # 1D 参数：直接用标准 ZO 扰动，用独立 seed
                gen = torch.Generator(device=param.data.device)
                gen.manual_seed((seed * 997 + hash(name)) & 0x7FFFFFFF)
                z = torch.randn(param.data.size(), device=param.data.device,
                                dtype=param.data.dtype, generator=gen)
                if saving:
                    self.gzo_saved_u[name] = {"_1d": z}
                param.data.add_(scaling_factor * args.zo_eps * z)
                continue

            m, n = param.data.shape
            delta = torch.zeros_like(param.data)

            if saving:
                self.gzo_saved_u[name] = {}

            groups = self.param2groups.get(name, [])
            # 提前计算 group seeds（避免在每个 group 循环里重复计算）
            group_seeds = self.build_group_seeds(seed)
            for group_name in groups:
                gtype = self.get_group_type(group_name)
                scale = self.group_scales.get(gtype, 0.0)
                if scale == 0:
                    continue

                P = self._gzo_get_group_P(group_name, param, name)
                r = P.shape[1]
                # 用 group seed + param name 派生，保证可复现
                u_seed = (group_seeds[group_name] + hash(name)) & 0x7FFFFFFF
                gen = torch.Generator(device=param.data.device)
                gen.manual_seed(u_seed)
                u = torch.randn(r, n, device=param.data.device,
                                dtype=param.data.dtype, generator=gen)

                delta.add_(P @ u, alpha=scale)  # R^{m×n}
                if saving:
                    self.gzo_saved_u[name][group_name] = u

            param.data.add_(scaling_factor * args.zo_eps * delta)

    def gzo_update_step(self, seed, project_grad, args):
        """
        GraphSubspace update：G = Σ_group scale_g * P_group @ (u_{name,group} * grad_scalar)
        可选 Muon 正交化低维梯度后再 lift。
        """
        lr = self._get_learning_rate()
        opt_type = getattr(args, "zo_optimizer", "sgd").lower()

        for name, param in self.named_parameters_to_optim:
            if param.data.ndim < 2:
                # 1D：直接用保存的 z 做标准更新
                saved = self.gzo_saved_u.get(name, {})
                z = saved.get("_1d", None)
                if z is None:
                    continue
                G = project_grad * z
                param.data.add_(-lr * G)
                continue

            m, n = param.data.shape
            G = torch.zeros_like(param.data)

            groups = self.param2groups.get(name, [])
            for group_name in groups:
                gtype = self.get_group_type(group_name)
                scale = self.group_scales.get(gtype, 0.0)
                if scale == 0:
                    continue

                u = self.gzo_saved_u.get(name, {}).get(group_name, None)
                if u is None:
                    continue

                P = self._gzo_get_group_P(group_name, param, name)

                # 低维梯度估计 rge ∈ R^{r×n}
                rge = u * project_grad  # element-wise broadcast

                # 可选：Muon 正交化（在低维空间做）
                if opt_type in ("muon", "muon_svd") and rge.shape[0] > 1 and rge.shape[1] > 1:
                    try:
                        if opt_type == "muon":
                            rge = zeropower_via_newtonschulz5(rge)
                        else:
                            rge = zeropower_via_svd(rge)
                    except Exception:
                        pass  # fallback to sgd if NS fails

                # lift 回原空间并累加
                G.add_(P @ rge, alpha=scale)

            # weight decay
            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                G.add_(param.data, alpha=args.weight_decay)

            param.data.add_(-lr * G)