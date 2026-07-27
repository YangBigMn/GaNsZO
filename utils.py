import json
import os
import contextlib
from typing import Optional, Union
import numpy as np
from dataclasses import dataclass, is_dataclass, asdict
import logging
import time
from torch.nn import CrossEntropyLoss
import torch.nn.functional as F
from transformers.modeling_outputs import CausalLMOutputWithPast
import torch
from transformers.utils import PaddingStrategy
from transformers import PreTrainedTokenizerBase
from transformers.data.data_collator import DataCollatorMixin
import transformers
from typing import Optional, Union, List, Dict, Any
import signal
from subprocess import call
from collections.abc import Mapping
from typing import Any, Callable, Dict, List, NewType, Optional, Tuple, Union
InputDataClass = NewType("InputDataClass", Any)
from dataclasses import dataclass
from transformers.tokenization_utils_base import PreTrainedTokenizerBase



logger = logging.getLogger(__name__)


def _format_bytes(num_bytes: int) -> str:
    if num_bytes is None:
        return "n/a"
    num_bytes = int(num_bytes)
    if num_bytes < 1024:
        return f"{num_bytes} B"
    for unit in ("KiB", "MiB", "GiB", "TiB"):
        num_bytes /= 1024.0
        if abs(num_bytes) < 1024.0:
            return f"{num_bytes:.2f} {unit}"
    return f"{num_bytes:.2f} PiB"


def tensor_nbytes(x) -> int:
    try:
        if x is None:
            return 0
        if torch.is_tensor(x):
            return int(x.numel() * x.element_size())
        if isinstance(x, (list, tuple)):
            return int(sum(tensor_nbytes(t) for t in x))
        if isinstance(x, dict):
            return int(sum(tensor_nbytes(v) for v in x.values()))
    except Exception:
        return 0
    return 0


def model_param_nbytes(model, trainable_only: bool = False) -> int:
    total = 0
    for p in model.parameters():
        if trainable_only and not p.requires_grad:
            continue
        total += int(p.numel() * p.element_size())
    return int(total)


def optimizer_state_nbytes(optimizer) -> int:
    if optimizer is None:
        return 0
    total = 0
    try:
        state = optimizer.state
        for _, st in state.items():
            if isinstance(st, dict):
                for v in st.values():
                    total += tensor_nbytes(v)
            else:
                total += tensor_nbytes(st)
    except Exception:
        return 0
    return int(total)


def cuda_mem_snapshot(tag: str = "") -> Dict[str, Any]:
    if not torch.cuda.is_available():
        return {"tag": tag, "cuda": False}
    try:
        torch.cuda.synchronize()
    except Exception:
        pass
    device = torch.cuda.current_device()
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    max_allocated = torch.cuda.max_memory_allocated(device)
    max_reserved = torch.cuda.max_memory_reserved(device)
    return {
        "tag": tag,
        "cuda": True,
        "device": int(device),
        "allocated": int(allocated),
        "reserved": int(reserved),
        "max_allocated": int(max_allocated),
        "max_reserved": int(max_reserved),
    }


@contextlib.contextmanager
def cuda_peak_section(tag: str = ""):
    """
    Measure per-section CUDA peak memory (max_memory_allocated) by resetting peaks on entry.
    """
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.reset_peak_memory_stats()
    start = cuda_mem_snapshot(tag=f"{tag}:enter")
    t0 = time.time()
    try:
        yield
    finally:
        end = cuda_mem_snapshot(tag=f"{tag}:exit")
        dt = time.time() - t0
        if start.get("cuda") and end.get("cuda"):
            peak = end["max_allocated"]
            logger.info(
                "[mem]%s time=%.3fs alloc=%s reserv=%s peak_alloc=%s peak_reserv=%s",
                f" {tag}" if tag else "",
                dt,
                _format_bytes(end["allocated"]),
                _format_bytes(end["reserved"]),
                _format_bytes(peak),
                _format_bytes(end["max_reserved"]),
            )
        else:
            logger.info("[mem]%s time=%.3fs (cuda unavailable)", f" {tag}" if tag else "", dt)

import re
from collections import defaultdict

def build_transformer_perturb_graph(named_parameters_to_optim):
    """
    为 OPT 和 LLaMA 系列模型构建参数扰动共享图。
    同一 group 内的参数在扰动时共享一个随机噪声分量。

    设计原则：
      - 同层 attention 内 (Q/K/V/O) 共享一个噪声分量
      - Q/K 因计算注意力分数直接耦合，额外再共享一个更强的分量
      - 同层 MLP 内各权重共享一个噪声分量
      - 相邻层的 attention 参数间共享一个轻量噪声分量（attn neighbor）
      - 相邻层的 MLP 参数间共享一个轻量噪声分量（mlp neighbor）
      - 每个参数都有独立的 private 噪声分量

    支持模型：
      LLaMA / LLaMA-2 / LLaMA-3：self_attn.{q,k,v}_proj / self_attn.o_proj
                                   mlp.{gate,up,down}_proj
      OPT                        ：self_attn.{q,k,v}_proj / self_attn.out_proj
                                   fc1 / fc2
      其他含 .layers.N. 结构的模型也能尽力适配

    返回:
        param2groups: dict[param_name] -> list[group_name]
        groups:       dict[group_name] -> list[param_name]
    """

    # ── 判定参数类型的辅助集合 ────────────────────────────────────────────
    # Attention 投影（全部，含 OPT 的 out_proj）
    ATTN_KEYS = [
        "self_attn.q_proj", "self_attn.k_proj",
        "self_attn.v_proj", "self_attn.o_proj",   # LLaMA
        "self_attn.out_proj",                      # OPT
        "attention.q_proj", "attention.k_proj",
        "attention.v_proj", "attention.o_proj",
    ]
    # Q/K 强耦合（直接决定注意力分数）
    QK_KEYS = [
        "self_attn.q_proj", "self_attn.k_proj",
        "attention.q_proj", "attention.k_proj",
    ]
    # MLP 权重（LLaMA SwiGLU 三矩阵 + OPT fc1/fc2）
    MLP_KEYS = [
        "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",   # LLaMA
        "feed_forward.w1", "feed_forward.w2", "feed_forward.w3",
        ".fc1", ".fc2",                                     # OPT（用 . 前缀避免误匹配）
    ]
    # norm / bias 不参与跨参数共享组
    SKIP_KEYS = ["layernorm", "layer_norm", "ln_", "norm", ".bias"]

    def is_attn(name):  return any(x in name for x in ATTN_KEYS)
    def is_qk(name):    return any(x in name for x in QK_KEYS)
    def is_mlp(name):   return any(x in name for x in MLP_KEYS)
    def is_skip(name):  return any(x in name for x in SKIP_KEYS)

    param2groups = defaultdict(list)
    groups = defaultdict(list)

    def _add(param_name, group_name):
        param2groups[param_name].append(group_name)
        groups[group_name].append(param_name)

    # ── 按层收集参数 ──────────────────────────────────────────────────────
    layer_params = defaultdict(list)
    for name, _ in named_parameters_to_optim:
        m = re.search(r"\.layers\.(\d+)\.", name)
        if m is None:
            continue   # 非 transformer block（embed / lm_head / final_norm 等），只给 private
        layer_params[int(m.group(1))].append(name)

    all_layers = sorted(layer_params.keys())

    # ── 同层内部共享组 ────────────────────────────────────────────────────
    for layer_id in all_layers:
        names = layer_params[layer_id]

        attn_group = f"layer{layer_id}.attn"
        qk_group   = f"layer{layer_id}.qk"
        mlp_group  = f"layer{layer_id}.mlp"

        for name in names:
            if is_attn(name):
                _add(name, attn_group)
            if is_qk(name):
                _add(name, qk_group)
            if is_mlp(name):
                _add(name, mlp_group)

    # ── 邻层共享组（attn↔attn、mlp↔mlp 分开，避免跨结构混合） ─────────────
    for l1, l2 in zip(all_layers[:-1], all_layers[1:]):
        neighbor_attn = f"layer{l1}_{l2}.neighbor_attn"
        neighbor_mlp  = f"layer{l1}_{l2}.neighbor_mlp"

        for name in layer_params[l1] + layer_params[l2]:
            if is_skip(name):
                continue
            if not name.endswith(".weight"):
                continue
            if is_attn(name):
                _add(name, neighbor_attn)
            elif is_mlp(name):
                _add(name, neighbor_mlp)

    # ── 每个参数的独立 private 组 ─────────────────────────────────────────
    for name, _ in named_parameters_to_optim:
        _add(name, f"private::{name}")

    return dict(param2groups), dict(groups)

def forward_wrap_with_option_len(self,need_grad=False,Hessian_estimate=False,adjust_lm_head=False,input_ids=None,labels=None, option_len=None, num_options=None, return_dict=None, **kwargs):
    """
    This is to replace the original forward function of Transformer models to enable:
    (1) Partial target sequence: loss will only be calculated on part of the sequence
    (2) Classification-style training: a classification loss (CE) will be calculated over several options
    Input:
    - input_ids, labels: same as the original forward function
    - option_len: a list of int indicating the option lengths, and loss will be calculated only on the
      last option_len tokens 
    - num_options: a list of int indicating the number of options for each example (this will be #label
      words for classification tasks and #choices for multiple choice tasks), and a classification loss
      will be calculated.
    """
    outputs = self.original_forward(input_ids=input_ids, **kwargs)
    if labels is None:
        return outputs
    logits = outputs.logits

    loss = None
    # Shift so that tokens < n predict n
    shift_logits = logits[..., :-1, :].contiguous()
    # Here we use input_ids (which should always = labels) bc sometimes labels are correct candidate IDs
    shift_labels = torch.clone(input_ids)[..., 1:].contiguous()
    shift_labels[shift_labels == self.config.pad_token_id] = -100

    # Apply option len (do not calculate loss on the non-option part)
    for _i, _len in enumerate(option_len):
        shift_labels[_i, :-_len] = -100

    # Calculate the loss
    loss_fct = CrossEntropyLoss(ignore_index=-100)
    if num_options is not None: 
        # Train as a classification tasks
        log_probs = F.log_softmax(shift_logits, dim=-1)
        mask = shift_labels != -100 # Option part
        shift_labels[~mask] = 0 # So that it doesn't mess up with indexing

        selected_log_probs = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1) # (bsz x num_options, len)
        selected_log_probs = (selected_log_probs * mask).sum(-1) / mask.sum(-1) # (bsz x num_options)

        if any([x != num_options[0] for x in num_options]):
            # Multi choice tasks with different number of options
            loss = 0
            start_id = 0
            count = 0
            while start_id < len(num_options):
                end_id = start_id + num_options[start_id]
                _logits = selected_log_probs[start_id:end_id].unsqueeze(0) # (1, num_options)
                _labels = labels[start_id:end_id][0].unsqueeze(0) # (1)
                loss = loss_fct(_logits, _labels) + loss
                count += 1
                start_id = end_id
            loss = loss / count
        else:
            num_options = num_options[0]
            selected_log_probs = selected_log_probs.view(-1, num_options) # (bsz, num_options)
            #selected_log_probs_clone = selected_log_probs.detach().clone().requires_grad_(True)
            labels = labels.view(-1, num_options)[:, 0] # Labels repeat so we only take the first one
            loss = loss_fct(selected_log_probs, labels)
    else:
        loss = loss_fct(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))

    if not return_dict:
        output = (logits,) + outputs[1:]
        return (loss,) + output if loss is not None else output

    return CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )

def forward_wrap_with_option_len_pzo(self, need_grad=False, Hessian_estimate=False, adjust_lm_head=False, input_ids=None, labels=None, option_len=None, num_options=None, return_dict=None, **kwargs):
    """
    H-MeZO forward: like ``forward_wrap_with_option_len`` (partial-target / classification
    CE loss), but instead of returning logits it returns the activation-space gradient that
    H-MeZO perturbs.

    It runs the transformer body under ``no_grad`` to get ``last_hidden_state`` (no full-vocab
    logits materialized), then applies ``lm_head`` + CE loss under ``enable_grad`` so the loss
    can be differentiated w.r.t. ``last_hidden_state``.

    Returns ``((loss, last_hidden_state, grad_last), 1)``; the caller reads element 0:
    - ``loss``: detached scalar CE loss
    - ``last_hidden_state``: the graph leaf H-MeZO differentiates through
    - ``grad_last``: ``dL/d(last_hidden_state)`` when ``need_grad`` else ``None``
      (with ``create_graph=Hessian_estimate`` so a second backward can form the HVP).
    """
    with torch.no_grad():
        if labels is None:
            return self.original_forward(input_ids=input_ids, **kwargs)
        # Calling the body (self.get_decoder()) directly bypasses the top-level accelerate
        # alignment hook, so under device_map="auto" we must place the inputs on the embedding
        # device ourselves (per-submodule hooks handle the rest). No-op on a single device.
        embed_device = self.get_input_embeddings().weight.device
        input_ids = input_ids.to(embed_device)
        kwargs = {k: (v.to(embed_device) if torch.is_tensor(v) else v) for k, v in kwargs.items()}
        # Only the transformer body is needed here: it gives the (final-norm'd) last_hidden_state
        # without materializing the full-vocab logits. Model-agnostic (OPT/Llama/Qwen) and does
        # not rely on any modeling-file patch.
        last_hidden_state = self.get_decoder()(input_ids=input_ids, **kwargs).last_hidden_state.detach()

        # Build shifted labels; we use input_ids (== labels) since labels may be candidate IDs.
        shift_labels = torch.clone(input_ids)[..., 1:].contiguous()
        shift_labels[shift_labels == self.config.pad_token_id] = -100
        # Only score the option tokens (mask out the shared prompt part).
        for _i, _len in enumerate(option_len):
            shift_labels[_i, :-_len] = -100

    loss_fct = CrossEntropyLoss(ignore_index=-100)
    with torch.enable_grad():
        last_hidden_state.requires_grad_(need_grad)
        # Shift so that tokens < n predict n.
        shift_logits = self.lm_head(last_hidden_state)[..., :-1, :].contiguous()
        if num_options is not None:
            # Classification-style: CE over the per-option average log-prob.
            log_probs = F.log_softmax(shift_logits, dim=-1)
            mask = shift_labels != -100  # option part
            shift_labels[~mask] = 0  # avoid out-of-range gather indices
            selected_log_probs = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)
            selected_log_probs = (selected_log_probs * mask).sum(-1) / mask.sum(-1)  # (bsz x num_options,)

            if any(x != num_options[0] for x in num_options):
                # Multiple-choice tasks with differing option counts: average per-example CE.
                loss = 0
                count = 0
                start_id = 0
                while start_id < len(num_options):
                    end_id = start_id + num_options[start_id]
                    _logits = selected_log_probs[start_id:end_id].unsqueeze(0)  # (1, num_options)
                    _labels = labels[start_id:end_id][0].unsqueeze(0)          # (1,)
                    loss = loss_fct(_logits, _labels) + loss
                    count += 1
                    start_id = end_id
                loss = loss / count
            else:
                n = num_options[0]
                selected_log_probs = selected_log_probs.view(-1, n)   # (bsz, num_options)
                labels = labels.view(-1, n)[:, 0]                     # labels repeat; take the first
                loss = loss_fct(selected_log_probs, labels)
        else:
            loss = loss_fct(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))

    if not need_grad:
        self._mezo_first_grad_time_sec = 0.0
        grad_last = None
    else:
        _t_grad_start = time.perf_counter()
        grad_target = [last_hidden_state, self.lm_head.weight] if adjust_lm_head else last_hidden_state
        grad_last = torch.autograd.grad(loss, grad_target, create_graph=Hessian_estimate)
        self._mezo_first_grad_time_sec = float(time.perf_counter() - _t_grad_start)

    result = (loss.detach(), last_hidden_state, grad_last)
    # Second element is an unused placeholder; the caller only reads outputs[0].
    return (result, 1)

def forward_wrap_with_option_len_pzo_logits(self, need_grad=False,Hessian_estimate=False,adjust_lm_head=False,grad_bs=None,input_ids=None, labels=None, option_len=None, num_options=None, return_dict=None, **kwargs):
    """
    Here we only compute the gradients for logits, not the last hidden state.
    As for Llama series, the untie-embedding with lm_head can be a problem which OPT/GPT series actually do not encounter.
    """
    if adjust_lm_head:
        raise ValueError("adjust_lm_head=True is not supported in forward_wrap_with_option_len_pzo_logits")
    outputs = self.original_forward(input_ids=input_ids, output_hidden_states=False,**kwargs)
    if labels is None:
        return outputs
    logits = outputs.logits
    # Calculate the loss
    loss_fct = CrossEntropyLoss(ignore_index=-100)
    # Here we use input_ids (which should always = labels) bc sometimes labels are correct candidate IDs
    shift_labels = torch.clone(input_ids)[..., 1:].contiguous()
    shift_labels[shift_labels == self.config.pad_token_id] = -100

    # Apply option len (do not calculate loss on the non-option part)
    for _i, _len in enumerate(option_len):
        shift_labels[_i, :-_len] = -100
    with torch.enable_grad():
        loss = None
        logits.requires_grad_(need_grad)
        if num_options is not None: 
            # Train as a classification tasks
            # Shift so that tokens < n predict n
            #shift_logits = self.lm_head(last_hidden_state)[..., :-1, :].contiguous()
            log_probs = F.log_softmax(logits[..., :-1, :].contiguous(), dim=-1)
            mask = shift_labels != -100 # Option part
            shift_labels[~mask] = 0 # So that it doesn't mess up with indexing

            selected_log_probs = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1) # (bsz x num_options, len)
            selected_log_probs = (selected_log_probs * mask).sum(-1) / mask.sum(-1) # (bsz x num_options)

            if any([x != num_options[0] for x in num_options]):
                # Multi choice tasks with different number of options
                loss = 0
                start_id = 0
                count = 0
                while start_id < len(num_options):
                    end_id = start_id + num_options[start_id]
                    _logits = selected_log_probs[start_id:end_id].unsqueeze(0) # (1, num_options)
                    _labels = labels[start_id:end_id][0].unsqueeze(0) # (1)
                    loss = loss_fct(_logits, _labels) + loss
                    count += 1
                    start_id = end_id
                loss = loss / count
            else:
                num_options = num_options[0]
                selected_log_probs = selected_log_probs.view(-1, num_options) # (bsz, num_options)
                #selected_log_probs_clone = selected_log_probs.detach().clone().requires_grad_(True)
                labels = labels.view(-1, num_options)[:, 0] # Labels repeat so we only take the first one
                loss = loss_fct(selected_log_probs, labels)
        else:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            loss = loss_fct(shift_logits.view(-1, self.config.vocab_size), shift_labels.view(-1))
    if not need_grad:
        self._mezo_first_grad_time_sec = 0.0
        grad_last = None
        loss = (loss.detach(),logits,grad_last)
    else:
        #loss.backward(retain_graph=False, create_graph=Hessian_estimate)
        _t_grad_start = time.perf_counter()
        if adjust_lm_head:
            grad_last = torch.autograd.grad(loss,[logits,self.lm_head.weight],create_graph=Hessian_estimate)
        else:
            grad_last = torch.autograd.grad(loss,logits,create_graph=Hessian_estimate)
        self._mezo_first_grad_time_sec = float(time.perf_counter() - _t_grad_start)
        #grad_last = last_hidden_state.grad.data
        loss = (loss.detach(),logits,grad_last)

    if not return_dict:
        #output = (outputs.logits,) + outputs[1:]
        output = (1,)
        return (loss,) + output if loss is not None else output

    return CausalLMOutputWithPast(
        loss=loss,
        logits=outputs.logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
    )

def encode_prompt(task, template, train_samples, eval_sample, tokenizer, max_length, sfc=False, icl_sfc=False, generation=False, generation_with_gold=False, max_new_tokens=None):
    """
    Encode prompts for eval_sample
    Input: 
    - task, template: task and template class
    - train_samples, eval_sample: demonstrations and the actual sample
    - tokenizer, max_length: tokenizer and max length
    - sfc: generate prompts for calibration (surface form competition; https://arxiv.org/abs/2104.08315)
    - icl_sfc: generate prompts for ICL version calibration
    - generation: whether it is an generation task
    - generation_with_gold: whether to include the generation-task gold answers (for training)
    - max_new_tokens: max number of new tokens to generate so that we can save enough space 
      (only for generation tasks)
    Output:
    - encodings: a list of N lists of tokens. N is the number of options for classification/multiple-choice.
    - option_lens: a list of N integers indicating the number of option tokens.
    """

    # Demonstrations for ICL
    train_prompts = [template.verbalize(sample, sample.correct_candidate).strip() for sample in train_samples]
    train_prompts = task.train_sep.join(train_prompts).strip()
    
    # sfc or icl_sfc indicates that this example is used for calibration
    if sfc or icl_sfc:
        encode_fn = template.encode_sfc; verbalize_fn = template.verbalize_sfc
    else: 
        encode_fn = template.encode; verbalize_fn = template.verbalize 
            
    unverbalized_eval_prompt = encode_fn(eval_sample).strip(' ')
    if not generation:
        # We generate one prompt for each candidate (different classes in classification)
        # or different choices in multiple-choice tasks
        verbalized_eval_prompts = [verbalize_fn(eval_sample, cand).strip(' ') for cand in eval_sample.candidates]
        unverbalized_eval_prompt_length = len(tokenizer.encode(unverbalized_eval_prompt))
        option_lens = [(len(tokenizer.encode(verbalized_eval_prompt)) - unverbalized_eval_prompt_length) for verbalized_eval_prompt in verbalized_eval_prompts]

        if sfc:
            # Without demonstrations
            final_prompts = verbalized_eval_prompts 
        else:
            # With demonstrations
            final_prompts = [(train_prompts + task.train_sep + eval_prompt).lstrip().strip(' ') for eval_prompt in verbalized_eval_prompts] 
    else:
        assert not sfc and not icl_sfc, "Generation tasks do not support SFC"
        if generation_with_gold:
            verbalized_eval_prompts = [verbalize_fn(eval_sample, eval_sample.correct_candidate)]
            unverbalized_eval_prompt_length = len(tokenizer.encode(unverbalized_eval_prompt))
            option_lens = [(len(tokenizer.encode(verbalized_eval_prompt)) - unverbalized_eval_prompt_length) for verbalized_eval_prompt in verbalized_eval_prompts]
            final_prompts = [(train_prompts + task.train_sep + eval_prompt).lstrip().strip(' ') for eval_prompt in verbalized_eval_prompts] 
        else:
            option_lens = [0]
            final_prompts = [(train_prompts + task.train_sep + unverbalized_eval_prompt).lstrip().strip(' ')]

    # Tokenize 
    encodings = [tokenizer.encode(final_prompt) for final_prompt in final_prompts]

    # Truncate (left truncate as demonstrations are less important)
    if generation and max_new_tokens is not None:
        max_length = max_length - max_new_tokens

    if any([len(encoding) > max_length for encoding in encodings]):
        logger.warn("Exceed max length")
    if hasattr(tokenizer,'add_bos_token') and tokenizer.add_bos_token:
        encodings = [encoding[0:1] + encoding[1:][-(max_length-1):] for encoding in encodings]  
    else:
        encodings = [encoding[-max_length:] for encoding in encodings]  
   
    return encodings, option_lens


@dataclass
class ICLCollator:
    """
    Collator for ICL
    """
    tokenizer: PreTrainedTokenizerBase

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not isinstance(features[0], Mapping):
            features = [vars(f) for f in features]
        first = features[0]
        batch = {}
        
        pad_id = self.tokenizer.pad_token_id

        pad_ids = {"input_ids": pad_id, "attention_mask": 0, "sfc_input_ids": pad_id, "sfc_attention_mask": 0, "labels": pad_id}
        for key in first:
            pp = pad_ids[key]
            lens = [len(f[key]) for f in features]
            max_len = max(lens)
            feature = np.stack([np.pad(f[key], (0, max_len - lens[i]), "constant", constant_values=(0, pp)) for i, f in enumerate(features)])
            padded_feature = torch.from_numpy(feature).long()
            batch[key] = padded_feature
            
        return batch


@dataclass
class DataCollatorWithPaddingAndNesting:
    """
    Collator for training
    """

    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    return_tensors: str = "pt"

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        features = [ff for f in features for ff in f]
        batch = self.tokenizer.pad(
            features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors=self.return_tensors,
        )
        if "label" in batch:
            batch["labels"] = batch["label"]
            del batch["label"]
        if "label_ids" in batch:
            batch["labels"] = batch["label_ids"]
            del batch["label_ids"]
        return batch

@dataclass
class NondiffCollator(DataCollatorMixin):
    """
    Collator for non-differentiable objectives
    """
    tokenizer: PreTrainedTokenizerBase
    padding: Union[bool, str, PaddingStrategy] = True
    max_length: Optional[int] = None
    pad_to_multiple_of: Optional[int] = None
    label_pad_token_id: int = -100
    return_tensors: str = "pt"

    def torch_call(self, features):
        import torch

        label_name = "label" if "label" in features[0].keys() else "labels"
        labels = [feature[label_name] for feature in features] if label_name in features[0].keys() else None

        no_labels_features = [{k: v for k, v in feature.items() if k != label_name and k != "gold"} for feature in features]

        batch = self.tokenizer.pad(
            no_labels_features,
            padding=self.padding,
            max_length=self.max_length,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

        if labels is None:
            return batch

        sequence_length = batch["input_ids"].shape[1]
        padding_side = self.tokenizer.padding_side

        def to_list(tensor_or_iterable):
            if isinstance(tensor_or_iterable, torch.Tensor):
                return tensor_or_iterable.tolist()
            return list(tensor_or_iterable)

        if padding_side == "right":
            batch[label_name] = [
                to_list(label) + [self.label_pad_token_id] * (sequence_length - len(label)) for label in labels
            ]
        else:
            batch[label_name] = [
                [self.label_pad_token_id] * (sequence_length - len(label)) + to_list(label) for label in labels
            ]

        batch[label_name] = torch.tensor(batch[label_name], dtype=torch.int64)
        if "gold" in features[0]:
            batch["gold"] = [feature["gold"] for feature in features]
        
        return batch
        

class SIGUSR1Callback(transformers.TrainerCallback):
    """
    This callback is used to save the model when a SIGUSR1 signal is received
    (SLURM stop signal or a keyboard interruption signal).
    """

    def __init__(self) -> None:
        super().__init__()
        self.signal_received = False
        signal.signal(signal.SIGUSR1, self.handle_signal)
        signal.signal(signal.SIGINT, self.handle_signal)
        logger.warn("Handler registered")

    def handle_signal(self, signum, frame):
        self.signal_received = True
        logger.warn("Signal received")

    def on_step_end(self, args, state, control, **kwargs):
        if self.signal_received:
            control.should_save = True
            control.should_training_stop = True

    def on_train_end(self, args, state, control, **kwargs):
        if self.signal_received:
            exit(0)


@dataclass
class Prediction:
    correct_candidate: Union[int, str]
    predicted_candidate: Union[int, str]


@contextlib.contextmanager
def count_time(name):
    logger.info("%s..." % name)
    start_time = time.time()
    try:
        yield
    finally:
        logger.info("Done with %.2fs" % (time.time() - start_time))


@contextlib.contextmanager
def temp_seed(seed):
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


class EnhancedJSONEncoder(json.JSONEncoder):
    def default(self, o):
        if is_dataclass(o):
            return asdict(o)
        return super().default(o)


def write_predictions_to_file(final_preds, output):
    with open(output, "w") as f:
        for pred in final_preds:
            f.write(json.dumps(pred, cls=EnhancedJSONEncoder) + "\n")


def write_metrics_to_file(metrics, output):
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    json.dump(metrics, open(output, "w"), cls=EnhancedJSONEncoder, indent=4)