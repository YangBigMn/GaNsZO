import numpy as np
import re
import string
from collections import Counter


def _rouge_l_tokenize(text):
    if text is None:
        return []
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _lcs_length(a, b):
    """Length of longest common subsequence between token lists a and b."""
    n, m = len(a), len(b)
    if n == 0 or m == 0:
        return 0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            if ai == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[n][m]


def _rouge_l_f1_one_ref(pred_tokens, ref_tokens):
    """ROUGE-L F-score for one prediction vs one reference (LCS precision/recall F1)."""
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = _lcs_length(pred_tokens, ref_tokens)
    r = lcs / len(ref_tokens)
    p = lcs / len(pred_tokens)
    if p + r == 0:
        return 0.0
    return 2.0 * p * r / (p + r)


def rouge_l(pred, references):
    """
    ROUGE-L (max over references), for summarization / generation.
    `references` is a string or a list of reference strings.
    """
    if isinstance(references, str):
        references = [references]
    pred_tokens = _rouge_l_tokenize(pred)
    scores = [
        _rouge_l_f1_one_ref(pred_tokens, _rouge_l_tokenize(r)) for r in references
    ]
    return float(np.max(scores)) if scores else 0.0


def _is_rouge_l_metric(metric_name):
    key = str(metric_name).lower().replace("_", "-")
    # ROUGH-L: treat as ROUGE-L typo
    return key in ("rouge-l", "rough-l")

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""
    # None 或非字符串类型统一转为空字符串，防止 None.lower() → AttributeError
    # 进而在 H20（FP异常未屏蔽）上通过 np.mean 间接触发 SIGFPE
    if s is None:
        return ""
    s = str(s)

    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def calculate_metric(predictions, metric_name):
    if metric_name == "accuracy":
        if isinstance(predictions[0].correct_candidate, list):
            return np.mean([pred.predicted_candidate in pred.correct_candidate for pred in predictions])
        else:
            return np.mean([pred.correct_candidate == pred.predicted_candidate for pred in predictions])
    elif metric_name == "em":
        # For question answering
        return np.mean([any([normalize_answer(ans) == normalize_answer(pred.predicted_candidate) for ans in pred.correct_candidate]) for pred in predictions])
    elif metric_name == "f1":
        # For question answering
        f1 = []
        for pred in predictions:
            all_f1s = []
            # Bug fix 1: correct_candidate 可能为空列表，直接访问 [0] 会 IndexError
            if not pred.correct_candidate:
                f1.append(0.0)
                continue
            if pred.correct_candidate[0] == "CANNOTANSWER" or pred.correct_candidate[0] == "no answer":
                f1.append(int(normalize_answer(pred.correct_candidate[0]) == normalize_answer(pred.predicted_candidate)))
            else:
                for ans in pred.correct_candidate:
                    prediction_tokens = normalize_answer(pred.predicted_candidate).split()
                    ground_truth_tokens = normalize_answer(ans).split()
                    # Bug fix 2: 任一 token 列表为空时直接得 0，避免后续除零
                    if not prediction_tokens or not ground_truth_tokens:
                        all_f1s.append(0.0)
                        continue
                    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
                    num_same = sum(common.values())
                    if num_same == 0:
                        all_f1s.append(0.0)
                    else:
                        precision = 1.0 * num_same / len(prediction_tokens)
                        recall = 1.0 * num_same / len(ground_truth_tokens)
                        denom = precision + recall
                        # Bug fix 3: 浮点下溢极端情况兜底（precision/recall 均极小但非零）
                        all_f1s.append((2 * precision * recall / denom) if denom > 1e-12 else 0.0)
                # Bug fix 4: all_f1s 仍可能为空（correct_candidate 全为空字符串被 normalize 后消失）
                f1.append(max(all_f1s) if all_f1s else 0.0)

        return np.mean(f1) if f1 else 0.0
    elif _is_rouge_l_metric(metric_name):
        # ROUGE-L / ROUGH-L：基于 LCS 的 F1；适用于生成式摘要等（如 XSum）
        return np.mean(
            [
                rouge_l(pred.predicted_candidate, pred.correct_candidate)
                for pred in predictions
            ]
        )


def f1(pred, gold):
    """
    This separate F1 function is used as non-differentiable metric for SQuAD
    """
    # Bug fix 1: gold 可能为空列表
    if not gold:
        return 0.0
    if gold[0] == "CANNOTANSWER" or gold[0] == "no answer":
        return int(normalize_answer(gold[0]) == normalize_answer(pred))
    else:
        all_f1s = []
        for ans in gold:
            prediction_tokens = normalize_answer(pred).split()
            ground_truth_tokens = normalize_answer(ans).split()
            # Bug fix 2: 任一 token 列表为空时直接得 0
            if not prediction_tokens or not ground_truth_tokens:
                all_f1s.append(0.0)
                continue
            common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
            num_same = sum(common.values())
            if num_same == 0:
                all_f1s.append(0.0)
            else:
                precision = 1.0 * num_same / len(prediction_tokens)
                recall = 1.0 * num_same / len(ground_truth_tokens)
                denom = precision + recall
                all_f1s.append((2 * precision * recall / denom) if denom > 1e-12 else 0.0)
        # Bug fix 3: np.max([]) 在部分 numpy 版本会触发 C 层异常，改用 Python max 兜底
        return float(max(all_f1s)) if all_f1s else 0.0