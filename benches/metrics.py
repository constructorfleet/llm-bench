from __future__ import annotations
import re
from typing import List, Dict, Optional

try:
    import sacrebleu  # type: ignore
except Exception:
    sacrebleu = None
try:
    from rouge_score import rouge_scorer
except Exception:
    rouge_scorer = None

NORMALIZERS = {
    None: lambda s: s,
    "lower_strip": lambda s: s.lower().strip(),
}


def normalize(s: Optional[str], kind: Optional[str]) -> str:
    """Normalize a string safely. Treat None as empty string."""
    if s is None:
        s = ""
    fn = NORMALIZERS.get(kind)
    try:
        return fn(s) if fn else s
    except Exception:
        # if normalization fails, return the original string
        return s

def exact_match(pred: str, gold: str, norm: Optional[str]) -> float:
    return 1.0 if normalize(pred, norm) == normalize(gold, norm) else 0.0

def token_f1(pred: str, gold: str, norm: Optional[str]) -> float:
    p = normalize(pred, norm).split()
    g = normalize(gold, norm).split()
    common = {}
    for tok in p:
        if tok in g:
            common[tok] = min(p.count(tok), g.count(tok))
    num_same = sum(common.values())
    if len(p) == 0 or len(g) == 0:
        return float(p == g)
    if num_same == 0:
        return 0.0
    precision = num_same / len(p)
    recall = num_same / len(g)
    return 2 * precision * recall / (precision + recall)

def bleu(pred: str, gold: str) -> Optional[float]:
    if not sacrebleu:
        return None
    return sacrebleu.corpus_bleu([pred], [[gold]]).score

def rouge_l(pred: str, gold: str) -> Optional[float]:
    if not rouge_scorer:
        return None
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    return scorer.score(gold, pred)['rougeL'].fmeasure

def mc_accuracy(pred: Optional[str], answer: Optional[str], choices: List[str], norm: Optional[str]) -> float:
    p = normalize(pred, norm)
    if not choices:
        return 0.0
    candidates = [normalize(c, norm) for c in choices]
    # greedy: pick exact first, else contains
    if p in candidates:
        return 1.0 if p == normalize(answer, norm) else 0.0
    # fuzzy contains: prefer candidate contained in pred or vice versa, then length closeness
    try:
        best = max(candidates, key=lambda c: ((c in p) or (p in c), -abs(len(c) - len(p))))
    except Exception:
        best = candidates[0]
    return 1.0 if best == normalize(answer, norm) else 0.0
