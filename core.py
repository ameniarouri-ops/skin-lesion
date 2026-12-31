"""Small, dependency-light utilities for grouped splits and binary metrics."""
import random

def split_by_group(rows, val=0.15, test=0.15, seed=42):
    """Split (path,label,group) rows so a group cannot cross data partitions."""
    if not 0 <= val < 1 or not 0 <= test < 1 or val+test >= 1:
        raise ValueError("val and test must be non-negative and sum to less than one")
    groups=sorted({r[2] for r in rows})
    if len(groups)<3: raise ValueError("At least three distinct groups are required")
    random.Random(seed).shuffle(groups)
    n_test=max(1,round(len(groups)*test)) if test else 0
    n_val=max(1,round(len(groups)*val)) if val else 0
    if n_test+n_val>=len(groups): raise ValueError("Not enough groups for requested split")
    t,v=set(groups[:n_test]),set(groups[n_test:n_test+n_val])
    return ([r for r in rows if r[2] not in t|v], [r for r in rows if r[2] in v], [r for r in rows if r[2] in t])

def sens_spec(labels, probs, threshold=0.5):
    if len(labels)!=len(probs) or not labels: raise ValueError("labels and probabilities must be non-empty and equal length")
    if any(y not in (0,1) for y in labels): raise ValueError("labels must be binary (0/1)")
    if any(not 0 <= p <= 1 for p in probs): raise ValueError("scores must be between 0 and 1")
    tp=sum(y==1 and p>=threshold for y,p in zip(labels,probs))
    tn=sum(y==0 and p<threshold for y,p in zip(labels,probs))
    pos=sum(labels); neg=len(labels)-pos
    return (tp/pos if pos else 0.0,tn/neg if neg else 0.0)
