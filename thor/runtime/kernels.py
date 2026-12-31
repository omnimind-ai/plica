import torch
from backend import stream

def attention(q,k,v,sinks,valid):
    out=torch.empty_like(q)
    out[valid:].zero_()
    if valid:
        query,key,value=[x[:valid].transpose(0,1).unsqueeze(0) for x in (q,k,v)]
        y,lse=torch.ops.aten._scaled_dot_product_cudnn_attention(query,key,value,None,True)[:2]
        norm=lse.reshape(q.shape[1],valid).T
        mass=torch.sigmoid(norm.float()-sinks.float())
        out[:valid].copy_(y[0].transpose(0,1).float().mul_(mass[...,None]))
    return out

def grouped(x,w,groups,fast=True):
    if not hasattr(groups,'ends'):
        groups.ends=torch.tensor(groups.counts,device=x.device,dtype=torch.int32).cumsum(0,dtype=torch.int32)
    return torch.nn.functional.grouped_mm(x,w.transpose(1,2),offs=groups.ends)

def install():
    stream.m.attention_with_sinks=attention
    stream.grouped_mm=grouped
