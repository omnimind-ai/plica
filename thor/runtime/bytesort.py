from unittest.mock import patch
import groupheads,torch
def argsort(flat):
    return flat.to(torch.uint8).argsort(dim=1,stable=True)
def configure(stack,a):
    stack.enter_context(patch.object(groupheads,'argsort',argsort))
    return a
