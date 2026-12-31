"""Aligned direct reads for the streaming backend."""
import os

def direct(file,view,offset,start,size):
    assert (offset|start|size)%4096==0
    fd=os.open(file,os.O_RDONLY|os.O_DIRECT)
    try:
        if os.preadv(fd,[view[offset:offset+size]],start)!=size:raise IOError('short direct read')
    finally:os.close(fd)
