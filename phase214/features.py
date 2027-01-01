"""Shared uint8 table for greedy inference, training, audit and playback."""
import numpy as np

BITS=((np.arange(64)[:,None]>>np.arange(6))&1).astype(np.uint8)
BIT_BYTES=BITS*255
# Live entries first; sentinel is never added to a coordinate.
OFFSETS=np.sort(np.where(BITS,16*np.arange(6,dtype=np.int16),300),axis=1)
X=np.arange(256,dtype=np.int16)[:,None,None]+OFFSETS
X[:,OFFSETS==300]=0
BAD=((X>255).any(-1))
BAD[0,1:]=True
X[BAD]=0
X=X.astype(np.uint8)


def extra(raw,method):
    masks=raw[...,18:24]&63
    if method=="O4-B":
        return BIT_BYTES[masks]
    if method!="O4-X":
        raise ValueError(method)
    base=raw[...,26:27]
    if BAD[base,masks].any():
        raise ValueError("Live coordinate outside 1..255")
    return X[base,masks]


def packed(raw,method):
    if raw.dtype!=np.uint8 or raw.shape[-1]!=512:
        raise ValueError("Expected uint8 RAM histories")
    frames=raw.reshape(*raw.shape[:-1],4,128)
    tail=extra(frames,method).reshape(*raw.shape[:-1],144)
    return np.concatenate((raw,tail),axis=-1)


def encode(obs,method,ablate=False):
    if method=="O1":
        if ablate or obs.shape[-1]!=512:
            raise ValueError("Expected O1")
        return obs
    raw=np.rint(obs*255).astype(np.uint8)
    x=packed(raw,method).astype(np.float32)
    x/=255
    if ablate:
        x[...,512:]=0
    return x
