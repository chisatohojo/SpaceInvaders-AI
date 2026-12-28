"""Last decision frames, ordered from oldest to newest, per independent lane."""
import numpy as np


def initial(obs,length):
    return np.concatenate([obs]*length,axis=-1)


def advance(history,obs):
    return np.concatenate((history[...,128:],obs),axis=-1)


def transition(history,final_obs,reset_obs,done):
    successor=advance(history,final_obs)
    if not done.any():
        return successor,successor
    live=successor.copy()
    live[done]=initial(reset_obs[done],history.shape[-1]//128)
    return successor,live
