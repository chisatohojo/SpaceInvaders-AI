from copy import deepcopy

import numpy as np
import torch
from torch import nn
from .common import settings_for, DEFAULT_GAMMA

torch.set_num_threads(1)


def epsilon(step):
    return 1.0 - 0.95 * min(1.0, step / 500000)


@torch.no_grad()
def targets(rewards, terminal, target_q, online_q=None, gamma=DEFAULT_GAMMA):
    if online_q is None:
        value = target_q.amax(1)
    else:
        selected = online_q.argmax(1, keepdim=True)
        value = target_q.gather(1, selected).squeeze(1)
    return rewards + gamma * (1.0-terminal) * value


def successors(new, terminated, truncated, infos):
    done = terminated | truncated
    if not done.any():
        return new
    result = new.copy()
    for i in np.flatnonzero(done):
        if not infos["_final_obs"][i]:
            raise RuntimeError("SAME_STEP requires final_obs")
        result[i] = infos["final_obs"][i]
    return result


class Buffer:
    def __init__(self, capacity=100000, observation="O1",width=None):
        self.capacity = capacity
        self.total = 0
        width = width or settings_for(observation)["layers"][0]
        state = ((width,), np.uint8 if observation=="O1" else np.float32)
        self.data = [np.zeros((capacity, *shape), dtype=dtype) for shape, dtype in
                     [state, ((), np.int64), ((), np.float32), state, ((), np.float32)]]

    def append(self, obs, a, r, nxt, terminal):
        idx = (self.total+np.arange(len(a))) % self.capacity
        # Derive storage type from the array so original Phase 2.0 checkpoints still work.
        if self.data[0].dtype == np.uint8:
            obs, nxt = np.rint(obs*255), np.rint(nxt*255)
        for dest, src in zip(self.data, (obs, a, r, nxt, terminal)):
            dest[idx] = src
        self.total += len(a)

    def batch(self, rng):
        idx = rng.integers(0, min(self.total, self.capacity), size=32)
        s, a, r, ns, end = [torch.from_numpy(v[idx]) for v in self.data]
        if s.dtype==torch.uint8:
            s,ns = s.float().div_(255),ns.float().div_(255)
        return s, a, r, ns, end


def objective(pred,y,loss_id):
    from .common import LOSSES
    beta=LOSSES[loss_id or "L0"]["beta"]
    if beta is None:
        return nn.functional.mse_loss(pred,y,reduction="mean")
    return nn.functional.smooth_l1_loss(pred,y,beta=beta,reduction="mean")


class Agent:
    @staticmethod
    def network(width):
        return nn.Sequential(nn.Linear(width,128), nn.ReLU(), nn.Linear(128,128),
                             nn.ReLU(), nn.Linear(128,6))

    def __init__(self, seed, double, device="cpu", observation="O1", reward="R0",loss_id=None,gamma=None,width=None,replay=None,lr=None):
        torch.manual_seed(seed)
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.double = double
        self.observation = observation
        self.reward=reward
        self.loss_id=loss_id
        self.gamma=gamma
        self.discount=settings_for(observation,reward,loss_id,gamma)["gamma"]
        self.window=None
        if loss_id is not None or reward!="R0":
            if device!="cpu" or not double:
                raise ValueError("Instrumented experiments require CPU Double DQN")
            from phase22.td import Window
            self.window=Window(loss_id)
        width = width or settings_for(observation)["layers"][0]
        self.online = self.network(width).to(device)
        self.target = deepcopy(self.online).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=settings_for(observation)["lr"] if lr is None else lr, fused=True)
        self.buffer = replay if replay is not None else Buffer(observation=observation)
        self.updates = 0

    @property
    def steps(self):
        return self.buffer.total

    @torch.no_grad()
    def act(self, obs):
        step = self.steps
        values=self.online(torch.from_numpy(obs).to(self.device))
        if self.loss_id and not np.isfinite(values.numpy()).all():
            raise FloatingPointError("Non-finite policy output")
        greedy = values.argmax(dim=1).cpu().numpy()
        threshold = 1 - .95*np.minimum(1, (step+np.arange(len(obs)))/500000)
        return np.where(self.rng.random(len(obs)) < threshold, self.rng.integers(6, size=len(obs)), greedy)

    def sync(self):
        self.target.load_state_dict(self.online.state_dict())

    def update(self):
        s, a, r, ns, terminal, *length = self.buffer.batch(self.rng)
        discount=self.factors[length[0]] if length else self.discount
        if self.device=="cuda":
            s,a,r,ns,terminal = (x.to("cuda", non_blocking=True) for x in (s,a,r,ns,terminal))
        with torch.no_grad():
            y = targets(r, terminal, self.target(ns), self.online(ns) if self.double else None, discount)
        q = self.online(s)
        pred = q.gather(1, a[:,None]).squeeze(1)
        if hasattr(self.buffer,"weighted_loss"):
            loss = self.buffer.weighted_loss(pred,y)
            if getattr(self,"probe",None) and hasattr(self,"measure_raw"):
                self.measure_raw(pred,y,loss)
        else:
            loss = objective(pred,y,self.loss_id)
        if self.loss_id and not np.isfinite(loss.item()):
            raise FloatingPointError(f"Non-finite objective: {loss.item()}")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        probe=getattr(self,"probe",None)
        if probe:
            probe(q.detach(),False)
        try:
            norm=nn.utils.clip_grad_norm_(self.online.parameters(), 10, error_if_nonfinite=True)
        except RuntimeError as exc:
            if self.loss_id and "non-finite" in str(exc):
                raise FloatingPointError(str(exc)) from exc
            raise
        if probe:
            probe(q.detach(),True)
        if self.window is not None:
            self.window.add(pred,y,r,norm.item(),loss.item())
        self.optimizer.step()
        self.updates += 1
        return loss.item(), pred.detach().mean().item()

    def learn(self, obs, actions, rewards, nxt, terminated):
        start = self.buffer.total
        self.buffer.append(obs, actions, rewards, nxt, terminated)
        end = self.buffer.total
        return self.optimize(start,end)

    def optimize(self,start,end):
        stats = [self.update() for _ in range(max(0, start-10000)//4, max(0, end-10000)//4)]
        if end % 10000 == 0:
            self.sync()
        return stats

    def state(self):
        return dict(gamma=self.discount, **({"window":self.window,"reward":self.reward,"loss_id":self.loss_id} if self.window is not None else {}),
                    online=self.online.state_dict(), target=self.target.state_dict(),
                    optimizer=self.optimizer.state_dict(), updates=self.updates, buffer=self.buffer,
                    rng=self.rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state() if self.device=="cuda" else None,
                    epsilon=epsilon(self.steps))

    def restore(self, state):
        if self.discount!=state.get("gamma",DEFAULT_GAMMA):
            raise ValueError("Checkpoint gamma mismatch")
        if self.loss_id!=state.get("loss_id"):
            raise ValueError("Checkpoint loss mismatch")
        if self.reward!=state.get("reward","R0"):
            raise ValueError("Checkpoint reward mismatch")
        self.window=state.get("window")
        self.online.load_state_dict(state["online"])
        self.target.load_state_dict(state["target"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.buffer = state["buffer"]
        self.updates = state["updates"]
        self.rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if self.device=="cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
