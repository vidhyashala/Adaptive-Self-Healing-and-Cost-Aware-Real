"""Multi-agent hybrid RL stack for self-optimizing query execution."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ExecutionMemoryGraph:
    """Novel EMG: a lightweight graph memory over execution outcomes.

    Nodes represent workload clusters; edges model transferability between
    decisions under drift/skew conditions.
    """

    def __init__(self, dim: int, capacity: int = 512):
        self.capacity = capacity
        self.embeds = deque(maxlen=capacity)
        self.outcomes = deque(maxlen=capacity)
        self.dim = dim

    def add(self, state: torch.Tensor, reward: float, fail: float) -> None:
        self.embeds.append(state.detach().cpu())
        self.outcomes.append(torch.tensor([reward, fail], dtype=torch.float32))

    def summary(self, query_state: torch.Tensor) -> torch.Tensor:
        if not self.embeds:
            return torch.zeros(4)
        mat = torch.stack(list(self.embeds))
        q = query_state.detach().cpu().unsqueeze(0)
        sim = F.cosine_similarity(mat, q, dim=1)
        topk = torch.topk(sim, k=min(8, len(sim))).indices
        outcomes = torch.stack([self.outcomes[i] for i in topk])
        reward_mean = outcomes[:, 0].mean()
        fail_rate = outcomes[:, 1].mean()
        diversity = sim[topk].std()
        support = torch.tensor(float(len(self.embeds)) / self.capacity)
        return torch.tensor([reward_mean, fail_rate, diversity, support], dtype=torch.float32)


class SharedEncoder(nn.Module):
    def __init__(self, state_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim + 4, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

    def forward(self, state: torch.Tensor, emg_summary: torch.Tensor) -> torch.Tensor:
        x = torch.cat([state, emg_summary], dim=-1)
        return self.net(x)


class AgentHead(nn.Module):
    def __init__(self, hidden: int, n_actions: int):
        super().__init__()
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, n_actions)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.actor(x), self.critic(x)


@dataclass
class StepRecord:
    state: torch.Tensor
    emg: torch.Tensor
    actions: Dict[str, int]
    logits: Dict[str, torch.Tensor]
    qvals: Dict[str, torch.Tensor]
    reward: float


class MARLCoordinator:
    """Hybrid MARL algorithm: actor-critic logits blended with Double-Q targets."""

    def __init__(self, state_dim: int, action_dims: Dict[str, int], lr: float = 1e-3, gamma: float = 0.95):
        self.names = ["planner", "resource", "feedback"]
        self.action_map = {
            "planner": ("join_order", action_dims["join_order"]),
            "resource": ("slots", action_dims["slots"]),
            "feedback": ("execution", action_dims["execution"]),
        }
        self.extra_action = ("pruning", action_dims["pruning"])
        self.gamma = gamma

        self.encoder = SharedEncoder(state_dim)
        self.heads = nn.ModuleDict(
            {
                k: AgentHead(128, n)
                for k, (_, n) in self.action_map.items()
            }
        )
        self.pruning_head = AgentHead(128, action_dims["pruning"])

        self.target_encoder = SharedEncoder(state_dim)
        self.target_heads = nn.ModuleDict(
            {
                k: AgentHead(128, n)
                for k, (_, n) in self.action_map.items()
            }
        )
        self.target_pruning = AgentHead(128, action_dims["pruning"])
        self.sync_targets()

        self.opt = torch.optim.Adam(self.parameters(), lr=lr)
        self.buffer: deque[StepRecord] = deque(maxlen=2048)
        self.emg = ExecutionMemoryGraph(state_dim)

    def parameters(self):
        modules = [self.encoder, self.heads, self.pruning_head]
        for m in modules:
            for p in m.parameters():
                yield p

    def sync_targets(self):
        self.target_encoder.load_state_dict(self.encoder.state_dict())
        for k in self.heads:
            self.target_heads[k].load_state_dict(self.heads[k].state_dict())
        self.target_pruning.load_state_dict(self.pruning_head.state_dict())

    def act(self, state: torch.Tensor, eps: float = 0.1) -> Tuple[Dict[str, int], Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]:
        emg_summary = self.emg.summary(state)
        x = self.encoder(state, emg_summary)
        actions: Dict[str, int] = {}
        logits_dict = {}
        q_dict = {}

        for agent, (action_name, n) in self.action_map.items():
            logits, qvals = self.heads[agent](x)
            logits_dict[action_name] = logits
            q_dict[action_name] = qvals
            if np.random.random() < eps:
                actions[action_name] = int(np.random.randint(0, n))
            else:
                policy = torch.softmax(logits, dim=-1)
                qn = (qvals - qvals.mean())
                blend = 0.65 * policy + 0.35 * torch.softmax(qn, dim=-1)
                actions[action_name] = int(torch.argmax(blend).item())

        p_logits, p_q = self.pruning_head(x)
        logits_dict[self.extra_action[0]] = p_logits
        q_dict[self.extra_action[0]] = p_q
        if np.random.random() < eps:
            actions[self.extra_action[0]] = int(np.random.randint(0, self.extra_action[1]))
        else:
            blend = 0.6 * torch.softmax(p_logits, dim=-1) + 0.4 * torch.softmax(p_q, dim=-1)
            actions[self.extra_action[0]] = int(torch.argmax(blend).item())

        return actions, logits_dict, q_dict, emg_summary

    def store(self, rec: StepRecord, fail: float):
        self.buffer.append(rec)
        self.emg.add(rec.state, rec.reward, fail)

    def learn(self, batch_size: int = 32) -> float:
        if len(self.buffer) < batch_size:
            return 0.0
        idx = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in idx]

        loss = torch.tensor(0.0)
        for rec in batch:
            x = self.encoder(rec.state, rec.emg)
            tx = self.target_encoder(rec.state, rec.emg)
            for agent, (a_name, _) in self.action_map.items():
                logits, q = self.heads[agent](x)
                _, tq = self.target_heads[agent](tx)
                action = rec.actions[a_name]
                adv_target = rec.reward + self.gamma * torch.max(tq).detach()
                q_loss = F.smooth_l1_loss(q[action], adv_target)
                logp = torch.log_softmax(logits, dim=-1)[action]
                policy_loss = -logp * (adv_target - q[action]).detach()
                loss = loss + q_loss + 0.4 * policy_loss

            p_logits, p_q = self.pruning_head(x)
            _, tp_q = self.target_pruning(tx)
            pa = rec.actions["pruning"]
            p_target = rec.reward + self.gamma * torch.max(tp_q).detach()
            loss = loss + F.smooth_l1_loss(p_q[pa], p_target) - 0.35 * torch.log_softmax(p_logits, dim=-1)[pa] * (
                p_target - p_q[pa]
            ).detach()

        loss = loss / batch_size
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(list(self.parameters()), 1.0)
        self.opt.step()
        return float(loss.item())
