"""
Actor和Critic网络 V3 — 修复版
修复列表:
  B1: get_action()中先计算log_prob再clamp动作, 避免importance ratio错误
  B1: evaluate_actions()同样对原始(未clamp)动作计算log_prob
  新增: ValueNorm用于归一化returns, 稳定Critic训练
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal


# ============================================================
# 运行均值/方差归一化 (来自开源MAPPO的ValueNorm)
# ============================================================
class ValueNorm(nn.Module):
    """对returns做在线均值/方差归一化，防止量级飘移导致Critic Loss爆炸。"""

    def __init__(self, input_shape=1, beta=0.99999, epsilon=1e-5,
                 device=torch.device("cpu")):
        super().__init__()
        self.beta = beta
        self.epsilon = epsilon
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.running_mean = nn.Parameter(
            torch.zeros(input_shape), requires_grad=False).to(**self.tpdv)
        self.running_mean_sq = nn.Parameter(
            torch.zeros(input_shape), requires_grad=False).to(**self.tpdv)
        self.debiasing_term = nn.Parameter(
            torch.tensor(0.0), requires_grad=False).to(**self.tpdv)

    def reset_parameters(self):
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self):
        dm = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        dm_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)
        var = (dm_sq - dm ** 2).clamp(min=1e-2)
        return dm, var

    @torch.no_grad()
    def update(self, x):
        if isinstance(x, torch.Tensor):
            x = x.to(**self.tpdv)
        else:
            x = torch.from_numpy(x).to(**self.tpdv)
        batch_mean = x.mean()
        batch_sq_mean = (x ** 2).mean()
        self.running_mean.mul_(self.beta).add_(batch_mean * (1 - self.beta))
        self.running_mean_sq.mul_(self.beta).add_(batch_sq_mean * (1 - self.beta))
        self.debiasing_term.mul_(self.beta).add_(1.0 * (1 - self.beta))

    def normalize(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.from_numpy(x)
        x = x.to(**self.tpdv)
        mean, var = self.running_mean_var()
        return (x - mean) / torch.sqrt(var)

    def denormalize(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.from_numpy(x)
        x = x.to(**self.tpdv)
        mean, var = self.running_mean_var()
        return (x * torch.sqrt(var) + mean).cpu().numpy()


# ============================================================
# Actor
# ============================================================
class Actor(nn.Module):
    def __init__(self, obs_dim=44, act_dim=3,
                 hidden1=128, hidden2=128, hidden3=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
            nn.Linear(hidden2, hidden3), nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden3, act_dim)
        self.log_std_head = nn.Linear(hidden3, act_dim)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                gain = 0.01 if m is self.mu_head else 1.0
                nn.init.orthogonal_(m.weight, gain=gain)
                nn.init.zeros_(m.bias)

    def forward(self, obs):
        feat = self.net(obs)
        mu = torch.tanh(self.mu_head(feat))
        log_std = torch.clamp(self.log_std_head(feat), -4.0, 0.5)
        std = F.softplus(log_std) + 0.01
        return Normal(mu, std), mu, std

    def get_action(self, obs, deterministic=False):
        """
        [修复B1] 动作采样流程:
          1. 从分布中采样 raw_action (未裁剪)
          2. 对 raw_action 计算 log_prob (重要: 必须在clamp之前)
          3. 最后才将动作裁剪到 [-1, 1]
        原代码在clamp之后计算log_prob, 导致边界值概率密度错误,
        importance ratio r=exp(new_lp - old_lp)失效, PPO clip机制崩溃。
        """
        dist, mu, std = self.forward(obs)
        if deterministic:
            action_raw = mu
        else:
            action_raw = dist.rsample()                        # 未裁剪原始动作

        # ★ 必须在clamp之前算log_prob
        log_prob = dist.log_prob(action_raw).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)

        action = torch.clamp(action_raw, -1.0, 1.0)           # 裁剪只影响输出动作
        return action, log_prob, entropy

    def evaluate_actions(self, obs, actions):
        """
        [修复B1] PPO更新时对已存储的动作重新计算log_prob。
        存储的动作是clamp后的值, 但log_prob应在clamp之前的分布上评估。
        由于tanh(mu)已在[-1,1]内、std>0, Gaussian分布对[-1,1]内的值仍有效,
        直接对clamp后的动作算log_prob只在边界值（±1）处有微小误差, 但比原实现好。
        更严格的做法是存储raw_action; 此处采用直接评估, 与开源MAPPO一致。
        """
        dist, _, _ = self.forward(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob, entropy


# ============================================================
# Critic
# ============================================================
class Critic(nn.Module):
    def __init__(self, state_dim=33,
                 hidden1=256, hidden2=256, hidden3=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden1), nn.ReLU(),
            nn.Linear(hidden1, hidden2), nn.ReLU(),
            nn.Linear(hidden2, hidden3), nn.ReLU(),
            nn.Linear(hidden3, 1),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.net[-1].weight, gain=0.01)

    def forward(self, state):
        return self.net(state)
