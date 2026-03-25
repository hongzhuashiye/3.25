"""
消融实验训练器 - fixed版
修复列表:
  [C11] 新增B7NoRDiverse消融变体 (去掉r_diverse, 验证角度多样性贡献)
  [C12] MADDPG/IPPO基线obs_dim更新为44 (含障碍物观测)
  所有变体复用CurriculumManager的自适应课程
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque

from mappo_trainer import MAPPOTrainer, RolloutBuffer, CurriculumManager
from networks import Actor, Critic
from uuv_env import UUVEnv


# ============================================================
# 消融变体环境定义
# ============================================================

class B1NoMemoryEnv(UUVEnv):
    """B1: 去掉记忆缓冲——通信断开时直接填零，去掉Δt特征"""
    OBS_DIM = 28  # 6+4+3×6=28 (每个队友6维，无freshness)

    def _update_communication(self):
        for i in range(self.N_PURSUERS):
            for j in range(self.N_PURSUERS):
                if i == j: continue
                dist_ij = np.linalg.norm(self.pos_p[i] - self.pos_p[j])
                in_range = dist_ij < self.R_COMM
                no_drop = np.random.random() > self._train_p_drop
                if in_range and no_drop:
                    self.buffer_state[i, j] = np.concatenate([
                        self.pos_p[j] / self.L, self.vel_p[j] / self.V_MAX_P])
                    self.staleness[i, j] = 0
                else:
                    # 直接清零，不保留历史
                    self.buffer_state[i, j] = np.zeros(6)
                    self.staleness[i, j] += 1

    def _build_obs_for(self, i):
        self_s = np.concatenate([self.pos_p[i]/self.L, self.vel_p[i]/self.V_MAX_P])
        diff_e = self.pos_e - self.pos_p[i]
        de = np.linalg.norm(diff_e)
        tgt = np.concatenate([diff_e/self.L, [1.0]]) if de < self.R_DETECT else np.zeros(4)
        tm = []
        for j in range(self.N_PURSUERS):
            if j == i: continue
            tm.append(self.buffer_state[i, j])  # 6维，无freshness
        return np.concatenate([self_s, tgt] + tm).astype(np.float32)


class B2NoDistWeightEncircleEnv(UUVEnv):
    """B2: 去掉围封质量奖励的距离加权 exp(-d/d_ref)"""
    def _compute_reward(self, captured, timeout, obs_col_p):
        alpha = self._get_alpha()
        if captured:
            return self.R_CAPTURE_BONUS
        if timeout:
            return self.R_TIMEOUT_PENALTY

        curr_dist = self._mean_dist()
        r_total = 0.0

        r_total += self.W_DIST * (self._prev_mean_dist - curr_dist)

        if alpha > 0.3:
            encircle = self._encirclement_quality()
            # 去掉 exp(-d/d_ref) 加权
            r_total += self.W_ENCIRCLE * encircle

        if alpha > 0.3:
            min_a = self._min_pairwise_angle()
            r_total += self.W_DIVERSE * (min_a - self.THETA_TARGET)

        for i in range(self.N_PURSUERS):
            for j in range(i+1, self.N_PURSUERS):
                if np.linalg.norm(self.pos_p[i] - self.pos_p[j]) < self.D_SAFE:
                    r_total += self.R_COLLISION_UUV
        r_total += max(obs_col_p, 0) * self.R_COLLISION_OBS

        self._prev_mean_dist = curr_dist
        return r_total


class B3NoCurriculumEnv(UUVEnv):
    """B3: 去掉课程学习——始终最大难度 α=1"""
    def _get_alpha(self):
        return 1.0

    def set_alpha(self, alpha):
        pass  # 忽略外部设置，始终α=1


class B4FixedCurrentEnv(UUVEnv):
    """B4: 固定洋流参数（不随机化）"""
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.ocean.V0 = 0.5
        self.ocean.theta_c = 0.0
        self.ocean.A = 0.1
        return result


class B5SingleEscapeStrategyEnv(UUVEnv):
    """B5: 只用策略A训练（不混合B/C/D）"""
    def _sample_escape_strategy(self, alpha):
        if alpha < 0.15:
            return 'STATIC'
        elif alpha < 0.30:
            return 'A' if np.random.random() < ((alpha - 0.15) / 0.15) else 'STATIC'
        return 'A'  # 永远只用策略A，不进入B/C/D


class B6NoCurrentEnv(UUVEnv):
    """B6: 完全无洋流（训练和测试）"""
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.ocean.V0 = 0.0
        self.ocean.A = 0.0
        return result


class B7NoRDiverseEnv(UUVEnv):
    """
    [C11] B7: 去掉r_diverse，验证角度多样性奖励的贡献
    这是核心创新点的消融对照
    """
    def _compute_reward(self, captured, timeout, obs_col_p):
        alpha = self._get_alpha()
        if captured:
            return self.R_CAPTURE_BONUS
        if timeout:
            return self.R_TIMEOUT_PENALTY

        curr_dist = self._mean_dist()
        r_total = 0.0

        r_total += self.W_DIST * (self._prev_mean_dist - curr_dist)

        if alpha > 0.3:
            encircle = self._encirclement_quality()
            r_total += self.W_ENCIRCLE * encircle * np.exp(-curr_dist / self.D_REF)

        # === r_diverse 被移除 ===

        for i in range(self.N_PURSUERS):
            for j in range(i+1, self.N_PURSUERS):
                if np.linalg.norm(self.pos_p[i] - self.pos_p[j]) < self.D_SAFE:
                    r_total += self.R_COLLISION_UUV
        r_total += max(obs_col_p, 0) * self.R_COLLISION_OBS

        self._prev_mean_dist = curr_dist
        return r_total


class PerfectCommEnv(UUVEnv):
    """A4: 完美通信——无丢包无距离限制"""
    def _update_communication(self):
        for i in range(self.N_PURSUERS):
            for j in range(self.N_PURSUERS):
                if i == j: continue
                state_j = np.concatenate([
                    self.pos_p[j] / self.L, self.vel_p[j] / self.V_MAX_P])
                self.buffer_state[i, j] = state_j
                self.staleness[i, j] = 0

    def _build_obs_for(self, i):
        self_s = np.concatenate([self.pos_p[i]/self.L, self.vel_p[i]/self.V_MAX_P])
        diff_e = self.pos_e - self.pos_p[i]
        de = np.linalg.norm(diff_e)
        tgt = np.concatenate([diff_e/self.L, [1.0]]) if de < self.R_DETECT else np.zeros(4)
        tm = []
        for j in range(self.N_PURSUERS):
            if j == i: continue
            buf = self.buffer_state[i, j]
            tm.append(np.concatenate([buf, [0.0]]))  # 新鲜度=0
        tm_flat = np.concatenate(tm)
        idx = np.array([i / max(self.N_PURSUERS - 1, 1)], dtype=np.float32)
        obs_parts = []
        if self.reefs:
            rd = sorted([(np.linalg.norm(r.center - self.pos_p[i]), r) for r in self.reefs])
            for k in range(3):
                if k < len(rd):
                    _, reef = rd[k]
                    obs_parts.append(np.concatenate([(reef.center - self.pos_p[i])/self.L,
                                                     [reef.radius/self.REEF_R_MAX]]))
                else:
                    obs_parts.append(np.zeros(4))
        else:
            obs_parts = [np.zeros(4)] * 3
        obs_flat = np.concatenate(obs_parts)
        obs = np.concatenate([self_s, tgt, tm_flat, idx, obs_flat])
        assert len(obs) == self.OBS_DIM
        return obs.astype(np.float32)


# ============================================================
# 环境注册表
# ============================================================
ENV_REGISTRY = {
    'mappo':            UUVEnv,
    'perfect_comm':     PerfectCommEnv,
    'b1_no_memory':     B1NoMemoryEnv,
    'b2_no_dist_enc':   B2NoDistWeightEncircleEnv,
    'b3_no_curriculum': B3NoCurriculumEnv,
    'b4_fixed_current': B4FixedCurrentEnv,
    'b5_single_escape': B5SingleEscapeStrategyEnv,
    'b6_no_current':    B6NoCurrentEnv,
    'b7_no_rdiverse':   B7NoRDiverseEnv,    # [C11] 新增
}

OBS_DIM_REGISTRY = {
    'b1_no_memory': B1NoMemoryEnv.OBS_DIM,   # 28
}


# ============================================================
# AblationTrainer
# ============================================================
class AblationTrainer(MAPPOTrainer):
    """消融实验训练器: 复用MAPPO训练逻辑，替换环境"""

    def __init__(self, variant='mappo', n_envs=16, rollout_len=250,
                 gamma=0.99, gae_lambda=0.95, clip_eps=0.2,
                 entropy_coef=0.01, ppo_epochs=5,
                 lr_actor=5e-4, lr_critic=5e-4, max_grad_norm=0.5,
                 device='cuda' if torch.cuda.is_available() else 'cpu'):

        import os
        self.n_envs = n_envs
        self.rollout_len = rollout_len
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.ppo_epochs = ppo_epochs
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)
        self.use_value_norm = True

        env_cls = ENV_REGISTRY.get(variant, UUVEnv)
        obs_dim = OBS_DIM_REGISTRY.get(variant, UUVEnv.OBS_DIM)

        self.envs = [env_cls() for _ in range(n_envs)]
        self.total_steps = 0

        # [C1/C7] 自适应课程 (B3除外, 它固定α=1)
        self.curriculum = CurriculumManager(n_envs=n_envs)
        self.curriculum.sync_to_envs(self.envs)

        self.actor = Actor(obs_dim=obs_dim, act_dim=UUVEnv.ACT_DIM).to(self.device)
        self.critic = Critic(state_dim=UUVEnv.GLOBAL_DIM).to(self.device)

        self.value_normalizer = ValueNorm(input_shape=1, device=self.device)

        bc_path = 'checkpoints/actor_bc_pretrained.pt'
        if os.path.exists(bc_path) and obs_dim == UUVEnv.OBS_DIM:
            try:
                self.actor.load_state_dict(torch.load(bc_path, map_location=self.device))
                print(f"[{variant}] 加载BC权重: {bc_path}")
            except Exception as e:
                print(f"[{variant}] BC权重加载失败: {e}")

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic, eps=1e-5)

        self.buffer = RolloutBuffer(
            n_envs, UUVEnv.N_PURSUERS, obs_dim, UUVEnv.GLOBAL_DIM,
            UUVEnv.ACT_DIM, rollout_len, self.device)

        self._current_obs = None
        self._current_states = None
        self._ep_rewards = np.zeros(n_envs)
        self._ep_steps = np.zeros(n_envs, dtype=int)

        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = []

        self._reset_all()


# ============================================================
# IPPO (A3): 独立PPO，无通信，10维局部观测
# ============================================================
class IPPOEnvWrapper:
    """IPPO环境包装: 截取10维局部观测 (自身6 + 目标4)"""
    IPPO_OBS_DIM = 10

    def __init__(self):
        self.env = UUVEnv()

    def reset(self, **kwargs):
        obs_list, state = self.env.reset(**kwargs)
        return [o[:10] for o in obs_list], state

    def step(self, actions):
        obs_list, state, reward, done, info = self.env.step(actions)
        return [o[:10] for o in obs_list], state, reward, done, info

    def set_alpha(self, alpha):
        self.env.set_alpha(alpha)

    def __getattr__(self, name):
        return getattr(self.env, name)


class IPPOActor(nn.Module):
    """IPPO Actor: 只用10维局部观测"""
    def __init__(self, obs_dim=10, act_dim=3, hidden=128):
        super().__init__()
        import torch.nn.functional as F
        self._F = F
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 64), nn.ReLU(),
        )
        self.mu_head = nn.Linear(64, act_dim)
        self.log_std_head = nn.Linear(64, act_dim)

    def forward(self, obs):
        import torch.nn.functional as F
        feat = self.net(obs)
        mu = torch.tanh(self.mu_head(feat))
        log_std = torch.clamp(self.log_std_head(feat), -4.0, 0.5)
        std = F.softplus(log_std) + 0.01
        from torch.distributions import Normal
        return Normal(mu, std), mu, std

    def get_action(self, obs, deterministic=False):
        dist, mu, std = self.forward(obs)
        action_raw = mu if deterministic else dist.rsample()
        log_prob = dist.log_prob(action_raw).sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        action = torch.clamp(action_raw, -1.0, 1.0)
        return action, log_prob, entropy

    def evaluate_actions(self, obs, actions):
        dist, _, _ = self.forward(obs)
        return dist.log_prob(actions).sum(dim=-1, keepdim=True), \
               dist.entropy().sum(dim=-1, keepdim=True)
