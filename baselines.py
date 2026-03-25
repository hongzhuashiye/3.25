"""
A板块对比实验基线方法：
A1. APF（三维人工势场法）
A2. MADDPG（Multi-Agent DDPG）
A3. IPPO（独立PPO，无通信）
A4. 完美通信MAPPO（通信性能上界）
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from collections import deque
import random

from uuv_env import UUVEnv
from networks import Actor, Critic


# ============================================================
# A2: MADDPG
# ============================================================
class MADDPGActor(nn.Module):
    """MADDPG Actor：确定性策略"""
    def __init__(self, obs_dim=31, act_dim=3, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim), nn.Tanh()
        )
    def forward(self, obs):
        return self.net(obs)


class MADDPGCritic(nn.Module):
    """MADDPG Critic：接收全局状态+所有agent动作"""
    def __init__(self, state_dim=33, act_dim=3, n_agents=4, hidden=256):
        super().__init__()
        input_dim = state_dim + act_dim * n_agents
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )
    def forward(self, state, actions_all):
        # state: [B, state_dim], actions_all: [B, N*act_dim]
        x = torch.cat([state, actions_all], dim=-1)
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity=100000):
        self.buf = deque(maxlen=capacity)

    def add(self, obs, state, actions, reward, next_obs, next_state, done):
        self.buf.append((obs, state, actions, reward, next_obs, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, min(batch_size, len(self.buf)))
        obs, states, actions, rewards, next_obs, next_states, dones = zip(*batch)
        return (np.array(obs), np.array(states), np.array(actions),
                np.array(rewards), np.array(next_obs), np.array(next_states),
                np.array(dones, dtype=np.float32))

    def __len__(self):
        return len(self.buf)


class MADDPGTrainer:
    """MADDPG训练器（共享参数版本，与MAPPO公平比较）"""
    def __init__(
        self,
        n_envs=8,
        gamma=0.99,
        tau=0.005,           # 软更新系数
        lr_actor=1e-3,
        lr_critic=1e-3,
        batch_size=256,
        buffer_size=100_000,
        noise_std=0.1,       # 探索噪声
        update_interval=4,   # 每隔多少步更新一次
        warmup_steps=2000,   # 随机探索步数
        device='cuda' if torch.cuda.is_available() else 'cpu',
    ):
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.noise_std = noise_std
        self.update_interval = update_interval
        self.warmup_steps = warmup_steps
        self.device = torch.device(device)
        self.n_envs = n_envs
        self.total_steps = 0

        N = UUVEnv.N_PURSUERS
        obs_dim = UUVEnv.OBS_DIM
        state_dim = UUVEnv.GLOBAL_DIM
        act_dim = UUVEnv.ACT_DIM

        # Actor/Critic（共享参数）
        self.actor = MADDPGActor(obs_dim, act_dim).to(self.device)
        self.actor_target = MADDPGActor(obs_dim, act_dim).to(self.device)
        self.actor_target.load_state_dict(self.actor.state_dict())

        self.critic = MADDPGCritic(state_dim, act_dim, N).to(self.device)
        self.critic_target = MADDPGCritic(state_dim, act_dim, N).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=lr_critic)

        self.replay = ReplayBuffer(buffer_size)
        self.envs = [UUVEnv() for _ in range(n_envs)]

        self.episode_rewards = []
        self.success_rates = []
        self.episode_lengths = []

        # 初始化环境状态
        self._current_obs = None
        self._current_states = None
        self._ep_rewards = np.zeros(n_envs)
        self._reset_all()

    def _reset_all(self):
        obs_list, states_list = [], []
        for env in self.envs:
            obs, state = env.reset(training=True)
            obs_list.append(np.array(obs))
            states_list.append(state)
        self._current_obs = np.array(obs_list)    # [E, N, obs_dim]
        self._current_states = np.array(states_list)  # [E, state_dim]

    @torch.no_grad()
    def _get_actions(self, obs, explore=True):
        """obs: [E, N, obs_dim] → actions: [E, N, act_dim]"""
        E, N, D = obs.shape
        obs_t = torch.FloatTensor(obs.reshape(E*N, D)).to(self.device)
        actions = self.actor(obs_t).cpu().numpy().reshape(E, N, -1)
        if explore:
            noise = np.random.normal(0, self.noise_std, actions.shape)
            actions = np.clip(actions + noise, -1.0, 1.0)
        return actions

    def _soft_update(self, src, tgt):
        for p, p_tgt in zip(src.parameters(), tgt.parameters()):
            p_tgt.data.copy_(self.tau * p.data + (1 - self.tau) * p_tgt.data)

    def _update(self):
        if len(self.replay) < self.batch_size:
            return 0.0, 0.0
        obs, states, actions, rewards, next_obs, next_states, dones = \
            self.replay.sample(self.batch_size)

        E, N = obs.shape[0], UUVEnv.N_PURSUERS
        obs_t = torch.FloatTensor(obs.reshape(-1, UUVEnv.OBS_DIM)).to(self.device)
        next_obs_t = torch.FloatTensor(next_obs.reshape(-1, UUVEnv.OBS_DIM)).to(self.device)
        states_t = torch.FloatTensor(states).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        actions_t = torch.FloatTensor(actions.reshape(E, N * UUVEnv.ACT_DIM)).to(self.device)
        rewards_t = torch.FloatTensor(rewards).to(self.device)
        dones_t = torch.FloatTensor(dones).to(self.device)

        # Critic更新
        with torch.no_grad():
            next_actions = self.actor_target(next_obs_t).reshape(E, N * UUVEnv.ACT_DIM)
            q_next = self.critic_target(next_states_t, next_actions).squeeze(-1)
            q_target = rewards_t + self.gamma * q_next * (1 - dones_t)

        q_pred = self.critic(states_t, actions_t).squeeze(-1)
        critic_loss = F.mse_loss(q_pred, q_target)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_opt.step()

        # Actor更新（最大化Q）
        pred_actions = self.actor(obs_t).reshape(E, N * UUVEnv.ACT_DIM)
        actor_loss = -self.critic(states_t, pred_actions).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_opt.step()

        self._soft_update(self.actor, self.actor_target)
        self._soft_update(self.critic, self.critic_target)
        return actor_loss.item(), critic_loss.item()

    def train(self, total_steps, log_interval=5000, save_interval=100000, save_path='checkpoints_maddpg'):
        import os
        os.makedirs(save_path, exist_ok=True)
        print(f"MADDPG训练开始: total_steps={total_steps}, device={self.device}")

        al_list, cl_list = [], []

        while self.total_steps < total_steps:
            # 执行一步
            explore = self.total_steps < self.warmup_steps
            if explore:
                actions = np.random.uniform(-1, 1, (self.n_envs, UUVEnv.N_PURSUERS, UUVEnv.ACT_DIM))
            else:
                actions = self._get_actions(self._current_obs)

            for e, env in enumerate(self.envs):
                acts = [actions[e, i] for i in range(UUVEnv.N_PURSUERS)]
                next_obs, next_state, reward, done, info = env.step(acts)
                self._ep_rewards[e] += reward

                self.replay.add(
                    self._current_obs[e],
                    self._current_states[e],
                    actions[e],
                    reward * 0.1,  # 与MAPPO一致的reward scale
                    np.array(next_obs),
                    next_state,
                    float(done),
                )

                if done:
                    self.episode_rewards.append(self._ep_rewards[e])
                    self.success_rates.append(float(info['captured']))
                    self.episode_lengths.append(env.step_count)
                    self._ep_rewards[e] = 0
                    env.total_steps = self.total_steps
                    next_obs, next_state = env.reset(training=True)

                self._current_obs[e] = np.array(next_obs)
                self._current_states[e] = next_state

            self.total_steps += self.n_envs

            # 定期更新
            if self.total_steps % self.update_interval == 0 and not explore:
                al, cl = self._update()
                al_list.append(al)
                cl_list.append(cl)

            if self.total_steps % log_interval == 0 and len(self.episode_rewards) > 0:
                recent_n = min(100, len(self.episode_rewards))
                sr = np.mean(self.success_rates[-recent_n:]) * 100
                rew = np.mean(self.episode_rewards[-recent_n:])
                al_m = np.mean(al_list[-50:]) if al_list else 0
                cl_m = np.mean(cl_list[-50:]) if cl_list else 0
                alpha = min(self.total_steps / 5e6, 1.0)
                print(f"[MADDPG] Step:{self.total_steps:>9d} | SR:{sr:>5.1f}% | "
                      f"R:{rew:>8.2f} | α:{alpha:.2f} | ALoss:{al_m:.4f} | CLoss:{cl_m:.4f}")

        torch.save({'actor': self.actor.state_dict(),
                    'critic': self.critic.state_dict(),
                    'total_steps': self.total_steps}, f'{save_path}/final.pt')
        print("MADDPG训练完成！")


# ============================================================
# A3: IPPO（独立PPO，无通信）
# ============================================================
class IPPOActor(nn.Module):
    """IPPO Actor：只用自身状态+目标观测（10维）"""
    def __init__(self, obs_dim=10, act_dim=3, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 64), nn.ReLU(),
        )
        self.mu_head = nn.Linear(64, act_dim)
        self.log_std_head = nn.Linear(64, act_dim)

    def forward(self, obs):
        feat = self.net(obs)
        mu = torch.tanh(self.mu_head(feat))
        log_std = torch.clamp(self.log_std_head(feat), -4.0, 0.5)
        std = F.softplus(log_std) + 0.01
        return torch.distributions.Normal(mu, std), mu, std

    def get_action(self, obs, deterministic=False):
        dist, mu, std = self.forward(obs)
        action = mu if deterministic else torch.clamp(dist.rsample(), -1.0, 1.0)
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        entropy = dist.entropy().sum(-1, keepdim=True)
        return action, log_prob, entropy

    def evaluate_actions(self, obs, actions):
        dist, _, _ = self.forward(obs)
        return dist.log_prob(actions).sum(-1, keepdim=True), dist.entropy().sum(-1, keepdim=True)


class IPPOEnvWrapper:
    """IPPO环境包装器：截取10维局部观测（去掉队友信息）"""
    IPPO_OBS_DIM = 10  # 6(自身) + 4(目标)

    def __init__(self, p_drop=0.0):
        self.env = UUVEnv(p_drop=p_drop)

    def reset(self, **kwargs):
        obs_list, state = self.env.reset(**kwargs)
        # 只保留自身状态(6) + 目标(4)
        return [o[:10] for o in obs_list], state

    def step(self, actions):
        obs_list, state, reward, done, info = self.env.step(actions)
        return [o[:10] for o in obs_list], state, reward, done, info

    def __getattr__(self, name):
        return getattr(self.env, name)


# ============================================================
# A4: 完美通信MAPPO（修改env，通信不受限）
# ============================================================
class PerfectCommEnv(UUVEnv):
    """完美通信版环境：每步所有队友信息都是最新的"""

    def _update_communication(self):
        """覆盖通信更新：强制完美通信（无丢包，无距离限制）"""
        for i in range(self.N_PURSUERS):
            for j in range(self.N_PURSUERS):
                if i == j:
                    continue
                # 始终成功通信
                state_j = np.concatenate([
                    self.pos_p[j] / self.L,
                    self.vel_p[j] / self.V_MAX_P
                ])
                self.buffer_state[i, j] = state_j
                self.staleness[i, j] = 0  # 永远新鲜

    def _build_obs_for(self, i):
        """覆盖观测：Δt_ij/T_stale 始终为0（完全新鲜）"""
        self_state = np.concatenate([
            self.pos_p[i] / self.L,
            self.vel_p[i] / self.V_MAX_P
        ])
        diff_e = self.pos_e - self.pos_p[i]
        dist_e = np.linalg.norm(diff_e)
        if dist_e < self.R_DETECT:
            target_obs = np.concatenate([diff_e / self.L, [1.0]])
        else:
            target_obs = np.zeros(4)

        teammate_obs = []
        for j in range(self.N_PURSUERS):
            if j == i:
                continue
            buf = self.buffer_state[i, j]
            teammate_obs.append(np.concatenate([buf, [0.0]]))  # 新鲜度=0
        teammate_flat = np.concatenate(teammate_obs)
        return np.concatenate([self_state, target_obs, teammate_flat]).astype(np.float32)


# ============================================================
# B板块消融：修改版环境
# ============================================================

class B1NoMemoryEnv(UUVEnv):
    """B1: 去掉记忆缓冲——通信断开时直接填零，不保留历史，去掉Δt特征"""
    OBS_DIM = 28  # 6+4+6×3 (每个队友6维，无freshness)

    def _update_communication(self):
        """通信断开时直接清零（不保留历史）"""
        for i in range(self.N_PURSUERS):
            for j in range(self.N_PURSUERS):
                if i == j:
                    continue
                dist_ij = np.linalg.norm(self.pos_p[i] - self.pos_p[j])
                in_range = dist_ij < self.R_COMM
                no_drop = np.random.random() > self._train_p_drop
                if in_range and no_drop:
                    state_j = np.concatenate([
                        self.pos_p[j] / self.L,
                        self.vel_p[j] / self.V_MAX_P
                    ])
                    self.buffer_state[i, j] = state_j
                    self.staleness[i, j] = 0
                else:
                    # 直接清零，不保留历史
                    self.buffer_state[i, j] = np.zeros(6)
                    self.staleness[i, j] += 1

    def _build_obs_for(self, i):
        self_state = np.concatenate([
            self.pos_p[i] / self.L, self.vel_p[i] / self.V_MAX_P
        ])
        diff_e = self.pos_e - self.pos_p[i]
        dist_e = np.linalg.norm(diff_e)
        target_obs = np.concatenate([diff_e / self.L, [1.0]]) if dist_e < self.R_DETECT else np.zeros(4)

        teammate_obs = []
        for j in range(self.N_PURSUERS):
            if j == i:
                continue
            teammate_obs.append(self.buffer_state[i, j])  # 6维，无freshness
        return np.concatenate([self_state, target_obs] + teammate_obs).astype(np.float32)


class B2NoDistWeightEncircleEnv(UUVEnv):
    """B2: 去掉围封质量奖励的距离加权"""
    def _compute_reward(self, captured, timeout):
        if captured:
            return self.R_CAPTURE_BONUS
        if timeout:
            return self.R_TIMEOUT_PENALTY
        curr_dist = self._mean_dist()
        r_dist = self.W_DIST * (self._prev_mean_dist - curr_dist)
        # 去掉exp(-d/d_ref)加权
        encircle = self._encirclement_quality()
        r_encircle = self.W_ENCIRCLE * encircle   # 不乘距离衰减
        r_collision = 0.0
        for i in range(self.N_PURSUERS):
            for j in range(i + 1, self.N_PURSUERS):
                if np.linalg.norm(self.pos_p[i] - self.pos_p[j]) < self.D_SAFE:
                    r_collision += self.R_COLLISION
        self._prev_mean_dist = curr_dist
        return r_dist + r_encircle + r_collision


class B3NoCurriculumEnv(UUVEnv):
    """B3: 去掉课程学习——从一开始就用最大难度"""
    def _get_alpha(self):
        return 1.0  # 始终最大难度


class B4FixedCurrentEnv(UUVEnv):
    """B4: 固定洋流参数（不随机化）"""
    def reset(self, **kwargs):
        # 先调父类reset
        result = super().reset(**kwargs)
        # 强制固定洋流参数
        self.ocean.V0 = 0.5
        self.ocean.theta_c = 0.0
        self.ocean.A = 0.1
        return result


class B5SingleEscapeStrategyEnv(UUVEnv):
    """B5: 只用策略A训练（不混合B/C）"""
    def _sample_escape_strategy(self, alpha):
        return 'A'  # 永远只用策略A


class B6NoCurrentEnv(UUVEnv):
    """B6: 完全无洋流（训练和测试）"""
    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        self.ocean.V0 = 0.0
        self.ocean.A = 0.0
        return result
