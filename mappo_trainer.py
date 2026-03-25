"""
MAPPO训练器 - fixed版
修复列表:
  [C1/C7] 课程学习: 改为自适应SR滑动窗口驱动, 支持升级/降级/冷却
  [C10]   entropy系数: 改为固定0.01 (对照文档超参表)
  新增: CurriculumManager统一管理所有env的课程状态
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
from collections import deque

from networks import Actor, Critic, ValueNorm
from uuv_env import UUVEnv


# ============================================================
# [C1/C7] 自适应课程管理器
# ============================================================
class CurriculumManager:
    """
    统一管理所有并行env的课程难度
    基于滑动窗口SR驱动:
      SR >= 0.7: alpha += 0.02, 冷却200ep
      SR <= 0.3: alpha -= 0.01, 下界max(alpha_max/2, 0)
    """
    def __init__(self, n_envs,
                 sr_up=0.7, sr_down=0.3,
                 alpha_step_up=0.02, alpha_step_down=0.01,
                 cooldown=200, window=100):
        self.n_envs = n_envs
        self.sr_up = sr_up
        self.sr_down = sr_down
        self.alpha_step_up = alpha_step_up
        self.alpha_step_down = alpha_step_down
        self.cooldown = cooldown
        self.window = window

        self._alpha = 0.0
        self._alpha_max = 0.0
        self._cooldown_remaining = 0
        self._ep_since_last_check = 0

        # 滑动窗口
        self._sr_window = deque(maxlen=window)

    def record_episode(self, success: bool):
        """每个episode结束时调用"""
        self._sr_window.append(float(success))
        self._ep_since_last_check += 1

    def maybe_update(self):
        """
        当窗口积累足够数据时尝试更新alpha
        返回: (alpha, event_str)
        """
        if len(self._sr_window) < self.window:
            return self._alpha, 'insufficient_data'

        recent_sr = np.mean(self._sr_window)
        event = 'stable'

        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return self._alpha, f'cooldown({self._cooldown_remaining})'

        if recent_sr >= self.sr_up:
            new_alpha = min(self._alpha + self.alpha_step_up, 1.0)
            if new_alpha > self._alpha:
                self._alpha = new_alpha
                self._alpha_max = max(self._alpha_max, self._alpha)
                self._cooldown_remaining = self.cooldown
                event = f'UPGRADE→{self._alpha:.3f} (SR={recent_sr:.2f})'
        elif recent_sr <= self.sr_down:
            alpha_min = max(self._alpha_max / 2.0, 0.0)
            new_alpha = max(self._alpha - self.alpha_step_down, alpha_min)
            if new_alpha < self._alpha:
                self._alpha = new_alpha
                event = f'DOWNGRADE→{self._alpha:.3f} (SR={recent_sr:.2f})'

        return self._alpha, event

    @property
    def alpha(self):
        return self._alpha

    @property
    def recent_sr(self):
        if len(self._sr_window) == 0:
            return 0.0
        return float(np.mean(self._sr_window))

    def sync_to_envs(self, envs):
        """将当前alpha同步到所有env"""
        for env in envs:
            env.set_alpha(self._alpha)

    def state_dict(self):
        return {
            'alpha': self._alpha,
            'alpha_max': self._alpha_max,
            'cooldown_remaining': self._cooldown_remaining,
            'sr_window': list(self._sr_window),
        }

    def load_state_dict(self, d):
        self._alpha = d['alpha']
        self._alpha_max = d['alpha_max']
        self._cooldown_remaining = d['cooldown_remaining']
        self._sr_window = deque(d['sr_window'], maxlen=self.window)


# ============================================================
# RolloutBuffer
# ============================================================
class RolloutBuffer:
    def __init__(self, n_envs, n_agents, obs_dim, state_dim,
                 act_dim, rollout_len, device):
        self.n_envs = n_envs
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.rollout_len = rollout_len
        self.device = device
        self.ptr = 0
        self._allocate()

    def _allocate(self):
        T, E, N = self.rollout_len, self.n_envs, self.n_agents
        self.obs = np.zeros((T, E, N, self.obs_dim), dtype=np.float32)
        self.states = np.zeros((T, E, self.state_dim), dtype=np.float32)
        self.actions = np.zeros((T, E, N, self.act_dim), dtype=np.float32)
        self.log_probs = np.zeros((T, E, N), dtype=np.float32)
        self.rewards = np.zeros((T, E), dtype=np.float32)
        self.dones = np.zeros((T, E), dtype=np.float32)
        self.values = np.zeros((T, E), dtype=np.float32)
        self.last_values = np.zeros((E,), dtype=np.float32)

    def add(self, obs, states, actions, log_probs, rewards, dones, values):
        t = self.ptr
        self.obs[t] = obs
        self.states[t] = states
        self.actions[t] = actions
        self.log_probs[t] = log_probs
        self.rewards[t] = rewards
        self.dones[t] = dones
        self.values[t] = values
        self.ptr += 1

    def is_full(self):
        return self.ptr >= self.rollout_len

    def reset(self):
        self.ptr = 0

    def compute_gae(self, gamma=0.99, gae_lambda=0.95):
        T, E = self.rollout_len, self.n_envs
        advantages = np.zeros((T, E), dtype=np.float32)
        last_gae = np.zeros(E, dtype=np.float32)

        for t in reversed(range(T)):
            next_value = self.last_values if t == T - 1 else self.values[t + 1]
            mask = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * mask - self.values[t]
            last_gae = delta + gamma * gae_lambda * mask * last_gae
            advantages[t] = last_gae

        returns = advantages + self.values
        return advantages, returns

    def get_tensors(self, gamma=0.99, gae_lambda=0.95):
        advantages, returns = self.compute_gae(gamma, gae_lambda)
        T, E, N = self.rollout_len, self.n_envs, self.n_agents
        dev = self.device

        obs = torch.FloatTensor(self.obs.reshape(T * E, N, self.obs_dim)).to(dev)
        states = torch.FloatTensor(self.states.reshape(T * E, self.state_dim)).to(dev)
        actions = torch.FloatTensor(self.actions.reshape(T * E, N, self.act_dim)).to(dev)
        log_probs = torch.FloatTensor(self.log_probs.reshape(T * E, N)).to(dev)
        old_values = torch.FloatTensor(self.values.reshape(T * E)).to(dev)
        adv = torch.FloatTensor(advantages.reshape(T * E)).to(dev)
        ret = torch.FloatTensor(returns.reshape(T * E)).to(dev)

        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        return obs, states, actions, log_probs, old_values, adv, ret


# ============================================================
# MAPPOTrainer
# ============================================================
class MAPPOTrainer:
    def __init__(
        self,
        n_envs=16,
        rollout_len=250,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        entropy_coef=0.01,       # [C10] 固定0.01，对照文档超参表
        ppo_epochs=5,
        lr_actor=5e-4,
        lr_critic=5e-4,
        max_grad_norm=0.5,
        use_value_norm=True,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    ):
        self.n_envs = n_envs
        self.rollout_len = rollout_len
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef   # [C10] 不再衰减
        self.ppo_epochs = ppo_epochs
        self.max_grad_norm = max_grad_norm
        self.use_value_norm = use_value_norm
        self.device = torch.device(device)

        self.envs = [UUVEnv() for _ in range(n_envs)]
        self.total_steps = 0

        # [C1/C7] 自适应课程管理器
        self.curriculum = CurriculumManager(n_envs=n_envs)

        # 网络
        self.actor = Actor(obs_dim=UUVEnv.OBS_DIM, act_dim=UUVEnv.ACT_DIM).to(self.device)
        self.critic = Critic(state_dim=UUVEnv.GLOBAL_DIM).to(self.device)

        if self.use_value_norm:
            self.value_normalizer = ValueNorm(input_shape=1, device=self.device)
        else:
            self.value_normalizer = None

        # 加载BC预训练权重
        bc_path = 'checkpoints/actor_bc_pretrained.pt'
        if os.path.exists(bc_path):
            self.actor.load_state_dict(torch.load(bc_path, map_location=self.device))
            print(f">>> 已加载BC预训练权重: {bc_path}")
        else:
            print(f">>> 未找到BC权重({bc_path}), 随机初始化")

        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic, eps=1e-5)

        self.buffer = RolloutBuffer(
            n_envs, UUVEnv.N_PURSUERS, UUVEnv.OBS_DIM, UUVEnv.GLOBAL_DIM,
            UUVEnv.ACT_DIM, rollout_len, self.device)

        self._current_obs = None
        self._current_states = None
        self._ep_rewards = np.zeros(n_envs)
        self._ep_steps = np.zeros(n_envs, dtype=int)

        self.episode_rewards = []
        self.episode_lengths = []
        self.success_rates = []

        # 初始化: alpha=0, 同步到所有env
        self.curriculum.sync_to_envs(self.envs)
        self._reset_all()

    def _reset_all(self):
        obs_list, states_list = [], []
        for env in self.envs:
            obs, state = env.reset(training=True)
            obs_list.append(obs)
            states_list.append(state)
        self._current_obs = np.array(obs_list, dtype=np.float32)
        self._current_states = np.array(states_list, dtype=np.float32)

    # --------------------------------------------------------
    # 数据采集
    # --------------------------------------------------------
    @torch.no_grad()
    def _collect_step(self):
        E, N = self.n_envs, UUVEnv.N_PURSUERS
        obs_t = torch.FloatTensor(
            self._current_obs.reshape(E * N, -1)).to(self.device)
        actions_raw, log_probs_raw, _ = self.actor.get_action(obs_t)
        actions_np = actions_raw.cpu().numpy().reshape(E, N, -1)
        log_probs_np = log_probs_raw.cpu().numpy().reshape(E, N)

        states_t = torch.FloatTensor(self._current_states).to(self.device)
        values_raw = self.critic(states_t).squeeze(-1)

        if self.use_value_norm:
            values_np = self.value_normalizer.denormalize(
                values_raw.unsqueeze(-1)).squeeze(-1)
        else:
            values_np = values_raw.cpu().numpy()

        next_obs_list, next_states_list = [], []
        rewards = np.zeros(E)
        dones = np.zeros(E)

        for e, env in enumerate(self.envs):
            acts = [actions_np[e, i] for i in range(N)]
            obs, state, reward, done, info = env.step(acts)
            next_obs_list.append(obs)
            next_states_list.append(state)
            rewards[e] = reward
            dones[e] = float(done)
            self._ep_rewards[e] += reward
            self._ep_steps[e] += 1

            if done:
                self.episode_rewards.append(self._ep_rewards[e])
                self.episode_lengths.append(self._ep_steps[e])
                success = float(info['captured'])
                self.success_rates.append(success)

                # [C1/C7] 向课程管理器记录结果
                self.curriculum.record_episode(bool(info['captured']))

                self._ep_rewards[e] = 0
                self._ep_steps[e] = 0
                obs_r, state_r = env.reset(training=True)
                next_obs_list[-1] = obs_r
                next_states_list[-1] = state_r

        self.buffer.add(
            self._current_obs, self._current_states,
            actions_np, log_probs_np, rewards, dones, values_np)
        self._current_obs = np.array(next_obs_list, dtype=np.float32)
        self._current_states = np.array(next_states_list, dtype=np.float32)
        self.total_steps += E

    def _collect_rollout(self):
        self.buffer.reset()
        for _ in range(self.rollout_len):
            self._collect_step()

        states_t = torch.FloatTensor(self._current_states).to(self.device)
        with torch.no_grad():
            last_vals_raw = self.critic(states_t).squeeze(-1)
            if self.use_value_norm:
                self.buffer.last_values = self.value_normalizer.denormalize(
                    last_vals_raw.unsqueeze(-1)).squeeze(-1)
            else:
                self.buffer.last_values = last_vals_raw.cpu().numpy()

    # --------------------------------------------------------
    # 参数更新
    # --------------------------------------------------------
    def _update(self):
        obs, states, actions, old_lp, old_values, advantages, returns = \
            self.buffer.get_tensors(self.gamma, self.gae_lambda)

        T_E = obs.shape[0]
        N = UUVEnv.N_PURSUERS

        obs_flat = obs.view(T_E * N, -1)
        actions_flat = actions.view(T_E * N, -1)
        old_lp_flat = old_lp.view(T_E * N, 1)
        adv_exp = advantages.unsqueeze(1).expand(T_E, N).reshape(T_E * N, 1)

        if self.use_value_norm:
            self.value_normalizer.update(returns.unsqueeze(-1))
            returns_norm = self.value_normalizer.normalize(
                returns.unsqueeze(-1)).squeeze(-1)
        else:
            returns_norm = returns

        bs_actor = max(64, T_E * N // 8)
        bs_critic = max(64, T_E // 8)
        a_losses, c_losses = [], []

        for _ in range(self.ppo_epochs):
            # Actor update
            idx = torch.randperm(T_E * N)
            for start in range(0, T_E * N, bs_actor):
                mb = idx[start: start + bs_actor]
                new_lp, entropy = self.actor.evaluate_actions(
                    obs_flat[mb], actions_flat[mb])
                ratio = torch.exp(new_lp - old_lp_flat[mb])
                s1 = ratio * adv_exp[mb]
                s2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_exp[mb]
                a_loss = (-torch.min(s1, s2).mean()
                          - self.entropy_coef * entropy.mean())
                self.actor_optimizer.zero_grad()
                a_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()
                a_losses.append(a_loss.item())

            # Critic update (with value clipping)
            idx_c = torch.randperm(T_E)
            for start in range(0, T_E, bs_critic):
                mb = idx_c[start: start + bs_critic]
                v_pred = self.critic(states[mb]).squeeze(-1)

                ret_target = returns_norm[mb] if self.use_value_norm else returns[mb]

                old_v = old_values[mb]
                if self.use_value_norm:
                    old_v_norm = self.value_normalizer.normalize(old_v.unsqueeze(-1)).squeeze(-1)
                    v_pred_clipped = old_v_norm + (v_pred - old_v_norm).clamp(
                        -self.clip_eps, self.clip_eps)
                else:
                    v_pred_clipped = old_v + (v_pred - old_v).clamp(
                        -self.clip_eps, self.clip_eps)

                loss_unclipped = (v_pred - ret_target) ** 2
                loss_clipped = (v_pred_clipped - ret_target) ** 2
                c_loss = torch.max(loss_unclipped, loss_clipped).mean()

                self.critic_optimizer.zero_grad()
                c_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()
                c_losses.append(c_loss.item())

        return np.mean(a_losses), np.mean(c_losses)

    # --------------------------------------------------------
    # 训练主循环
    # --------------------------------------------------------
    def train(self, total_train_steps, log_interval=10,
              save_interval=100, save_path='checkpoints'):
        os.makedirs(save_path, exist_ok=True)
        update_count = 0
        steps_per_update = self.rollout_len * self.n_envs

        print(f"MAPPO训练: steps={total_train_steps}, "
              f"per_update={steps_per_update}, "
              f"entropy={self.entropy_coef}(固定), "
              f"value_norm={self.use_value_norm}, "
              f"device={self.device}")
        print(f"课程学习: 自适应SR驱动 (up_thr={self.curriculum.sr_up}, "
              f"down_thr={self.curriculum.sr_down}, "
              f"cooldown={self.curriculum.cooldown})")

        while self.total_steps < total_train_steps:
            self._collect_rollout()
            a_loss, c_loss = self._update()
            update_count += 1

            # [C1/C7] 尝试更新课程难度，并同步到所有env
            alpha, curriculum_event = self.curriculum.maybe_update()
            self.curriculum.sync_to_envs(self.envs)

            if update_count % log_interval == 0:
                n = min(100, len(self.episode_rewards))
                if n > 0:
                    sr = np.mean(self.success_rates[-n:]) * 100
                    rew = np.mean(self.episode_rewards[-n:])
                    ln = np.mean(self.episode_lengths[-n:])
                    alpha_now = self.curriculum.alpha
                    sr_win = self.curriculum.recent_sr * 100
                    print(
                        f"Step:{self.total_steps:>9d} | Up:{update_count:>5d} | "
                        f"SR:{sr:>5.1f}% | SR_win:{sr_win:>5.1f}% | "
                        f"R:{rew:>8.2f} | Len:{ln:>6.1f} | "
                        f"α:{alpha_now:.3f} | ent:{self.entropy_coef:.4f} | "
                        f"AL:{a_loss:.4f} | CL:{c_loss:.4f}"
                    )
                    if curriculum_event not in ('stable', 'cooldown', 'insufficient_data') \
                            and not curriculum_event.startswith('cooldown('):
                        print(f"  [课程] {curriculum_event}")

            if update_count % save_interval == 0:
                self.save(os.path.join(save_path, f'ckpt_{update_count}.pt'))

        self.save(os.path.join(save_path, 'final.pt'))
        print("训练完成！")

    def save(self, path):
        ckpt = {
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_opt': self.actor_optimizer.state_dict(),
            'critic_opt': self.critic_optimizer.state_dict(),
            'total_steps': self.total_steps,
            'curriculum': self.curriculum.state_dict(),
        }
        if self.use_value_norm:
            ckpt['value_normalizer'] = self.value_normalizer.state_dict()
        torch.save(ckpt, path)
        print(f"已保存: {path} (alpha={self.curriculum.alpha:.3f})")

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.actor_optimizer.load_state_dict(ckpt['actor_opt'])
        self.critic_optimizer.load_state_dict(ckpt['critic_opt'])
        self.total_steps = ckpt.get('total_steps', 0)
        if 'curriculum' in ckpt:
            self.curriculum.load_state_dict(ckpt['curriculum'])
        if self.use_value_norm and 'value_normalizer' in ckpt:
            self.value_normalizer.load_state_dict(ckpt['value_normalizer'])
        self.curriculum.sync_to_envs(self.envs)
        print(f"已加载: {path}, steps={self.total_steps}, alpha={self.curriculum.alpha:.3f}")
