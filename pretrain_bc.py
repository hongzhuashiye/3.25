"""
行为克隆预训练 - fixed版
修复列表:
  [C8] BC专家策略加入礁石避障逻辑，防止BC权重引入撞礁石偏置
  [C6] BC场景初始距离对齐文档 (10~30m)，不再使用5~10m的极近距离
  新增: 势场避障专家，在追逐目标的同时避开礁石和其他UUV
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os

from uuv_env import UUVEnv
from networks import Actor


def get_expert_action(env, agent_idx, avoid_reefs=True, avoid_teammates=True):
    """
    改进的专家策略: 追逐 + 礁石避障 + 队友避碰
    使用势场合力
    """
    i = agent_idx
    eps = 0.01

    # 引力: 朝目标
    diff_e = env.pos_e - env.pos_p[i]
    dist_e = np.linalg.norm(diff_e) + eps
    F_att = diff_e / dist_e

    # 礁石斥力
    F_reef = np.zeros(3)
    if avoid_reefs and env.reefs:
        for reef in env.reefs:
            diff_r = env.pos_p[i] - reef.center
            dist_r = np.linalg.norm(diff_r) + eps
            # 进入礁石半径+影响范围才施加斥力
            influence = reef.radius + 8.0
            if dist_r < influence:
                strength = (influence - dist_r) / influence
                F_reef += strength * 2.0 * (diff_r / dist_r)

    # 队友斥力 (防止碰撞)
    F_team = np.zeros(3)
    if avoid_teammates:
        for j in range(env.N_PURSUERS):
            if j == i: continue
            diff_j = env.pos_p[i] - env.pos_p[j]
            dist_j = np.linalg.norm(diff_j) + eps
            if dist_j < 10.0:
                strength = (10.0 - dist_j) / 10.0
                F_team += strength * 0.5 * (diff_j / dist_j)

    # 合力
    F_total = F_att + F_reef + F_team
    norm_F = np.linalg.norm(F_total) + eps
    return F_total / norm_F


def collect_expert_data(num_episodes=3000):
    """
    [C8][C6] 收集改进的专家数据:
    - 初始距离对齐文档 (alpha=0: 10~30m)
    - 专家策略包含礁石避障
    - 混合有/无礁石场景
    """
    env = UUVEnv()
    obs_data = []
    action_data = []

    print(f"开始收集 {num_episodes} 局专家数据 (含礁石避障)...")

    for ep in range(num_episodes):
        # [C6] 场景设计: 对齐文档课程
        # 70%用alpha=0 (简单): 10~30m, 无礁石
        # 20%用alpha=0.3: 10~20m, 少量礁石
        # 10%用alpha=0.6: 20~40m, 中等礁石
        if ep < num_episodes * 0.7:
            env.set_alpha(0.0)
        elif ep < num_episodes * 0.9:
            env.set_alpha(0.3)
        else:
            env.set_alpha(0.6)

        obs_list, _ = env.reset(training=True)

        for step in range(env.T_MAX):
            expert_actions = []
            for i in range(env.N_PURSUERS):
                action = get_expert_action(env, i, avoid_reefs=True, avoid_teammates=True)
                action = np.clip(action, -1.0, 1.0)
                expert_actions.append(action)

            for i in range(env.N_PURSUERS):
                obs_data.append(obs_list[i])
                action_data.append(expert_actions[i])

            obs_list, _, _, done, _ = env.step(expert_actions)
            if done:
                break

        if (ep + 1) % 300 == 0:
            print(f"  已收集 {ep+1}/{num_episodes} 局, 样本数: {len(obs_data)}")

    print(f"数据收集完成: {len(obs_data)} 个样本")
    return np.array(obs_data, dtype=np.float32), np.array(action_data, dtype=np.float32)


def train_bc():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"设备: {device}")

    obs_np, acts_np = collect_expert_data(num_episodes=3000)
    print(f"数据形状: obs={obs_np.shape}, acts={acts_np.shape}")
    print(f"obs范围: [{obs_np.min():.3f}, {obs_np.max():.3f}]")
    print(f"acts范围: [{acts_np.min():.3f}, {acts_np.max():.3f}]")

    dataset = TensorDataset(torch.tensor(obs_np), torch.tensor(acts_np))
    dataloader = DataLoader(dataset, batch_size=512, shuffle=True)

    actor = Actor(obs_dim=UUVEnv.OBS_DIM, act_dim=UUVEnv.ACT_DIM).to(device)
    optimizer = optim.Adam(actor.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    epochs = 60
    print(f"\n开始行为克隆训练 ({epochs} epochs)...")
    best_loss = float('inf')
    for epoch in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        for batch_obs, batch_acts in dataloader:
            batch_obs = batch_obs.to(device)
            batch_acts = batch_acts.to(device)
            optimizer.zero_grad()
            _, pred_mu, _ = actor(batch_obs)
            loss = criterion(pred_mu, batch_acts)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / n_batches
        if avg_loss < best_loss:
            best_loss = avg_loss
        print(f"  Epoch {epoch+1:>3d}/{epochs} | Loss: {avg_loss:.6f}")

        if avg_loss < 0.001:
            print(f"  早停: loss < 0.001")
            break

    # 验证
    print("\n验证预训练Actor...")
    env = UUVEnv()
    captures = 0
    n_test = 100
    for ep in range(n_test):
        if ep < 50:
            env.set_alpha(0.0)
        elif ep < 80:
            env.set_alpha(0.3)
        else:
            env.set_alpha(0.6)
        obs_list, _ = env.reset(training=True)
        for step in range(env.T_MAX):
            obs_t = torch.FloatTensor(np.array(obs_list)).to(device)
            with torch.no_grad():
                actions, _, _ = actor.get_action(obs_t, deterministic=True)
            acts = [actions[i].cpu().numpy() for i in range(env.N_PURSUERS)]
            obs_list, _, _, done, info = env.step(acts)
            if done:
                if info['captured']:
                    captures += 1
                break
    sr = captures / n_test * 100
    print(f"  预训练Actor SR: {sr:.0f}% (期望>60%)")

    os.makedirs('checkpoints', exist_ok=True)
    save_path = 'checkpoints/actor_bc_pretrained.pt'
    torch.save(actor.state_dict(), save_path)
    print(f"预训练权重已保存: {save_path}")

    return sr


if __name__ == '__main__':
    sr = train_bc()
    if sr > 50:
        print(f"\n预训练成功 (SR={sr:.0f}%), 可以开始MAPPO训练")
    else:
        print(f"\n预训练效果不佳 (SR={sr:.0f}%), 检查数据质量")
