"""
评估脚本
支持：
- 单次测试（标准100 episode × 3 seed）
- A板块对比实验（APF、MAPPO、IPPO、完美通信MAPPO）
- C板块通信鲁棒性（SR vs p_drop曲线）
- 3D轨迹可视化
"""
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from uuv_env import UUVEnv
from networks import Actor


# ============================================================
# APF基线（不需要神经网络）
# ============================================================
class APFBaseline:
    """三维人工势场法追捕基线"""

    def __init__(self, k_att=1.0, k_rep=0.5):
        self.k_att = k_att
        self.k_rep = k_rep

    def get_actions(self, env):
        eps = 0.01
        actions = []
        for i in range(env.N_PURSUERS):
            # 引力：指向逃逸者
            diff_e = env.pos_e - env.pos_p[i]
            dist_e = np.linalg.norm(diff_e) + eps
            F_att = self.k_att * diff_e / dist_e

            # 斥力：来自其他UUV
            F_rep = np.zeros(3)
            for j in range(env.N_PURSUERS):
                if j == i:
                    continue
                diff_j = env.pos_p[i] - env.pos_p[j]
                dist_j = np.linalg.norm(diff_j) + eps
                F_rep += (self.k_rep / (dist_j ** 2)) * diff_j / dist_j

            F_total = F_att + F_rep
            norm_F = np.linalg.norm(F_total) + eps
            # 归一化到[-1,1]，对应actor输出
            action = F_total / norm_F  # 单位向量，范数为1
            actions.append(action)
        return actions


# ============================================================
# 评估函数
# ============================================================
def evaluate_actor(
    actor,
    n_episodes=100,
    p_drop=0.2,
    escape_strategy=None,  # None表示混合
    verbose=False,
    record_trajectory=False,
    device='cpu',
):
    """
    评估Actor策略
    返回: dict with SR, T_bar, N_col, Q_bar, R_bar
    """
    env = UUVEnv(p_drop=p_drop)
    results = {
        'captured': [],
        'steps': [],
        'collisions': [],
        'encircle_quality': [],
        'rewards': [],
        'trajectories': [],
    }

    for ep in range(n_episodes):
        obs_list, global_state = env.reset(
            training=False,
            escape_strategy=escape_strategy,
            p_drop_override=p_drop,
        )
        ep_reward = 0.0
        ep_collisions = 0
        ep_encircle_last50 = []
        traj = [] if record_trajectory else None

        done = False
        while not done:
            # Actor推理
            obs_tensor = torch.FloatTensor(np.array(obs_list)).to(device)  # [N, obs_dim]
            with torch.no_grad():
                actions, _, _ = actor.get_action(obs_tensor, deterministic=False)
            actions_np = actions.cpu().numpy()  # [N, 3]

            obs_list, global_state, reward, done, info = env.step(
                [actions_np[i] for i in range(env.N_PURSUERS)]
            )
            ep_reward += reward

            # 统计碰撞（从环境直接计算）
            for i in range(env.N_PURSUERS):
                for j in range(i + 1, env.N_PURSUERS):
                    if np.linalg.norm(env.pos_p[i] - env.pos_p[j]) < env.D_SAFE:
                        ep_collisions += 1

            if env.step_count >= env.T_MAX - 50:
                ep_encircle_last50.append(info['encircle_quality'])

            if record_trajectory:
                traj.append(env.get_state_for_viz())

        results['captured'].append(float(info['captured']))
        results['steps'].append(env.step_count)
        results['collisions'].append(ep_collisions)
        results['rewards'].append(ep_reward)
        if ep_encircle_last50:
            results['encircle_quality'].append(np.mean(ep_encircle_last50))
        if record_trajectory:
            results['trajectories'].append(traj)

        if verbose:
            status = "✓ 捕获" if info['captured'] else "✗ 超时"
            print(f"  Episode {ep+1:3d}: {status} | "
                  f"步数={env.step_count} | "
                  f"奖励={ep_reward:.2f} | "
                  f"策略={info['escape_strategy']}")

    # 汇总
    sr = np.mean(results['captured'])
    success_steps = [results['steps'][i] for i in range(n_episodes) if results['captured'][i]]
    t_bar = np.mean(success_steps) if success_steps else env.T_MAX
    n_col = np.mean(results['collisions'])
    q_bar = np.mean(results['encircle_quality']) if results['encircle_quality'] else 0.0
    r_bar = np.mean(results['rewards'])

    return {
        'SR': sr,
        'T_bar': t_bar,
        'N_col': n_col,
        'Q_bar': q_bar,
        'R_bar': r_bar,
        'trajectories': results['trajectories'],
    }


def evaluate_apf(n_episodes=100, p_drop=0.2, escape_strategy=None):
    """评估APF基线"""
    apf = APFBaseline()
    env = UUVEnv(p_drop=p_drop)
    results = {'captured': [], 'steps': [], 'collisions': [], 'encircle_quality': [], 'rewards': []}

    for ep in range(n_episodes):
        obs_list, global_state = env.reset(training=False, escape_strategy=escape_strategy, p_drop_override=0.0)  # APF完美通信
        ep_reward = 0.0
        ep_collisions = 0
        ep_encircle_last50 = []
        done = False

        while not done:
            actions = apf.get_actions(env)
            obs_list, global_state, reward, done, info = env.step(actions)
            ep_reward += reward

            for i in range(env.N_PURSUERS):
                for j in range(i + 1, env.N_PURSUERS):
                    if np.linalg.norm(env.pos_p[i] - env.pos_p[j]) < env.D_SAFE:
                        ep_collisions += 1

            if env.step_count >= env.T_MAX - 50:
                ep_encircle_last50.append(info['encircle_quality'])

        results['captured'].append(float(info['captured']))
        results['steps'].append(env.step_count)
        results['collisions'].append(ep_collisions)
        results['rewards'].append(ep_reward)
        if ep_encircle_last50:
            results['encircle_quality'].append(np.mean(ep_encircle_last50))

    sr = np.mean(results['captured'])
    success_steps = [results['steps'][i] for i in range(n_episodes) if results['captured'][i]]
    t_bar = np.mean(success_steps) if success_steps else env.T_MAX
    return {
        'SR': sr,
        'T_bar': t_bar,
        'N_col': np.mean(results['collisions']),
        'Q_bar': np.mean(results['encircle_quality']) if results['encircle_quality'] else 0.0,
        'R_bar': np.mean(results['rewards']),
    }


# ============================================================
# C板块：通信鲁棒性测试
# ============================================================
def communication_robustness_test(actor, device, n_episodes=100, seeds=[0, 1, 2]):
    """SR vs p_drop曲线"""
    p_drops = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    srs_mean = []
    srs_std = []

    print("\n=== C板块：通信鲁棒性测试 ===")
    for p_drop in p_drops:
        seed_srs = []
        for seed in seeds:
            np.random.seed(seed)
            torch.manual_seed(seed)
            res = evaluate_actor(actor, n_episodes=n_episodes, p_drop=p_drop, device=device)
            seed_srs.append(res['SR'])
        mean_sr = np.mean(seed_srs)
        std_sr = np.std(seed_srs)
        srs_mean.append(mean_sr)
        srs_std.append(std_sr)
        print(f"  p_drop={p_drop:.1f}: SR={mean_sr*100:.1f}% ± {std_sr*100:.1f}%")

    # 绘图
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(p_drops, [s * 100 for s in srs_mean],
                yerr=[s * 100 for s in srs_std],
                marker='o', label='MAPPO (本方法)', color='blue')
    ax.axvspan(0.1, 0.4, alpha=0.1, color='gray', label='训练p_drop范围')
    ax.set_xlabel('丢包率 p_drop')
    ax.set_ylabel('捕获成功率 SR (%)')
    ax.set_title('通信鲁棒性测试（SR vs 丢包率）')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)
    plt.tight_layout()
    plt.savefig('robustness_sr_vs_pdrop.png', dpi=150)
    plt.show()
    print("图表已保存: robustness_sr_vs_pdrop.png")

    return p_drops, srs_mean, srs_std


# ============================================================
# 3D轨迹可视化
# ============================================================
def visualize_trajectory(traj, title='UUV围捕轨迹'):
    """绘制3D围捕轨迹"""
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    n_pursuers = len(traj[0]['pos_p'])
    colors_p = ['blue', 'green', 'orange', 'purple']

    # 追捕者轨迹
    for i in range(n_pursuers):
        xs = [t['pos_p'][i][0] for t in traj]
        ys = [t['pos_p'][i][1] for t in traj]
        zs = [t['pos_p'][i][2] for t in traj]
        ax.plot(xs, ys, zs, color=colors_p[i], alpha=0.6, linewidth=1.5)
        ax.scatter(*traj[0]['pos_p'][i], color=colors_p[i], marker='o', s=50)  # 起点
        ax.scatter(*traj[-1]['pos_p'][i], color=colors_p[i], marker='*', s=100)  # 终点

    # 逃逸者轨迹
    xs_e = [t['pos_e'][0] for t in traj]
    ys_e = [t['pos_e'][1] for t in traj]
    zs_e = [t['pos_e'][2] for t in traj]
    ax.plot(xs_e, ys_e, zs_e, color='red', alpha=0.8, linewidth=2, label='逃逸者')
    ax.scatter(*traj[0]['pos_e'], color='red', marker='o', s=80)
    ax.scatter(*traj[-1]['pos_e'], color='red', marker='X', s=150)

    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_zlim(-100, 0)
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    return fig, ax


# ============================================================
# 主程序
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--n-episodes', type=int, default=100)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--test-robustness', action='store_true')
    parser.add_argument('--visualize', action='store_true')
    parser.add_argument('--device', type=str, default='auto')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') \
        if args.device == 'auto' else torch.device(args.device)

    # 加载Actor
    actor = Actor(obs_dim=UUVEnv.OBS_DIM, act_dim=UUVEnv.ACT_DIM).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    actor.load_state_dict(ckpt['actor'])
    actor.eval()
    print(f"已加载: {args.checkpoint}")

    # 标准评估
    print("\n=== 标准评估（混合逃逸策略，p_drop=0.2）===")
    all_metrics = {'SR': [], 'T_bar': [], 'N_col': [], 'Q_bar': [], 'R_bar': []}
    for seed in args.seeds:
        np.random.seed(seed)
        torch.manual_seed(seed)
        res = evaluate_actor(
            actor, n_episodes=args.n_episodes, p_drop=0.2,
            verbose=False, record_trajectory=args.visualize, device=device
        )
        for k in all_metrics:
            all_metrics[k].append(res[k])
        print(f"  Seed {seed}: SR={res['SR']*100:.1f}% | "
              f"T_bar={res['T_bar']:.1f} | "
              f"N_col={res['N_col']:.2f} | "
              f"Q_bar={res['Q_bar']:.3f} | "
              f"R_bar={res['R_bar']:.2f}")

    print("\n--- 汇总 ---")
    for k, v in all_metrics.items():
        print(f"  {k}: {np.mean(v):.3f} ± {np.std(v):.3f}")

    # APF基线
    print("\n=== APF基线评估 ===")
    apf_res = evaluate_apf(n_episodes=args.n_episodes)
    print(f"  APF: SR={apf_res['SR']*100:.1f}% | T_bar={apf_res['T_bar']:.1f} | "
          f"N_col={apf_res['N_col']:.2f} | Q_bar={apf_res['Q_bar']:.3f}")

    # 通信鲁棒性
    if args.test_robustness:
        communication_robustness_test(actor, device, n_episodes=args.n_episodes, seeds=args.seeds)

    # 3D可视化
    if args.visualize:
        # 找到一个成功的episode进行可视化
        np.random.seed(42)
        torch.manual_seed(42)
        res = evaluate_actor(
            actor, n_episodes=20, p_drop=0.2,
            verbose=True, record_trajectory=True, device=device
        )
        for i, traj in enumerate(res['trajectories']):
            if traj:
                fig, ax = visualize_trajectory(traj, f'Episode {i+1} 围捕轨迹')
                plt.savefig(f'trajectory_ep{i+1}.png', dpi=150, bbox_inches='tight')
                plt.show()
                print(f"轨迹图已保存: trajectory_ep{i+1}.png")
                if i >= 2:
                    break


if __name__ == '__main__':
    main()
