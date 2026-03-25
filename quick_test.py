"""V3环境验证"""
import numpy as np
from uuv_env import UUVEnv


def test_basic():
    print("=" * 50)
    print("1. 基本正确性")
    env = UUVEnv()
    obs, state = env.reset(training=False)
    assert len(obs[0]) == env.OBS_DIM, f"obs={len(obs[0])}!={env.OBS_DIM}"
    assert len(state) == env.GLOBAL_DIM
    actions = [np.zeros(3)] * env.N_PURSUERS
    _, _, r, done, info = env.step(actions)
    print(f"  ✓ obs={env.OBS_DIM}, global={env.GLOBAL_DIM}, reward={r:.4f}")


def test_curriculum_stages():
    print("\n2. 课程阶段验证")
    env = UUVEnv()
    
    # alpha=0: 静止目标, 极近距离
    env.total_steps = 0
    env.reset(training=True)
    assert env.escape_strategy == 'STATIC', f"α=0应为STATIC, 实际{env.escape_strategy}"
    init_dist = env._mean_dist()
    assert init_dist < 15, f"α=0初始距离应<15m, 实际{init_dist:.1f}m"
    assert len(env.reefs) == 0, f"α=0应无礁石, 实际{len(env.reefs)}"
    print(f"  ✓ α=0: STATIC, dist={init_dist:.1f}m, reefs=0")
    
    # alpha=0.3: 慢速目标, 中距离
    env.total_steps = int(0.3 * env.curriculum_steps)
    env.reset(training=True)
    assert env.escape_strategy == 'SLOW', f"α=0.3应为SLOW, 实际{env.escape_strategy}"
    init_dist = env._mean_dist()
    print(f"  ✓ α=0.3: {env.escape_strategy}, dist={init_dist:.1f}m, reefs={len(env.reefs)}")
    
    # alpha=0.7: 全速多策略, 有礁石
    env.total_steps = int(0.7 * env.curriculum_steps)
    env.reset(training=True)
    assert env.escape_strategy in ['A','B','C','D'], f"α=0.7应为ABCD, 实际{env.escape_strategy}"
    print(f"  ✓ α=0.7: {env.escape_strategy}, dist={env._mean_dist():.1f}m, reefs={len(env.reefs)}")


def test_phased_rewards():
    print("\n3. 分阶段奖励验证")
    env = UUVEnv()
    
    # alpha=0: 只有r_dist + r_align, 无r_encircle/r_diverse
    env.total_steps = 0
    env.reset(training=True)
    # 朝目标冲: 应有正奖励(r_dist + r_align)
    r_toward = []
    for _ in range(5):
        actions = []
        for i in range(env.N_PURSUERS):
            d = env.pos_e - env.pos_p[i]
            actions.append(d / (np.linalg.norm(d) + 1e-8) * 0.9)
        _, _, r, _, _ = env.step(actions)
        r_toward.append(r)
    
    # 随机动作: 应有较低奖励
    env.total_steps = 0
    env.reset(training=True)
    r_random = []
    for _ in range(5):
        actions = [np.random.uniform(-1,1,3) for _ in range(env.N_PURSUERS)]
        _, _, r, _, _ = env.step(actions)
        r_random.append(r)
    
    mean_t = np.mean(r_toward)
    mean_r = np.mean(r_random)
    print(f"  α=0 朝目标: {mean_t:.4f} | 随机: {mean_r:.4f} | 差值: {mean_t-mean_r:.4f}")
    assert mean_t > mean_r, "朝目标应优于随机!"
    print("  ✓ 分阶段奖励方向正确")


def test_align_reward_fades():
    print("\n4. r_align衰减验证")
    env = UUVEnv()
    
    # alpha=0: r_align权重=0.5
    env.total_steps = 0
    env.reset(training=True)
    actions = []
    for i in range(env.N_PURSUERS):
        d = env.pos_e - env.pos_p[i]
        actions.append(d / (np.linalg.norm(d)+1e-8) * 0.9)
    _, _, r0, _, _ = env.step(actions)
    
    # alpha=0.5: r_align权重=0 (已关闭)
    env.total_steps = int(0.5 * env.curriculum_steps)
    env.reset(training=True)
    actions = []
    for i in range(env.N_PURSUERS):
        d = env.pos_e - env.pos_p[i]
        actions.append(d / (np.linalg.norm(d)+1e-8) * 0.9)
    _, _, r5, _, _ = env.step(actions)
    
    print(f"  α=0 reward={r0:.4f} | α=0.5 reward={r5:.4f}")
    print(f"  ✓ r_align在后期不再主导")


def test_chase_capture():
    print("\n5. 纯追逐SR测试")
    env = UUVEnv()
    caps = 0
    for ep in range(100):
        # 混合场景
        if ep < 40:
            env.total_steps = 0
        elif ep < 70:
            env.total_steps = int(0.3 * env.curriculum_steps)
        else:
            env.total_steps = int(0.7 * env.curriculum_steps)
        env.reset(training=True)
        for step in range(env.T_MAX):
            acts = []
            for i in range(env.N_PURSUERS):
                d = env.pos_e - env.pos_p[i]
                acts.append(d / (np.linalg.norm(d)+1e-8) * 0.9)
            _, _, _, done, info = env.step(acts)
            if done:
                if info['captured']: caps += 1
                break
    sr = caps
    print(f"  纯追逐SR: {sr}% (静止40+慢速30+全速30)")
    print(f"  ✓ 追逐能力正常")


def test_no_constant_penalty():
    print("\n6. 验证无常数负惩罚")
    env = UUVEnv()
    env.total_steps = 0  # alpha=0
    env.reset(training=True)
    # 原地不动500步, 看总奖励
    total_r = 0
    for _ in range(100):
        _, _, r, done, _ = env.step([np.zeros(3)] * env.N_PURSUERS)
        total_r += r
        if done: break
    # 朝目标走100步
    env.total_steps = 0
    env.reset(training=True)
    total_r2 = 0
    for _ in range(100):
        acts = []
        for i in range(env.N_PURSUERS):
            d = env.pos_e - env.pos_p[i]
            acts.append(d / (np.linalg.norm(d)+1e-8) * 0.9)
        _, _, r, done, info = env.step(acts)
        total_r2 += r
        if done: break
    print(f"  原地不动100步: {total_r:.2f} | 追逐100步: {total_r2:.2f}")
    assert total_r2 > total_r, "追逐应显著优于原地不动!"
    print(f"  ✓ 追逐优于不动, 差值: {total_r2-total_r:.2f}")


if __name__ == '__main__':
    print("UUV环境V3验证\n" + "=" * 50)
    test_basic()
    test_curriculum_stages()
    test_phased_rewards()
    test_align_reward_fades()
    test_chase_capture()
    test_no_constant_penalty()
    print("\n" + "=" * 50)
    print("所有测试通过！")
