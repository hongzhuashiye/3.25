"""
主训练脚本: 先行为克隆预训练, 再MAPPO训练
用法:
  python train.py                          # 完整流程(BC+MAPPO)
  python train.py --skip-bc                # 跳过BC(已有预训练权重)
  python train.py --total-steps 10000000   # 自定义步数
"""
import argparse
import torch
import numpy as np
import random
import os

from mappo_trainer import MAPPOTrainer


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--total-steps', type=int, default=5_000_000)
    p.add_argument('--n-envs', type=int, default=16)
    p.add_argument('--rollout-len', type=int, default=250)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--device', type=str, default='auto')
    p.add_argument('--skip-bc', action='store_true', help='跳过行为克隆预训练')
    p.add_argument('--resume', type=str, default=None)
    p.add_argument('--log-interval', type=int, default=10)
    p.add_argument('--save-interval', type=int, default=100)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    if args.device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device

    print("=" * 60)
    print("UUV多智能体协同围捕 V3")
    print("=" * 60)

    # === Phase 0: 行为克隆预训练 ===
    bc_path = 'checkpoints/actor_bc_pretrained.pt'
    if not args.skip_bc and not os.path.exists(bc_path):
        print("\n[Phase 0] 行为克隆预训练")
        print("-" * 40)
        from pretrain_bc import train_bc
        sr = train_bc()
        print(f"BC预训练完成, SR={sr:.0f}%")
    elif os.path.exists(bc_path):
        print(f"\n[Phase 0] 跳过: BC权重已存在 ({bc_path})")
    else:
        print(f"\n[Phase 0] 跳过: --skip-bc")

    # === Phase 1: MAPPO训练 ===
    print(f"\n[Phase 1] MAPPO训练")
    print("-" * 40)
    print(f"设备: {device}")
    print(f"并行环境: {args.n_envs}")
    print(f"总步数: {args.total_steps:,}")
    print(f"Rollout: {args.rollout_len} steps/env")

    trainer = MAPPOTrainer(
        n_envs=args.n_envs,
        rollout_len=args.rollout_len,
        device=device,
    )

    if args.resume:
        trainer.load(args.resume)

    trainer.train(
        total_train_steps=args.total_steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
    )


if __name__ == '__main__':
    main()
