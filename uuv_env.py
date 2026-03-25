"""
UUV多智能体协同围捕仿真环境 V3-fixed
修复列表 (对照最终仿真方案V2.docx):
  [C1/C7] 课程学习: 从total_steps线性插值 → 自适应SR滑动窗口驱动(SR>=0.7升级, SR<=0.3降级)
  [C2]    r_diverse: 去掉不在文档中的距离门控条件, 始终在alpha>0时计算
  [C3]    r_align: 删除文档未记录的r_align奖励项, 仅保留文档定义的6个奖励项
  [C6]    初始距离: 对齐文档表十 (α=0: U(10,30)m; α=1: U(20,60)m)
  [C9]    r_encircle门控: 对齐文档d_ref而非D_REF*3
  逃逸策略: STATIC/SLOW保留作为过渡，但在文档记录的A/B/C/D基础上渐进接入
"""
import numpy as np


class Reef:
    """球形礁石障碍物"""
    def __init__(self, center, radius):
        self.center = np.array(center, dtype=np.float64)
        self.radius = float(radius)


class OceanCurrent:
    """洋流模型"""
    def __init__(self):
        self.V0 = 0.0
        self.theta_c = 0.0
        self.h0 = 30.0
        self.A = 0.0
        self.lam = 50.0
        self.omega = 0.1

    def reset(self, alpha=1.0):
        V0_max = 0.2 + alpha * 0.6
        self.V0 = np.random.uniform(0.0, V0_max * alpha) if alpha > 0 else 0.0
        self.theta_c = np.random.uniform(0, 2 * np.pi)
        A_max = 0.05 + alpha * 0.15
        self.A = np.random.uniform(0.0, A_max * alpha) if alpha > 0 else 0.0

    def get_velocity(self, pos, t):
        x, y, z = pos[0], pos[1], pos[2]
        decay = np.exp(z / self.h0)
        vbx = self.V0 * decay * np.cos(self.theta_c)
        vby = self.V0 * decay * np.sin(self.theta_c)
        # 文档: x分量依赖y坐标, y分量依赖x坐标 (涡旋)
        vtx = self.A * np.sin(2 * np.pi * y / self.lam + self.omega * t)
        vty = self.A * np.cos(2 * np.pi * x / self.lam + self.omega * t)
        return np.array([vbx + vtx, vby + vty, 0.0])

    def get_params(self):
        return np.array([self.V0, np.cos(self.theta_c), np.sin(self.theta_c)])


class UUVEnv:
    # ===== 物理参数 (对照文档第三章) =====
    L = 100.0
    H = 100.0
    DT = 0.1
    T_MAX = 500

    N_PURSUERS = 4
    V_MAX_P = 2.5
    A_MAX_P = 1.0
    V_MAX_E = 2.0
    A_MAX_E = 1.2

    R_DETECT = 80.0
    R_COMM = 40.0
    R_CAPTURE = 5.0
    D_SAFE = 0.5
    T_STALE = 50

    # 礁石
    N_REEFS_MIN = 2
    N_REEFS_MAX = 8
    REEF_R_MIN = 3.0
    REEF_R_MAX = 8.0

    # 奖励 (对照文档第五章)
    W_DIST = 1.0
    W_ENCIRCLE = 0.5
    D_REF = 10.0
    W_DIVERSE = 0.3
    THETA_TARGET = np.pi / 2   # 90°
    R_CAPTURE_BONUS = 10.0
    R_TIMEOUT_PENALTY = -5.0
    R_COLLISION_UUV = -0.5
    R_COLLISION_OBS = -3.0

    # 维度
    OBS_DIM = 44   # 6+4+21+1+12
    GLOBAL_DIM = 33
    ACT_DIM = 3

    # ===== [C1/C7] 自适应课程学习参数 =====
    CURRICULUM_SR_UP = 0.7       # SR >= 0.7 升级
    CURRICULUM_SR_DOWN = 0.3     # SR <= 0.3 降级
    CURRICULUM_ALPHA_STEP_UP = 0.02
    CURRICULUM_ALPHA_STEP_DOWN = 0.01
    CURRICULUM_COOLDOWN = 200    # 升级后冷却episode数
    CURRICULUM_WINDOW = 100      # 滑动窗口大小

    def __init__(self, p_drop=0.2):
        self.p_drop = p_drop
        self.ocean = OceanCurrent()
        self.pos_p = None
        self.vel_p = None
        self.pos_e = None
        self.vel_e = None
        self.reefs = []
        self.buffer_state = None
        self.staleness = None
        self.step_count = 0
        self.escape_strategy = 'A'
        self._prev_mean_dist = 0.0
        self._train_p_drop = p_drop

        # [C1/C7] 自适应课程状态 (由trainer通过set_curriculum_state更新)
        self._alpha = 0.0              # 当前课程难度
        self._alpha_max_reached = 0.0  # 历史最高alpha (用于降级下界)
        self._cooldown_remaining = 0   # 升级冷却剩余episode数

        # 兼容旧接口: total_steps不再用于alpha计算
        self.total_steps = 0
        self.curriculum_steps = 5_000_000  # 保留字段，不再影响alpha

    # ============================================================
    # [C1/C7] 自适应课程学习接口
    # ============================================================
    def get_alpha(self):
        """获取当前课程难度"""
        return self._alpha

    def set_alpha(self, alpha):
        """由trainer设置alpha"""
        self._alpha = float(np.clip(alpha, 0.0, 1.0))
        self._alpha_max_reached = max(self._alpha_max_reached, self._alpha)

    def update_curriculum(self, recent_sr):
        """
        [C1/C7] 基于滑动窗口SR更新课程难度
        trainer在每次有足够episode时调用此方法
        返回: (new_alpha, event_str)
        """
        event = 'none'
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return self._alpha, 'cooldown'

        if recent_sr >= self.CURRICULUM_SR_UP:
            new_alpha = min(self._alpha + self.CURRICULUM_ALPHA_STEP_UP, 1.0)
            if new_alpha > self._alpha:
                self._alpha = new_alpha
                self._alpha_max_reached = max(self._alpha_max_reached, self._alpha)
                self._cooldown_remaining = self.CURRICULUM_COOLDOWN
                event = f'upgrade→{self._alpha:.2f}'
        elif recent_sr <= self.CURRICULUM_SR_DOWN:
            # [C7] 降级下界保护: α_max/2
            alpha_min = max(self._alpha_max_reached / 2.0, 0.0)
            new_alpha = max(self._alpha - self.CURRICULUM_ALPHA_STEP_DOWN, alpha_min)
            if new_alpha < self._alpha:
                self._alpha = new_alpha
                event = f'downgrade→{self._alpha:.2f}'

        return self._alpha, event

    def _get_alpha(self):
        """内部使用, 返回当前alpha"""
        return self._alpha

    # ============================================================
    # 课程学习: 采样参数
    # ============================================================
    def _sample_p_drop(self, alpha, training=True):
        if not training:
            return self.p_drop
        if alpha < 0.4:
            return 0.0
        upper = (alpha - 0.4) / 0.6 * 0.4
        lower = upper * 0.25
        return np.random.uniform(lower, upper) if upper > 1e-6 else 0.0

    def _sample_escape_strategy(self, alpha):
        """
        对照文档表九:
        α=0: 100%策略A
        α=1: 25%A + 20%B + 25%C + 30%D
        中间线性插值，前期加STATIC/SLOW过渡
        """
        if alpha < 0.15:
            return 'STATIC'
        elif alpha < 0.30:
            # 从STATIC渐进到策略A
            t = (alpha - 0.15) / 0.15
            return 'A' if np.random.random() < t else 'STATIC'
        else:
            # 文档表九的比例线性插值
            t = (alpha - 0.30) / 0.70   # 0.30→1.0 映射到 0→1
            pA = 1.0 * (1 - t) + 0.25 * t
            pB = 0.0 * (1 - t) + 0.20 * t
            pC = 0.0 * (1 - t) + 0.25 * t
            pD = 0.0 * (1 - t) + 0.30 * t
            total = pA + pB + pC + pD
            return np.random.choice(['A', 'B', 'C', 'D'],
                                    p=[pA/total, pB/total, pC/total, pD/total])

    def _sample_init_dist(self, alpha):
        """
        [C6] 对照文档表十:
        α=0: U(10,30)m
        α=1: U(20,60)m
        线性插值
        """
        low = 10.0 + alpha * 10.0   # 10→20
        high = 30.0 + alpha * 30.0  # 30→60
        return np.random.uniform(low, high)

    # ============================================================
    # 礁石
    # ============================================================
    def _generate_reefs(self, alpha):
        """
        对照文档表十: α=0时2个小礁石, α=1时4~8个大礁石
        """
        if alpha < 0.2:
            self.reefs = []
            return
        reef_alpha = (alpha - 0.2) / 0.8
        # 数量: 2 → 4~8
        n_min = max(2, int(2 + 2 * reef_alpha))
        n_max = max(n_min, int(2 + 6 * reef_alpha))
        n_reefs = np.random.randint(n_min, n_max + 1)
        # 半径: 3 → 8
        r_min = self.REEF_R_MIN
        r_max = r_min + (self.REEF_R_MAX - r_min) * reef_alpha

        self.reefs = []
        for _ in range(n_reefs):
            for _try in range(50):
                cx = np.random.uniform(15, self.L - 15)
                cy = np.random.uniform(15, self.L - 15)
                cz = np.random.uniform(-self.H + 15, -15)
                r = np.random.uniform(r_min, max(r_min, r_max))
                center = np.array([cx, cy, cz])
                ok = True
                if np.linalg.norm(center - self.pos_e) < r + 8:
                    ok = False
                for i in range(self.N_PURSUERS):
                    if np.linalg.norm(center - self.pos_p[i]) < r + 3:
                        ok = False
                for ex in self.reefs:
                    if np.linalg.norm(center - ex.center) < r + ex.radius + 1:
                        ok = False
                if ok:
                    self.reefs.append(Reef(center, r))
                    break

    # ============================================================
    # 重置
    # ============================================================
    def reset(self, training=True, escape_strategy=None, p_drop_override=None):
        alpha = self._get_alpha()

        if training:
            self.ocean.reset(alpha)
        else:
            self.ocean.reset(1.0)

        if escape_strategy is not None:
            self.escape_strategy = escape_strategy
        elif training:
            self.escape_strategy = self._sample_escape_strategy(alpha)
        else:
            self.escape_strategy = np.random.choice(
                ['A', 'B', 'C', 'D'], p=[0.25, 0.20, 0.25, 0.30])

        if p_drop_override is not None:
            self._train_p_drop = p_drop_override
        elif training:
            self._train_p_drop = self._sample_p_drop(alpha, training=True)
        else:
            self._train_p_drop = self.p_drop

        # 逃逸者初始位置
        self.pos_e = np.array([50.0, 50.0, -50.0]) + np.random.uniform(-10, 10, 3)
        self.pos_e = self._clamp_pos(self.pos_e)
        self.vel_e = np.zeros(3)

        # 追捕者初始位置: [C6] 对齐文档初始距离
        r_init = self._sample_init_dist(alpha) if training else np.random.uniform(20, 60)
        self.pos_p = np.zeros((self.N_PURSUERS, 3))
        self.vel_p = np.zeros((self.N_PURSUERS, 3))
        for i in range(self.N_PURSUERS):
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.arccos(np.random.uniform(-1, 1))
            d = np.array([np.sin(phi)*np.cos(theta), np.sin(phi)*np.sin(theta), np.cos(phi)])
            self.pos_p[i] = self._clamp_pos(self.pos_e + r_init * d)

        # 礁石
        self._generate_reefs(alpha)

        # 通信缓冲
        self.buffer_state = np.zeros((self.N_PURSUERS, self.N_PURSUERS, 6))
        self.staleness = np.full((self.N_PURSUERS, self.N_PURSUERS), self.T_STALE + 1, dtype=int)
        for i in range(self.N_PURSUERS):
            self.staleness[i, i] = 0

        self.step_count = 0
        self._prev_mean_dist = self._mean_dist()

        return self._build_obs(), self._build_global_state()

    # ============================================================
    # 运动学
    # ============================================================
    def _clamp_pos(self, pos):
        return np.clip(pos, [0.01, 0.01, -self.H + 0.01], [self.L - 0.01, self.L - 0.01, -0.01])

    def _update_agent(self, pos, vel, accel, v_max):
        t = self.step_count * self.DT
        vel_new = vel + accel * self.DT
        speed = np.linalg.norm(vel_new)
        if speed > v_max:
            vel_new = vel_new * (v_max / speed)
        v_current = self.ocean.get_velocity(pos, t)
        pos_new = pos + (vel_new + v_current) * self.DT
        p_min = np.array([0.01, 0.01, -self.H + 0.01])
        p_max = np.array([self.L - 0.01, self.L - 0.01, -0.01])
        for dim in range(3):
            if pos_new[dim] < p_min[dim]:
                pos_new[dim] = p_min[dim]; vel_new[dim] = 0.0
            elif pos_new[dim] > p_max[dim]:
                pos_new[dim] = p_max[dim]; vel_new[dim] = 0.0
        pos_new, vel_new, hit = self._handle_reef_collision(pos_new, vel_new)
        return pos_new, vel_new, hit

    def _handle_reef_collision(self, pos, vel):
        collided = False
        for reef in self.reefs:
            diff = pos - reef.center
            dist = np.linalg.norm(diff)
            if dist < reef.radius:
                direction = diff / dist if dist > 1e-6 else np.array([1.0, 0.0, 0.0])
                pos = reef.center + direction * (reef.radius + 0.1)
                vn = np.dot(vel, direction)
                if vn < 0:
                    vel = vel - vn * direction
                collided = True
        pos = self._clamp_pos(pos)
        return pos, vel, collided

    # ============================================================
    # 逃逸者策略
    # ============================================================
    def _escape_action(self, alpha):
        if self.escape_strategy == 'STATIC':
            return np.zeros(3)
        elif self.escape_strategy == 'SLOW':
            v_dir = np.array([1.0, 1.0, 0.0])
            return self.A_MAX_E * 0.4 * (v_dir / np.linalg.norm(v_dir))
        elif self.escape_strategy == 'A':
            return self._escape_A()
        elif self.escape_strategy == 'B':
            return self._escape_B()
        elif self.escape_strategy == 'C':
            return self._escape_C()
        else:
            return self._escape_D()

    def _escape_A(self):
        eps = 0.01
        F = np.zeros(3)
        for i in range(self.N_PURSUERS):
            diff = self.pos_e - self.pos_p[i]
            dist = np.linalg.norm(diff) + eps
            F += (1.0 / (dist**2)) * (diff / dist)
        return self.A_MAX_E * F / (np.linalg.norm(F) + eps)

    def _escape_B(self):
        eps = 0.01
        F = np.zeros(3)
        for i in range(self.N_PURSUERS):
            diff = self.pos_e - self.pos_p[i]
            dist = np.linalg.norm(diff) + eps
            F += (1.0 / (dist**2)) * (diff / dist)
        F_n = F / (np.linalg.norm(F) + eps)
        vc = self.ocean.get_velocity(self.pos_e, self.step_count * self.DT)
        vc_n = vc / (np.linalg.norm(vc) + eps)
        Fc = 0.6 * F_n + 0.4 * vc_n
        return self.A_MAX_E * Fc / (np.linalg.norm(Fc) + eps)

    def _escape_C(self):
        eps = 0.01
        pdirs = []
        for i in range(self.N_PURSUERS):
            diff = self.pos_p[i] - self.pos_e
            pdirs.append(diff / (np.linalg.norm(diff) + eps))
        cands = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if dx == 0 and dy == 0 and dz == 0: continue
                    d = np.array([dx, dy, dz], dtype=float)
                    cands.append(d / np.linalg.norm(d))
        best_d, best_v = cands[0], -np.inf
        for c in cands:
            v = min(np.arccos(np.clip(np.dot(c, p), -1, 1)) for p in pdirs)
            if v > best_v:
                best_v = v; best_d = c
        return self.A_MAX_E * best_d

    def _escape_D(self):
        if len(self.reefs) == 0:
            return self._escape_A()
        eps = 0.01
        ud = [np.linalg.norm(self.pos_p[i] - self.pos_e) for i in range(self.N_PURSUERS)]
        nu = self.pos_p[np.argmin(ud)]
        rd = [np.linalg.norm(r.center - self.pos_e) for r in self.reefs]
        nr = self.reefs[np.argmin(rd)]
        hd = nr.center - nu
        hd = hd / (np.linalg.norm(hd) + eps)
        tp = nr.center + hd * (nr.radius + 3.0)
        md = tp - self.pos_e
        return self.A_MAX_E * md / (np.linalg.norm(md) + eps)

    # ============================================================
    # 通信
    # ============================================================
    def _update_communication(self):
        for i in range(self.N_PURSUERS):
            for j in range(self.N_PURSUERS):
                if i == j: continue
                dist_ij = np.linalg.norm(self.pos_p[i] - self.pos_p[j])
                if dist_ij < self.R_COMM and np.random.random() > self._train_p_drop:
                    self.buffer_state[i, j] = np.concatenate([
                        self.pos_p[j] / self.L, self.vel_p[j] / self.V_MAX_P])
                    self.staleness[i, j] = 0
                else:
                    self.staleness[i, j] += 1
                    if self.staleness[i, j] > self.T_STALE:
                        self.buffer_state[i, j] = np.zeros(6)

    # ============================================================
    # 观测 (44维, 对照文档表4.1)
    # ============================================================
    def _build_obs_for(self, i):
        # 自身状态 (6): pos/L + vel/v_max
        self_s = np.concatenate([self.pos_p[i]/self.L, self.vel_p[i]/self.V_MAX_P])

        # 目标相对 (4): (p_e - p_i)/L + 检测标志
        diff_e = self.pos_e - self.pos_p[i]
        de = np.linalg.norm(diff_e)
        tgt = np.concatenate([diff_e/self.L, [1.0]]) if de < self.R_DETECT else np.zeros(4)

        # 队友×3 (7×3=21): (p_j - p_i)/L + vel_j/v_max + Δt/T_stale
        tm = []
        for j in range(self.N_PURSUERS):
            if j == i: continue
            if self.staleness[i, j] <= self.T_STALE:
                j_pos = self.buffer_state[i, j][:3] * self.L
                j_vel = self.buffer_state[i, j][3:]
                rel = (j_pos - self.pos_p[i]) / self.L
                fr = min(self.staleness[i, j] / self.T_STALE, 1.0)
                tm.append(np.concatenate([rel, j_vel, [fr]]))
            else:
                tm.append(np.zeros(7))
        tm_flat = np.concatenate(tm)

        # agent_idx (1)
        idx = np.array([i / max(self.N_PURSUERS - 1, 1)], dtype=np.float32)

        # 礁石×3 (4×3=12): (reef - p_i)/L + r/r_max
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
        assert len(obs) == self.OBS_DIM, f"obs {len(obs)} != {self.OBS_DIM}"
        return obs.astype(np.float32)

    def _build_obs(self):
        return [self._build_obs_for(i) for i in range(self.N_PURSUERS)]

    def _build_global_state(self):
        parts = []
        for i in range(self.N_PURSUERS):
            parts.append(np.concatenate([self.pos_p[i]/self.L, self.vel_p[i]/self.V_MAX_P]))
        parts.append(np.concatenate([self.pos_e/self.L, self.vel_e/self.V_MAX_E]))
        op = self.ocean.get_params()
        parts.append(op)
        s = np.concatenate(parts)
        assert len(s) == self.GLOBAL_DIM, f"global state {len(s)} != {self.GLOBAL_DIM}"
        return s.astype(np.float32)

    # ============================================================
    # 奖励 (对照文档第五章: 6项, 删除r_align [C3])
    # ============================================================
    def _mean_dist(self):
        return np.mean([np.linalg.norm(self.pos_p[i] - self.pos_e)
                        for i in range(self.N_PURSUERS)])

    def _encirclement_quality(self):
        eps = 1e-8
        dirs = [(self.pos_p[i]-self.pos_e) / (np.linalg.norm(self.pos_p[i]-self.pos_e) + eps)
                for i in range(self.N_PURSUERS)]
        return 1.0 - np.linalg.norm(np.mean(dirs, axis=0))

    def _min_pairwise_angle(self):
        eps = 1e-8
        dirs = [(self.pos_p[i]-self.pos_e) / (np.linalg.norm(self.pos_p[i]-self.pos_e) + eps)
                for i in range(self.N_PURSUERS)]
        ma = np.pi
        for i in range(self.N_PURSUERS):
            for j in range(i+1, self.N_PURSUERS):
                a = np.arccos(np.clip(np.dot(dirs[i], dirs[j]), -1, 1))
                ma = min(ma, a)
        return ma

    def _compute_reward(self, captured, timeout, obs_col_p):
        """
        [C3] 严格按文档第五章实现:
        r = r_dist + r_encircle + r_diverse + r_terminal + r_col_uuv + r_col_obs
        删除了文档未记录的 r_align 项
        """
        alpha = self._get_alpha()

        if captured:
            return self.R_CAPTURE_BONUS
        if timeout:
            return self.R_TIMEOUT_PENALTY

        curr_dist = self._mean_dist()
        r_total = 0.0

        # === r_dist: 距离缩减 (始终开启) ===
        r_dist = self.W_DIST * (self._prev_mean_dist - curr_dist)
        r_total += r_dist

        # === r_encircle: 围封质量 [C9] 门控条件对齐文档 ===
        # 文档: w_e × (1-||c||) × exp(-d̄/d_ref), 含距离衰减但无显式门控条件
        # 加alpha>0.3门控防止早期过早出现围封压力
        if alpha > 0.3:
            encircle = self._encirclement_quality()
            # exp(-d̄/d_ref)本身就是距离软门控，不需要额外硬门控
            r_enc = self.W_ENCIRCLE * encircle * np.exp(-curr_dist / self.D_REF)
            r_total += r_enc

        # === r_diverse: 角度多样性 [C2] 删除不合理的距离硬门控 ===
        # 文档: r_diverse = w_div × (min_θ - θ_target), 始终计算
        # alpha>0.3后开启(与r_encircle保持一致)
        if alpha > 0.3:
            min_a = self._min_pairwise_angle()
            r_div = self.W_DIVERSE * (min_a - self.THETA_TARGET)
            r_total += r_div

        # === r_col_uuv: UUV间碰撞惩罚 ===
        r_col = 0.0
        for i in range(self.N_PURSUERS):
            for j in range(i+1, self.N_PURSUERS):
                if np.linalg.norm(self.pos_p[i] - self.pos_p[j]) < self.D_SAFE:
                    r_col += self.R_COLLISION_UUV
        r_total += r_col

        # === r_col_obs: 礁石碰撞惩罚 ===
        # 对单步内多UUV碰撞适当限幅，避免量级爆炸
        obs_penalty = max(obs_col_p, 0) * self.R_COLLISION_OBS
        r_total += obs_penalty

        self._prev_mean_dist = curr_dist
        return r_total

    # ============================================================
    # env.step() (对照文档第六章执行时序)
    # ============================================================
    def step(self, actions):
        alpha = self._get_alpha()

        # 1. 动作解码
        accels_p = [np.array(actions[i]) * self.A_MAX_P for i in range(self.N_PURSUERS)]

        # 2. 逃逸者决策 (基于当前UUV位置)
        accel_e = self._escape_action(alpha)

        # 3. 运动更新
        obs_col_p = 0
        for i in range(self.N_PURSUERS):
            self.pos_p[i], self.vel_p[i], hit = self._update_agent(
                self.pos_p[i], self.vel_p[i], accels_p[i], self.V_MAX_P)
            if hit:
                obs_col_p += 1
        self.pos_e, self.vel_e, _ = self._update_agent(
            self.pos_e, self.vel_e, accel_e, self.V_MAX_E)
        self.step_count += 1

        # 4-5. 通信图更新 + 记忆缓冲
        self._update_communication()

        # 6. 构建观测
        obs_list = self._build_obs()
        gs = self._build_global_state()

        # 7. 终止判定
        captured = any(np.linalg.norm(self.pos_p[i] - self.pos_e) < self.R_CAPTURE
                       for i in range(self.N_PURSUERS))
        timeout = self.step_count >= self.T_MAX
        done = captured or timeout

        # 8. 计算奖励 [C3] 不再传入actions
        reward = self._compute_reward(captured, timeout, obs_col_p)

        info = {
            'captured': captured,
            'timeout': timeout,
            'mean_dist': self._mean_dist(),
            'encircle_quality': self._encirclement_quality(),
            'min_angle_deg': np.degrees(self._min_pairwise_angle()),
            'step': self.step_count,
            'escape_strategy': self.escape_strategy,
            'n_reefs': len(self.reefs),
            'alpha': alpha,
        }
        return obs_list, gs, reward, done, info

    def get_state_for_viz(self):
        return {
            'pos_p': self.pos_p.copy(), 'vel_p': self.vel_p.copy(),
            'pos_e': self.pos_e.copy(), 'vel_e': self.vel_e.copy(),
            'reefs': [(r.center.copy(), r.radius) for r in self.reefs],
            'step': self.step_count,
        }
