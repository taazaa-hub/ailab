import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import random, time, copy
from collections import deque
import torch, torch.nn as nn, torch.nn.functional as F
SEED = 42
np.random.seed(SEED); random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(1)
plt.rcParams['figure.figsize'] = (8, 4)
CLIFF = 'CliffWalking-v1' if 'CliffWalking-v1' in gym.registry else 'CliffWalking-v0'

def smooth(x, w=100):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(w) / w, mode='valid') if len(x) >= w else x

env = gym.make('FrozenLake-v1', map_name='4x4', is_slippery=False)
desc = env.unwrapped.desc.astype(str)
print("\n".join("".join(r) for r in desc))
print("Төлөвийн тоо:", env.observation_space.n, " Үйлдлийн тоо:", env.action_space.n)
s, _ = env.reset(seed=SEED)
s2, r, term, trunc, _ = env.step(2)
print(f"Төлөв {s} --баруун--> төлөв {s2}, шагнал {r}, дууссан={term}")
print("Гулгамтгай орчинд P[0][2] =", gym.make('FrozenLake-v1', is_slippery=True).unwrapped.P[0][2])

def evaluate(env, policy, n=1000, max_steps=100):
    wins, steps = 0, []
    for i in range(n):
        s, _ = env.reset(seed=i)
        for t in range(max_steps):
            s, r, term, trunc, _ = env.step(policy(s))
            if term or trunc: break
        wins += r > 0; steps.append(t + 1)
    return wins / n, np.mean(steps)

for slip in [False, True]:
    e = gym.make('FrozenLake-v1', is_slippery=slip)
    sr, st = evaluate(e, lambda s: e.action_space.sample())
    print(f"Random policy, slippery={slip}: амжилт {sr:.1%}, дундаж алхам {st:.1f}")

def value_iteration(P, nS, nA, gamma=0.99, theta=1e-8):
    V = np.zeros(nS); it = 0
    while True:
        it += 1
        Q = np.array([[sum(p * (r + gamma * V[s2] * (not d)) for p, s2, r, d in P[s][a]) for a in range(nA)] for s in range(nS)])
        Vn = Q.max(1)
        if np.max(np.abs(Vn - V)) < theta: break
        V = Vn
    return V, Q.argmax(1), it

arrows = np.array(['←', '↓', '→', '↑'])
def show_policy(pi, desc):
    g = arrows[pi].reshape(desc.shape).astype(object)
    g[(desc == 'H')] = 'H'; g[(desc == 'G')] = 'G'
    return "\n".join(" ".join(r) for r in g)

vi_results = {}
for slip in [False, True]:
    e = gym.make('FrozenLake-v1', is_slippery=slip)
    V, pi, it = value_iteration(e.unwrapped.P, 16, 4)
    sr, st = evaluate(e, lambda s: pi[s])
    vi_results[slip] = (V, pi)
    print(f"\nslippery={slip}: {it} давталтад нийлсэн, бодлогын амжилт {sr:.1%}")
    print(show_policy(pi, desc)); print("V(s):\n", V.reshape(4, 4).round(3))

def q_learning(env, episodes=20000, alpha=0.1, gamma=0.99, eps_start=1.0, eps_end=0.01, eps_decay=0.9995, seed=SEED):
    rng = np.random.default_rng(seed)
    nS, nA = env.observation_space.n, env.action_space.n
    Q = np.zeros((nS, nA)); rewards, eps_hist = [], []
    eps = eps_start
    for ep in range(episodes):
        s, _ = env.reset(seed=int(rng.integers(1e9)))
        done, total = False, 0
        while not done:
            a = int(rng.integers(nA)) if rng.random() < eps else int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
            s2, r, term, trunc, _ = env.step(a)
            target = r + gamma * Q[s2].max() * (not term)
            Q[s, a] += alpha * (target - Q[s, a])
            s, total, done = s2, total + r, term or trunc
        rewards.append(total); eps_hist.append(eps)
        eps = max(eps_end, eps * eps_decay)
    return Q, rewards, eps_hist

t0 = time.time()
ql = {}
for slip, eps_n in [(False, 3000), (True, 20000)]:
    e = gym.make('FrozenLake-v1', is_slippery=slip)
    Q, rw, eh = q_learning(e, episodes=eps_n, alpha=0.1 if slip else 0.5, eps_decay=0.9995 if slip else 0.998)
    ql[slip] = (Q, rw, eh)
    sr, st = evaluate(e, lambda s: Q[s].argmax())
    agree = (Q.argmax(1) == vi_results[slip][1])[(desc.flatten() == 'F') | (desc.flatten() == 'S')].mean()
    print(f"\nQ-learning slippery={slip}: {eps_n} эпизод, greedy бодлогын амжилт {sr:.1%}, Value Iteration-тэй таарсан үйлдэл {agree:.0%}")
    print(show_policy(Q.argmax(1), desc))
print(f"\nХугацаа: {time.time() - t0:.1f} с")

fig, ax = plt.subplots(1, 2, figsize=(14, 4))
for slip, (Q, rw, eh) in ql.items():
    w = 100 if not slip else 500
    ax[0 if not slip else 1].plot(smooth(rw, w), label='амжилтын хувь (хөдөлгөөнт дундаж)')
    ax[0 if not slip else 1].plot(eh, label='ε', alpha=.6)
    ax[0 if not slip else 1].set_title(f"Q-learning сургалт, slippery={slip}"); ax[0 if not slip else 1].set_xlabel('эпизод'); ax[0 if not slip else 1].legend()
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for i, slip in enumerate([False, True]):
    im = ax[i].imshow(ql[slip][0].max(1).reshape(4, 4), cmap='viridis')
    for k in range(16):
        ax[i].text(k % 4, k // 4, f"{desc.flatten()[k]}\n{arrows[ql[slip][0][k].argmax()]}", ha='center', va='center', color='w')
    ax[i].set_title(f"max_a Q(s,a), slippery={slip}"); plt.colorbar(im, ax=ax[i])
plt.show()

e = gym.make('FrozenLake-v1', is_slippery=True)
configs = {'α=0.1, γ=0.99 (суурь)': dict(alpha=0.1, gamma=0.99),
           'α=0.5 (их сургалтын хурд)': dict(alpha=0.5, gamma=0.99),
           'γ=0.9 (ойрын шагнал)': dict(alpha=0.1, gamma=0.9),
           'ε тогтмол 1.0→ хурдан бууралт (0.99)': dict(alpha=0.1, gamma=0.99, eps_decay=0.99)}
for name, cfg in configs.items():
    Q, rw, _ = q_learning(e, episodes=10000, **cfg)
    sr, _ = evaluate(e, lambda s: Q[s].argmax())
    plt.plot(smooth(rw, 500), label=f"{name}: эцсийн амжилт {sr:.0%}")
plt.xlabel('эпизод'); plt.ylabel('амжилтын хувь'); plt.legend(fontsize=8); plt.title('Гиперпараметрийн нөлөө'); plt.show()

def td_control(env, method, episodes=500, alpha=0.5, gamma=1.0, eps=0.1, seed=SEED):
    rng = np.random.default_rng(seed)
    nS, nA = env.observation_space.n, env.action_space.n
    Q = np.zeros((nS, nA)); rewards = []
    pol = lambda s: int(rng.integers(nA)) if rng.random() < eps else int(rng.choice(np.flatnonzero(Q[s] == Q[s].max())))
    for ep in range(episodes):
        s, _ = env.reset(seed=int(rng.integers(1e9))); a = pol(s); total = 0; done = False
        while not done:
            s2, r, term, trunc, _ = env.step(a); a2 = pol(s2)
            nxt = Q[s2, a2] if method == 'sarsa' else Q[s2].max()
            Q[s, a] += alpha * (r + gamma * nxt * (not term) - Q[s, a])
            s, a, total, done = s2, a2, total + r, term or trunc
        rewards.append(total)
    return Q, rewards

cliff = gym.make(CLIFF, max_episode_steps=500)
runs = {m: [td_control(cliff, m, seed=k)[1] for k in range(5)] for m in ['sarsa', 'qlearning']}
for m, rr in runs.items():
    plt.plot(smooth(np.mean(rr, 0), 20), label=m)
plt.ylim(-150, 0); plt.xlabel('эпизод'); plt.ylabel('эпизодын нийт шагнал (ε=0.1 үед)'); plt.legend(); plt.title('CliffWalking: SARSA vs Q-learning'); plt.show()

cliff_arrows = np.array(['↑', '→', '↓', '←'])
for m in ['sarsa', 'qlearning']:
    Q, _ = td_control(cliff, m)
    path = cliff_arrows[Q.argmax(1)].reshape(4, 12).astype(object); path[3, 1:11] = 'C'; path[3, 11] = 'G'
    print(f"\n{m} — сурсан бодлого (C=хадан цохио):"); print("\n".join(" ".join(r) for r in path))
    s, _ = cliff.reset(); tot = 0
    for _ in range(100):
        s, r, term, trunc, _ = cliff.step(int(Q[s].argmax())); tot += r
        if term or trunc: break
    print("greedy бодлогын нийт шагнал:", tot)

class QNet(nn.Module):
    def __init__(self, n_in, n_out, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, n_out))
    def forward(self, x): return self.net(x)

def greedy_score(q, n=5, seed=10000):
    env = gym.make('CartPole-v1'); tot = []
    for i in range(n):
        s, _ = env.reset(seed=seed + i); done, R = False, 0
        while not done:
            with torch.no_grad(): a = int(q(torch.tensor(s, dtype=torch.float32)).argmax())
            s, r, term, trunc, _ = env.step(a); done, R = term or trunc, R + r
        tot.append(R)
    return np.mean(tot)

def train_dqn(total_steps=40000, gamma=0.99, lr=1e-3, batch=64, buf_size=50000, eps_start=1.0, eps_end=0.02,
              eps_decay_steps=10000, target_update=500, warmup=1000, eval_every=2000, seed=SEED):
    env = gym.make('CartPole-v1')
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    q, tq = QNet(4, 2), QNet(4, 2); tq.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    buf = deque(maxlen=buf_size); returns, evals = [], []
    best_score, best_state = -1, None
    s, _ = env.reset(seed=seed); R, ep = 0, 0
    for step in range(1, total_steps + 1):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / eps_decay_steps)
        if rng.random() < eps: a = int(rng.integers(2))
        else:
            with torch.no_grad(): a = int(q(torch.tensor(s, dtype=torch.float32)).argmax())
        s2, r, term, trunc, _ = env.step(a)
        buf.append((s, a, r, s2, float(term))); s, R = s2, R + r
        if term or trunc:
            returns.append(R); ep += 1; s, _ = env.reset(seed=seed + ep); R = 0
        if len(buf) >= warmup:
            idx = rng.integers(len(buf), size=batch)
            S, A, Rw, S2, D = map(np.array, zip(*[buf[i] for i in idx]))
            S, S2 = torch.tensor(S, dtype=torch.float32), torch.tensor(S2, dtype=torch.float32)
            A, Rw, D = torch.tensor(A), torch.tensor(Rw, dtype=torch.float32), torch.tensor(D)
            qsa = q(S).gather(1, A[:, None]).squeeze(1)
            with torch.no_grad(): y = Rw + gamma * tq(S2).max(1).values * (1 - D)
            loss = F.smooth_l1_loss(qsa, y)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10); opt.step()
        if step % target_update == 0: tq.load_state_dict(q.state_dict())
        if step % eval_every == 0:
            sc = greedy_score(q); evals.append((step, sc))
            if sc >= best_score: best_score, best_state = sc, copy.deepcopy(q.state_dict())
            print(f"Алхам {step:6d}  эпизод {ep:4d}  сүүлийн 10 эпизодын дундаж: {np.mean(returns[-10:]):6.1f}  greedy үнэлгээ: {sc:6.1f}  ε={eps:.2f}")
    q.load_state_dict(best_state)
    return q, returns, evals

t0 = time.time()
dqn, dqn_returns, dqn_evals = train_dqn()
print(f"Сургалтын хугацаа: {time.time() - t0:.0f} с")

plt.plot(dqn_returns, alpha=.4, label='эпизодын оноо'); plt.plot(range(19, len(dqn_returns)), smooth(dqn_returns, 20), label='20-ийн хөдөлгөөнт дундаж')
plt.axhline(500, ls='--', c='g', label='дээд оноо 500'); plt.xlabel('эпизод'); plt.ylabel('оноо (тэнцвэр барьсан алхам)')
plt.legend(); plt.title('DQN — CartPole-v1'); plt.show()
st, sc = zip(*dqn_evals)
plt.plot(st, sc, 'o-'); plt.xlabel('орчны алхам'); plt.ylabel('greedy бодлогын дундаж оноо'); plt.title('Сургалтын явц дахь greedy үнэлгээ'); plt.show()

env = gym.make('CartPole-v1')
scores = []
for i in range(20):
    s, _ = env.reset(seed=1000 + i); done, R = False, 0
    while not done:
        with torch.no_grad(): a = int(dqn(torch.tensor(s, dtype=torch.float32)).argmax())
        s, r, term, trunc, _ = env.step(a); done, R = term or trunc, R + r
    scores.append(R)
rand = []
for i in range(20):
    env.reset(seed=1000 + i); done, R = False, 0
    while not done:
        _, r, term, trunc, _ = env.step(env.action_space.sample()); done, R = term or trunc, R + r
    rand.append(R)
print(f"Сургасан DQN (greedy), 20 тоглолт: дундаж {np.mean(scores):.1f} ± {np.std(scores):.1f} (max 500)")
print(f"Санамсаргүй бодлого, 20 тоглолт:   дундаж {np.mean(rand):.1f}")
