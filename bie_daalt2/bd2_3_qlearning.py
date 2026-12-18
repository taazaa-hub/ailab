from pathlib import Path

import gymnasium as gym
import matplotlib.pyplot as plt
import numpy as np

folder = Path(__file__).parent
SEED = 42
EPISODES = 6000
ALPHA = 0.1
GAMMA = 0.99
EPSILON_START = 1.0
EPSILON_MIN = 0.02
EPSILON_DECAY = 0.999

rng = np.random.default_rng(SEED)
env = gym.make("CartPole-v1")
n_actions = int(env.action_space.n)

bins = [
    np.linspace(-2.4, 2.4, 5),
    np.linspace(-3.0, 3.0, 5),
    np.linspace(-0.21, 0.21, 9),
    np.linspace(-3.0, 3.0, 9),
]
Q = np.zeros([len(b) + 1 for b in bins] + [n_actions])


def discretize(observation):
    return tuple(int(np.digitize(value, b)) for value, b in zip(observation, bins))


def choose_action(state, epsilon):
    if rng.random() < epsilon:
        return int(rng.integers(n_actions))
    return int(np.argmax(Q[state]))


def evaluate(policy, episodes=100):
    totals = []
    for episode in range(episodes):
        observation, _ = env.reset(seed=10_000 + episode)
        total, done = 0, False
        while not done:
            observation, reward, terminated, truncated, _ = env.step(policy(observation))
            total += reward
            done = terminated or truncated
        totals.append(total)
    return np.mean(totals), np.std(totals)


epsilon = EPSILON_START
rewards = []
for episode in range(1, EPISODES + 1):
    observation, _ = env.reset(seed=SEED + episode)
    state = discretize(observation)
    total, done = 0, False
    while not done:
        action = choose_action(state, epsilon)
        observation, reward, terminated, truncated, _ = env.step(action)
        next_state = discretize(observation)
        target = reward + GAMMA * np.max(Q[next_state]) * (not terminated)
        Q[state][action] += ALPHA * (target - Q[state][action])
        state = next_state
        total += reward
        done = terminated or truncated
    rewards.append(total)
    epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)
    if episode % 500 == 0:
        print(f"Episode {episode}: сүүлийн 100-ийн дундаж = {np.mean(rewards[-100:]):.1f}, epsilon = {epsilon:.3f}")

random_mean, random_std = evaluate(lambda obs: int(rng.integers(n_actions)))
agent_mean, agent_std = evaluate(lambda obs: int(np.argmax(Q[discretize(obs)])))
print(f"\nСанамсаргүй агент: {random_mean:.1f} ± {random_std:.1f}")
print(f"Q-learning агент:  {agent_mean:.1f} ± {agent_std:.1f} (дээд оноо 500)")

moving = np.convolve(rewards, np.ones(100) / 100, mode="valid")
plt.figure(figsize=(10, 5))
plt.plot(rewards, alpha=0.25, label="Episode бүрийн оноо")
plt.plot(range(99, EPISODES), moving, label="100 episode-ийн дундаж")
plt.axhline(random_mean, color="gray", linestyle="--", label="Санамсаргүй агент")
plt.xlabel("Episode")
plt.ylabel("Нийт шагнал")
plt.title("Q-Learning сургалтын үр дүн (CartPole)")
plt.legend()
plt.tight_layout()
plt.savefig(folder / "bd2_3_qlearning.png", dpi=120)
plt.show()
env.close()
