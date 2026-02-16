# SwarmCon Training Modes

SwarmCon supports three training modes for learning drone swarm connectivity policies. Select the mode in the UI before starting training.

---

## 1. Evolutionary (per-drone)

**Mode ID:** `evolutionary`

**Description:** Each drone has its own policy. After each episode, the top-performing drones' policies are copied (with mutation) to replace the bottom performers.

### How it works

- **Policies:** 8 policies (one per drone: `drone_0`, `drone_1`, …)
- **Episode:** All 8 drones run one episode; each uses its own policy
- **Ranking:** Drones ranked by cumulative reward (sum of connectivity, collision, border over the episode)
- **Selection:** Top 30% of drones survive; bottom 70% are replaced by mutated copies of the top
- **Mutation:** Gaussian noise (std=0.04) added to weights when copying
- **Exploration:** Action noise (std=0.08) during training

### Weights format

```python
{
    "drone_0": state_dict,
    "drone_1": state_dict,
    ...
}
```

### Simulation

Uses the first policy (`drone_0`) for all drones.

### Pros / Cons

| Pros | Cons |
|------|------|
| Simple, no RLlib dependency | High variance in ranking (8 different policies) |
| Fast per episode | Selection often driven by luck |
| | No clear "best policy" signal |

---

## 2. Evolutionary (shared policy)

**Mode ID:** `evolutionary_shared`

**Description:** A population of policies is evolved. Each policy is evaluated by running a full episode where all drones use that same policy. Top policies replace bottom ones.

### How it works

- **Population:** 8 policies
- **Evaluation:** For each policy, run one episode with all 8 drones using that policy
- **Episode reward:** Mean of the 8 drones' cumulative rewards
- **Generation:** One generation = 8 episodes (one per policy)
- **Ranking:** Policies ranked by their episode mean reward
- **Selection:** Top 30% of policies survive; bottom 70% replaced by mutated copies
- **Mutation:** Gaussian noise (std=0.04)
- **Exploration:** Action noise (std=0.08)

### Weights format

```python
{
    "_mode": "evolutionary_shared",
    "population": [state_dict_0, state_dict_1, ...],
    "policy": best_policy_state_dict
}
```

### Simulation

Uses the best policy from the population for all drones.

### Pros / Cons

| Pros | Cons |
|------|------|
| Clear evaluation signal (one policy per episode) | 8 episodes per generation (slower) |
| Lower ranking variance | Still no gradient-based learning |
| All drones behave consistently per evaluation | |
| Better suited for convergence | |

---

## 3. RLlib PPO

**Mode ID:** `rllib`

**Description:** Proximal Policy Optimization (PPO) from Ray RLlib. Single shared policy trained with gradient-based reinforcement learning.

### How it works

- **Policy:** One shared policy (`shared_policy`) used by all drones
- **Algorithm:** PPO with value function bootstrapping
- **Model:** `SwarmFlexModel` (per-neighbor encoder + MLP)
- **Training:** Batched rollouts, PPO loss, learning rate 1e-4
- **Batch size:** 3200 (GPU) or 2400 (CPU)
- **Workers:** 4 env runners (when supported)

### Weights format

```python
{
    "_mode": "rllib",
    "weights": rllib_algo_weights
}
```

### Simulation

Uses the trained RLlib policy for all drones.

### Pros / Cons

| Pros | Cons |
|------|------|
| Temporal credit assignment | Requires Ray/RLlib |
| Value function bootstrapping | Heavier dependency |
| Gradient-based updates | Slower startup |
| Standard RL approach | |

---

## Comparison

| Aspect | Evolutionary (per-drone) | Evolutionary (shared) | RLlib PPO |
|--------|--------------------------|------------------------|-----------|
| Policies per episode | 8 different | 1 (all drones same) | 1 |
| Episodes per "generation" | 1 | 8 | N (batched) |
| Selection signal | Noisy (per-drone) | Clearer (per-policy) | N/A (gradient) |
| Dependencies | PyTorch only | PyTorch only | Ray, RLlib |
| Model | DronePolicy | DronePolicy | SwarmFlexModel |
| Learning | Evolution + mutation | Evolution + mutation | PPO loss |

---

## Environment (all modes)

- **Episodes:** 300 steps max, or until all drones are dead
- **Reward:** Cumulative connectivity, collision, border (see `env/swarm_env.py`)
- **Observation:** Own state + neighbor list (id, position, connected status)

---

## Configuration

Set mode via:

- **UI:** Training Status card → dropdown → Start Training
- **API:** `POST /train/config` with `{"train_mode": "evolutionary" | "evolutionary_shared" | "rllib"}`
- **Env:** `SWARMCON_TRAIN_MODE` when running the worker directly
