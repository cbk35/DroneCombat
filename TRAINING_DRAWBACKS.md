# Training Drawbacks Investigation

Investigation of settings that can cause learning failures (beyond episode count or reward magnitude).

## 1. Value Function Clipping (vf_clip_param) — CRITICAL

**Problem:** PPO clips the value function loss to `[0, vf_clip_param]`. The loss is `(V(s) - return)^2`. With returns ~-2500, the squared error can be 6.25e6. With `vf_clip_param=10`, the gradient is effectively zero — the value function never learns to predict returns.

**Effect:** Wrong value predictions → wrong advantages (GAE) → wrong policy gradient. The policy cannot learn.

**Fix applied:** `vf_clip_param=10` → `5000` (must exceed max squared error). Also `reward_scale=0.5` → `0.01` so returns are ~[-50, 1], reducing required vf_clip_param.

---

## 2. Reward Scale vs. Value Learning

**Problem:** `reward_scale=0.5` still yields returns ~-2500. The value function must predict these. Combined with tight vf_clip_param, value learning was blocked.

**Fix applied:** `reward_scale=0.5` → `0.01`. Returns now ~[-50, 1]. Gradient direction unchanged; magnitude scaled for stable value learning.

---

## 3. reward_border_only: Imbalanced Positive vs. Negative Signal

**Problem:** When safe (outside 50m margin): +0.08/step. When at edge: -18/step. Ratio 225:1. The policy gets a strong "punish" signal but very weak "reward" signal. Learning can stall because the gradient is dominated by "avoid border" with little positive reinforcement for "stay safe."

**Fix applied:** Safe reward +0.08 → +0.5. Ratio now 36:1. Stronger positive signal when policy does the right thing.

---

## 4. Gradient Clipping Too Tight

**Problem:** `grad_clip=0.5` limits policy updates. Can slow or prevent learning when gradients are naturally larger.

**Fix applied:** `grad_clip=0.5` → `1.0` (standard PPO default).

---

## 5. Logits Clamp in SwarmFlexModel

**Current:** `logits = torch.clamp(logits, -10.0, 10.0)` was added to prevent NaN. For Box action space with Normal distribution, this may limit action range. Monitor: if policy seems to saturate (always similar actions), consider relaxing or removing.

---

## 6. reward_border_only: Sparse Learning Signal

**Observation:** With only border penalties, the policy must learn "when norm_dist_to_border is low → move toward center." The observation includes `norm_dist_to_border` (0=at edge, 1=safe). The signal exists but may be weak if the policy does not prioritize it. Consider enabling connectivity rewards (`reward_border_only=False`) for richer learning signal once border avoidance is working.

---

## Summary of Changes

| Setting            | Before | After  | Reason                          |
|--------------------|--------|--------|----------------------------------|
| reward_scale       | 0.5    | 0.01   | Match value function scale       |
| vf_clip_param      | 10     | 5000   | Allow value function to learn    |
| grad_clip          | 0.5    | 1.0    | Allow normal policy updates      |
| safe reward (env)  | +0.08  | +0.5   | Stronger positive signal        |

Restart training to apply. Cancel current run, then Start Training again.
