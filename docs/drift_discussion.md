# Drift in Swarm Training and Simulation

## Why drift persists

1. **Flat reward when “good”**  
   When a drone has ≥k neighbors, is out of the border margin, and not in the collision zone, reward is (neighborship_bonus + 0.1). There is **no gradient** with respect to:
   - position within the field (as long as you stay off the border),
   - velocity (moving vs staying still),
   - or distance to swarm centroid.

2. **No explicit cohesion**  
   The policy is never told “stay near the group.” It only gets:
   - count of neighbors (binary in range / not),
   - border distance,
   - collision proximity.  
   So a policy can keep k neighbors while the whole swarm drifts, or individual drones can drift as long as they stay in range.

3. **No velocity damping**  
   Physics has an acceleration limit but **no friction**. A small persistent bias in the policy’s mean action (e.g. speed slightly > 0 in one direction) produces constant motion. That bias can come from:
   - exploration,
   - function approximation error,
   - or the fact that “don’t move” is no better rewarded than “move slowly” when well-connected.

4. **No “unnecessary movement” penalty**  
   When connectivity is already good, there’s no incentive to reduce speed. So the policy can learn to keep moving a bit, which accumulates into drift.

---

## Options to reduce drift

### A. Velocity damping (friction)

- **Idea:** Each step, multiply velocity by a factor `< 1` (e.g. 0.95–0.99).  
- **Effect:** Small biased actions don’t integrate into unbounded drift; velocity tends to decay if the policy doesn’t keep pushing.  
- **Pros:** Simple, no new reward terms, no new obs.  
- **Cons:** Slows response to genuine “move toward neighbors” or “avoid border”; need to tune damping so it doesn’t make the swarm too sluggish.

### B. Speed penalty when well-connected

- **Idea:** When `num_conn >= k` and not in collision zone and not in border margin, add a small **negative** reward proportional to speed (or speed²).  
  E.g. `-0.01 * (speed / max_speed)` or `-0.005 * (speed / max_speed)**2`.  
- **Effect:** “If you’re already well-connected and safe, prefer moving less.” Reduces random wandering and drift.  
- **Pros:** Directly rewards “stay put when good”; no new observations.  
- **Cons:** Need to scale so it doesn’t dominate connectivity; might make policy too conservative when it should move (e.g. toward a disconnected drone).

### C. Cohesion / centering reward

- **Idea:** For each drone, compute centroid of (alive) neighbors or of its connected component. Add reward for being **closer** to that centroid (e.g. negative reward proportional to distance, or bonus for below a threshold).  
- **Effect:** Explicit “stay with the group” signal; counteracts both individual and collective drift.  
- **Pros:** Directly addresses drift; can use existing neighbor positions.  
- **Cons:** More code; need to define centroid (neighbors vs component); scaling vs other rewards; might pull swarm into a ball and affect spread.

### D. Add “distance to centroid” to observation

- **Idea:** Put (normalized) vector or distance from drone to swarm/component centroid into `own` (or a new slot).  
- **Effect:** Policy can learn “I’m far from center → move back.”  
- **Pros:** No new reward; policy learns when to correct.  
- **Cons:** Needs centroid computed; might not be enough if reward doesn’t encourage using it.

### E. Stronger / earlier border gradient

- **Idea:** Widen `BORDER_MARGIN` or make the penalty ramp start farther from the edge.  
- **Effect:** Drift toward the border gets punished earlier.  
- **Cons:** Doesn’t stop drift in open space; you already use 10% margin.

### F. Velocity in observation (already there)

- **Idea:** You already have `vx, vy` in `own`. So the policy *could* learn “I’m moving a lot → reduce action.”  
- **Why it’s not enough:** There’s no reward that says “low speed when well-connected is good,” so the policy has no incentive to use velocity to reduce drift.

---

## Recommended order to try

1. **B. Speed penalty when well-connected**  
   - Small term (e.g. scale 0.005–0.02) so that when `num_conn >= k`, not in collision, not in border margin, you subtract a bit for speed.  
   - Directly targets “don’t wander when things are good” and complements existing rewards.

2. **A. Velocity damping**  
   - E.g. after applying acceleration limit, do `velocity *= 0.98` (or make it configurable).  
   - Reduces accumulation of small biases without changing the reward structure.

3. **C. Cohesion reward**  
   - If drift is still strong, add a small bonus for being close to neighbor centroid (or component centroid), so “stay with the group” is explicitly rewarded.

If you want, we can implement (B) and (A) first and leave (C) as a follow-up.
