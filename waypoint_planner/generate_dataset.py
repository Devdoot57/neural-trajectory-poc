import os
import numpy as np
import heapq

# Robot Parameters & Kinematics
L1 = 0.6
L2 = 0.5
ROBOT_WIDTH = 0.05

def forward_kinematics(q):
    th1, th2 = q[0], q[1]
    x1, y1 = L1 * np.cos(th1), L1 * np.sin(th1)
    x2, y2 = x1 + L2 * np.cos(th1 + th2), y1 + L2 * np.sin(th1 + th2)
    return np.array([0, 0]), np.array([x1, y1]), np.array([x2, y2])

def point_to_segment_dist(p, a, b):
    ab = b - a
    ap = p - a
    if np.all(ab == 0): return np.linalg.norm(ap)
    t = np.clip(np.dot(ap, ab) / np.dot(ab, ab), 0.0, 1.0)
    return np.linalg.norm(p - (a + t * ab))

def is_collision(q, obs_center, obs_radius):
    p0, p1, p2 = forward_kinematics(q)
    return (point_to_segment_dist(obs_center, p0, p1) < obs_radius + ROBOT_WIDTH) or \
           (point_to_segment_dist(obs_center, p1, p2) < obs_radius + ROBOT_WIDTH)

def is_path_safe(q_start, q_end, obs_center, obs_radius, steps=20):
    for t in np.linspace(0, 1, steps):
        if is_collision(q_start + t * (q_end - q_start), obs_center, obs_radius): return False
    return True

# --- A* Planner ---
def astar_planner(q_start, q_target, obs_center, obs_radius, grid_resolution=100):
    if is_path_safe(q_start, q_target, obs_center, obs_radius):
        return [q_start, q_start + 0.33*(q_target - q_start), q_start + 0.66*(q_target - q_start), q_target]

    def get_grid_idx(q):
        idx = np.floor(((q + np.pi) / (2 * np.pi)) * grid_resolution)
        return (int(idx[0]) % grid_resolution, int(idx[1]) % grid_resolution)

    def get_q_from_idx(idx): return np.array(idx) * (2 * np.pi / grid_resolution) - np.pi

    start_idx, target_idx = get_grid_idx(q_start), get_grid_idx(q_target)
    open_set = [(0.0, start_idx)]
    came_from, g_score, collision_cache = {}, {start_idx: 0.0}, {}
    motions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    while open_set:
        _, current_idx = heapq.heappop(open_set)
        if current_idx == target_idx:
            path_idx = []
            while current_idx in came_from:
                path_idx.append(current_idx)
                current_idx = came_from[current_idx]
            path_idx.append(start_idx)
            path_idx.reverse()
            path_q = [get_q_from_idx(idx) for idx in path_idx]
            path_q[0], path_q[-1] = q_start, q_target
            return path_q

        for dx, dy in motions:
            neighbor_idx = ((current_idx[0] + dx) % grid_resolution, (current_idx[1] + dy) % grid_resolution)
            if neighbor_idx not in collision_cache:
                collision_cache[neighbor_idx] = False if neighbor_idx == target_idx else is_collision(get_q_from_idx(neighbor_idx), obs_center, obs_radius)
            if collision_cache[neighbor_idx]: continue

            tentative_g_score = g_score[current_idx] + np.linalg.norm([dx, dy]) * (2 * np.pi / grid_resolution)
            if neighbor_idx not in g_score or tentative_g_score < g_score[neighbor_idx]:
                came_from[neighbor_idx] = current_idx
                g_score[neighbor_idx] = tentative_g_score
                d_theta = np.abs(get_q_from_idx(target_idx) - get_q_from_idx(neighbor_idx))
                heapq.heappush(open_set, (tentative_g_score + np.linalg.norm(np.minimum(d_theta, 2*np.pi - d_theta)), neighbor_idx))
    return None


if __name__ == '__main__':
    DATASET_FILE = "spatial_planning_dataset.csv"
    N_SAMPLES = 20000

    print(f"Generating {N_SAMPLES} geometric samples...")
    dataset = []
    
    while len(dataset) < N_SAMPLES:
        q_s, q_t = np.random.uniform(-np.pi, np.pi, 2), np.random.uniform(-np.pi, np.pi, 2)
        obs_c, obs_r = np.random.uniform(-0.9, 0.9, 2), 0.2

        if is_collision(q_s, obs_c, obs_r) or is_collision(q_t, obs_c, obs_r): continue
        path = astar_planner(q_s, q_t, obs_c, obs_r)
        if path is None: continue
        
        w1, w2 = path[len(path)//3], path[(2*len(path))//3]
        dataset.append(np.concatenate([q_s, q_t, obs_c, w1, w2]))
        
        if len(dataset) % 1000 == 0: 
            print(f"Generated {len(dataset)} / {N_SAMPLES} paths...")
        
    np.savetxt(DATASET_FILE, np.array(dataset), delimiter=",")
    print(f"Dataset successfully saved to {DATASET_FILE}!")