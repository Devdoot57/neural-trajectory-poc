import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import heapq

# Robot Parameters
L1 = 0.6
L2 = 0.5
ROBOT_WIDTH = 0.05

def forward_kinematics(q):
    th1, th2 = q[0], q[1]
    x1 = L1 * np.cos(th1)
    y1 = L1 * np.sin(th1)
    x2 = x1 + L2 * np.cos(th1 + th2)
    y2 = y1 + L2 * np.sin(th1 + th2)
    return np.array([0, 0]), np.array([x1, y1]), np.array([x2, y2])

def point_to_segment_dist(p, a, b):
    ab = b - a
    ap = p - a
    if np.all(ab == 0): return np.linalg.norm(ap)
    t = np.dot(ap, ab) / np.dot(ab, ab)
    t = np.clip(t, 0.0, 1.0)
    closest = a + t * ab
    return np.linalg.norm(p - closest)

def is_collision(q, obs_center, obs_radius):
    p0, p1, p2 = forward_kinematics(q)
    d1 = point_to_segment_dist(obs_center, p0, p1)
    d2 = point_to_segment_dist(obs_center, p1, p2)
    return (d1 < obs_radius + ROBOT_WIDTH) or (d2 < obs_radius + ROBOT_WIDTH)

def is_path_safe(q_start, q_end, obs_center, obs_radius, steps=20):
    for t in np.linspace(0, 1, steps):
        q_curr = q_start + t * (q_end - q_start)
        if is_collision(q_curr, obs_center, obs_radius):
            return False
    return True

def astar_planner(q_start, q_target, obs_center, obs_radius, grid_resolution=100):
    """
    Uses A* search on a continuous-topology discretized joint space.
    """
    if is_path_safe(q_start, q_target, obs_center, obs_radius):
        return [q_start, q_start + 0.33*(q_target - q_start), 
                q_start + 0.66*(q_target - q_start), q_target]

    def get_grid_idx(q):
        normalized = (q + np.pi) / (2 * np.pi)
        idx = np.floor(normalized * grid_resolution)
        return (int(idx[0]) % grid_resolution, int(idx[1]) % grid_resolution)

    def get_q_from_idx(idx):
        return np.array(idx) * (2 * np.pi / grid_resolution) - np.pi

    start_idx = get_grid_idx(q_start)
    target_idx = get_grid_idx(q_target)

    open_set = []
    heapq.heappush(open_set, (0.0, start_idx))
    came_from = {}
    g_score = {start_idx: 0.0}

    motions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    
    # Cache collision calculations
    collision_cache = {}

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
            path_q[0] = q_start 
            path_q[-1] = q_target
            return path_q

        for dx, dy in motions:
            neighbor_idx = ((current_idx[0] + dx) % grid_resolution, 
                            (current_idx[1] + dy) % grid_resolution)
            
            if neighbor_idx not in collision_cache:
                if neighbor_idx == target_idx:
                    collision_cache[neighbor_idx] = False
                else:
                    neighbor_q = get_q_from_idx(neighbor_idx)
                    collision_cache[neighbor_idx] = is_collision(neighbor_q, obs_center, obs_radius)
            
            if collision_cache[neighbor_idx]:
                continue

            move_cost = np.linalg.norm([dx, dy]) * (2 * np.pi / grid_resolution)
            tentative_g_score = g_score[current_idx] + move_cost

            if neighbor_idx not in g_score or tentative_g_score < g_score[neighbor_idx]:
                came_from[neighbor_idx] = current_idx
                g_score[neighbor_idx] = tentative_g_score
                
                # Calculate shortest angular distance (accounting for wrap-around)
                target_q = get_q_from_idx(target_idx)
                neighbor_q = get_q_from_idx(neighbor_idx)
                d_theta = np.abs(target_q - neighbor_q)
                d_theta = np.minimum(d_theta, 2*np.pi - d_theta) 
                h_score = np.linalg.norm(d_theta)
                
                f_score = tentative_g_score + h_score
                heapq.heappush(open_set, (f_score, neighbor_idx))

    return None

def find_safe_waypoints(q_start, q_target, obs_center, obs_radius):
    """Wraps the A* planner and extracts the 1/3 and 2/3 waypoints."""
    full_path = astar_planner(q_start, q_target, obs_center, obs_radius)
    
    if full_path is None:
        return q_start, q_start
        
    idx_1 = len(full_path) // 3
    idx_2 = (2 * len(full_path)) // 3
    
    return full_path[idx_1], full_path[idx_2]

def generate_test_plots(num_plots=100, output_dir="test_plots"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print(f"Generating {num_plots} collision-avoidance scenarios in '{output_dir}/'...")

    count = 0
    while count < num_plots:
        # Randomly generate valid endpoints and obstacle
        q_start = np.random.uniform(-np.pi, np.pi, 2)
        q_target = np.random.uniform(-np.pi, np.pi, 2)
        obs_center = np.random.uniform(-0.9, 0.9, 2)
        obs_radius = 0.2

        if is_collision(q_start, obs_center, obs_radius) or is_collision(q_target, obs_center, obs_radius):
            continue

        # Only process scenarios where a straight line FAILS
        if is_path_safe(q_start, q_target, obs_center, obs_radius):
            continue

        # Find detours
        w1, w2 = find_safe_waypoints(q_start, q_target, obs_center, obs_radius)

        # Skip if solver failed to find a path
        if np.array_equal(w1, q_start):
            print("Warning: No valid path found for this scenario, skipping...")
            continue

        # Plot and save
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect('equal')
        ax.grid(True, linestyle='--', alpha=0.6)
        ax.set_title(f"Avoidance Scenario {count+1:03d}")

        # Draw Obstacle
        obs_circle = Circle(obs_center, obs_radius, color='red', alpha=0.5)
        ax.add_patch(obs_circle)

        # Draw Arm Sequence
        waypoints = [q_start, w1, w2, q_target]
        colors = plt.cm.viridis(np.linspace(0, 1, 4))
        
        for i, q in enumerate(waypoints):
            p0, p1, p2 = forward_kinematics(q)
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=colors[i], lw=5, alpha=0.8)
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=colors[i], lw=3, alpha=0.8)
            ax.plot([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]], 'ko', markersize=4)

        # Save and close
        plt.savefig(os.path.join(output_dir, f"scenario_{count+1:03d}.png"))
        plt.close(fig)
        
        count += 1
        if count % 10 == 0:
            print(f"Saved {count}/{num_plots} plots...")

    print("Batch generation complete! Check the 'test_plots' directory.")


if __name__ == '__main__':
    generate_test_plots()