import matplotlib.pyplot as plt 
import numpy as np 

num_points = 50
noise = np.linspace(0, 1, num_points)  # x-axis 
alignment = np.linspace(0, 10, num_points)  # y-axis 

xv, yv = np.meshgrid(noise, alignment) # creating grid 

P_grid = np.zeros_like(xv) # to store resulting order parameter 
M_grid = np.zeros_like(xv) # same 


N = 100            # number of fish 
dt = 0.04          # Time step integration delta
total_steps = 200

for i in range(num_points):
    for j in range(num_points):
        noise = xv[i, j]               # noise level
        I_parallel = yv[i, j]          # alignment strength 
        # I_attraction = 100   
        # I_parallel = 3


        r_pos = np.random.uniform(0, 100, size=(N, 2))
        theta = np.random.uniform(-np.pi, np.pi, size=N)

        p_sum, m_sum, tracked_steps = 0, 0, 0

        for t in range(total_steps):
            e_parallel = np.column_stack((np.cos(theta), np.sin(theta)))

            diff_r = r_pos[None, :, :] - r_pos[:, None, :]
            rho = np.linalg.norm(diff_r, axis=2) 
            # rho = 30 

            # Angular metrics between individuals
            phi_global = np.arctan2(diff_r[:, :, 1], diff_r[:, :, 0])
            theta_ij = (phi_global - theta[:, None] + np.pi) % (2 * np.pi) - np.pi
            phi_ij = (theta[None, :] - theta[:, None] + np.pi) % (2 * np.pi) - np.pi
           
            
            # Anisotropic visual perception weighting
            weight = 1.0 + np.cos(theta_ij)
            np.fill_diagonal(weight, 0.0)
            
            sum_weights = np.sum(weight, axis=1)
            safe_mask = sum_weights > 0
            behavioral_response = np.zeros(N)
            
            # attraction_term = np.sum(rho * np.sin(theta_ij) * weight, axis=1)
            alignment_term = np.sum(I_parallel * np.sin(phi_ij) * weight, axis=1)
            behavioral_response[safe_mask] = (noise + alignment_term[safe_mask]) / sum_weights[safe_mask]

            # update 
            theta = theta + (behavioral_response) * dt
            r_pos[:, 0] += np.cos(theta) * dt
            r_pos[:, 1] += np.sin(theta) * dt

            # after transient phase 
            if t > (total_steps // 2):
                p_step = np.linalg.norm(np.sum(e_parallel, axis=0)) / N
                
                ri_centered = r_pos - np.mean(r_pos, axis=0)
                radii = np.linalg.norm(ri_centered, axis=1)
                radii[radii == 0] = 1.0
                cross_products = ri_centered[:, 0] * e_parallel[:, 1] - ri_centered[:, 1] * e_parallel[:, 0]
                m_step = np.linalg.norm(np.sum(cross_products / radii)) / N
                
                p_sum += p_step
                m_sum += m_step
                tracked_steps += 1

        P_grid[i, j] = p_sum / tracked_steps
        M_grid[i, j] = m_sum / tracked_steps 

swarm_grid = (1.0 - P_grid) * (1.0 - M_grid)

rgb_map = np.zeros((num_points, num_points, 3))

rgb_map[:, :, 0] = P_grid  # Red Channel = Polarization Order Parameter (P)
rgb_map[:, :, 1] = M_grid  # Green Channel = Milling Order Parameter (M)
rgb_map[:, :, 2] = 0.0     # Blue Channel - Empty
rgb_map[:, :, 0] += swarm_grid * 0.6
rgb_map[:, :, 1] += swarm_grid *0.6

rgb_map = np.clip(rgb_map, 0.0, 1.0)

# phase diagram 
fig, ax = plt.subplots(figsize=(8, 6), dpi = 100)

ax.imshow(rgb_map, origin='lower', aspect='auto')

ax.set_xlabel('Noise Strength', fontsize=12)
ax.set_ylabel('Alignment Strength', fontsize=12)
ax.set_title('Phase diagram for model involving only vision', fontsize=13, fontweight='bold')

# visual indicators 
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='red', label='Schooling Phase (High P)'),
    Patch(facecolor='green', label='Milling Phase (High M)'),
    Patch(facecolor='yellow', label='Swarming Phase (Disordered)')
]  
ax.legend(handles=legend_elements, loc='upper right', facecolor='white', framealpha=0.9)
plt.show()
