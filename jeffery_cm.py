import matplotlib.pyplot as plt 
from matplotlib.collections import PolyCollection
import matplotlib.animation as animation 
from matplotlib.animation import FuncAnimation 
import numpy as np 
from scipy.integrate import solve_ivp 
from matplotlib.animation import FFMpegWriter


def get_airfoils(file_path, chord = 1.5):

    raw_data = np.loadtxt(file_path)

    zero_indices = np.where((raw_data[:, 0] == 0.0) & (raw_data[:, 1] == 0.0))[0]
    if len(zero_indices) > 1:
        split_idx = zero_indices[1]     
    else: 
        split_idx = len(raw_data) // 2 

    upper = raw_data[:split_idx]     
    lower = raw_data[split_idx:]

    x_loop = np.concatenate([upper[::-1, 0], lower[:, 0]])
    y_loop = np.concatenate([upper[::-1, 1], lower[:, 1]])
    
    x_loop = -x_loop

    x_loop *= chord
    y_loop *= chord
    
    x_loop = x_loop + (chord/2.0)

    return np.column_stack((x_loop, y_loop))

file_path = r"D:\Summer 2026\Summer Project\codes\Important_codes\n0012.dat_copy.txt"
airfoil_blueprint = get_airfoils(file_path, chord=1.5)

x, y = np.loadtxt(file_path, dtype=float, unpack=True)

def get_transformed_airfoils(current_points, current_thetas):
    transformed_list = []

    cos_th, sin_th = np.cos(current_thetas), np.sin(current_thetas)
    R = np.array([[cos_th, -sin_th], 
                    [sin_th,  cos_th]])
    
    rotated_shape = airfoil_blueprint @ R.T
    translated_shape = rotated_shape + current_points
    
    transformed_list.append(translated_shape)
    return transformed_list

def get_fluid_velocity(x_pos, y_pos, v1, gamma):
    r1_sq = (x_pos - v1[0])**2 + (y_pos - v1[1])**2 

    U1 = -(gamma[0] / (2 * np.pi * (r1_sq))) * (y_pos - v1[1])
    V1 =  (gamma[0] / (2 * np.pi * (r1_sq))) * (x_pos - v1[0])

    return U1 , V1

gamma = np.array([15.0])
vortex_center = np.array([0.0, 0.0])

t_start = 0
t_end = 30
t_steps = 300
t_eval = np.linspace(t_start, t_end, t_steps) 
delta_t = (t_end - t_start) / (t_steps - 1)

x_positions = np.zeros(t_steps)
y_positions = np.zeros(t_steps)
px_orientations = np.zeros(t_steps)
py_orientations = np.zeros(t_steps)

beta = 90
x_positions[0] = 4.0
y_positions[0] = 0.0
px_orientations[0] = np.cos(beta)
py_orientations[0] = np.sin(beta)

for t in range(0, t_steps - 1):
    # Current state variables at step t
    xp = x_positions[t]
    yp = y_positions[t]
    px = px_orientations[t]
    py = py_orientations[t]
    
    r_sq = (xp - vortex_center[0])**2 + (yp - vortex_center[1])**2 
    
    u_flow = -(gamma[0] / (2 * np.pi * r_sq)) * (yp - vortex_center[1])
    v_flow =  (gamma[0] / (2 * np.pi * r_sq)) * (xp - vortex_center[0])
    
    # analytical calculus derivatives
    factor = gamma[0] / (2 * np.pi * (r_sq**2))
    
    dU_dx =  -2 * factor * (xp - vortex_center[0]) * (yp - vortex_center[1])
    dU_dy = factor * (r_sq - 2 * (yp - vortex_center[1])**2)
    
    dV_dx =  -factor * (r_sq - 2 * (xp - vortex_center[0])**2)
    dV_dy = 2 * factor * (xp - vortex_center[0]) * (yp - vortex_center[1])
     
    #Jeffery's Equation 
    term_x = dU_dx * px + dU_dy * py
    term_y = dV_dx * px + dV_dy * py
    
    dqx_dt = term_x * (1 - px**2) - term_y * (px * py)
    dqy_dt = term_y * (1 - py**2) - term_x * (px * py)
    
    #forward euler step
    x_positions[t+1] = xp + u_flow * delta_t
    y_positions[t+1] = yp + v_flow * delta_t
    
    raw_qx_next = px + dqx_dt * delta_t
    raw_qy_next = py + dqy_dt * delta_t
    
    #re-normalization 
    magnitude = np.sqrt(raw_qx_next**2 + raw_qy_next**2)
    px_orientations[t+1] = raw_qx_next / magnitude
    py_orientations[t+1] = raw_qy_next / magnitude

   
x_grid = np.linspace(-5, 5, 20)
y_grid = np.linspace(-5, 5, 20) 
X, Y = np.meshgrid(x_grid, y_grid)

fig, ax = plt.subplots(figsize=(8, 7))
colorbar_container = [None] 
ax.set_xlim(-10,10)
ax.set_ylim(-10,10)

# x_cm = np.zeros(t_steps)
# y_cm = np.zeros(t_steps)

# hyp = 0.75 
# x_cm[0] = x_positions[0] + (hyp * np.cos(beta))
# y_cm[0] = y_positions[0] + (hyp * np.sin(beta))

initial_geometry = get_transformed_airfoils(np.array([x_positions[0], y_positions[0]]), np.arctan2(py_orientations[0], px_orientations[0]))
collection = PolyCollection(initial_geometry, facecolors='magenta', edgecolors='black', alpha=0.8, zorder=3)
ax.add_collection(collection)

def update(frame):
    ax.clear()
    ax.set_xlim(-10, 10)
    ax.set_ylim(-10, 10)
    ax.grid(True, linestyle='--', alpha=0.5
    )

    U_live, V_live = get_fluid_velocity(X, Y, vortex_center, gamma)
    speed_live = np.sqrt(U_live**2 + V_live**2)
    stream = ax.streamplot(X, Y, U_live, V_live, color=speed_live, linewidth=1.5, cmap='tab20b', zorder=1)

    if colorbar_container[0] is None: 
        colorbar_container[0] = fig.colorbar(stream.lines, ax=ax, label="Fluid Speed")

    ax.scatter(vortex_center[0], vortex_center[1], c='red', s=60, edgecolor='black', zorder=4)

    current_pos = np.array([x_positions[frame], y_positions[frame]])
    current_theta = np.arctan2(py_orientations[frame], px_orientations[frame])
    
    after_updating = get_transformed_airfoils(current_pos, current_theta)
    collection.set_verts(after_updating)
    ax.add_collection(collection) # Re-add inside clear context

    ax.set_title(f"Airfoil's orientation along the flow field due to Jeffery's equation (t = {frame})")

    return collection,


animation = FuncAnimation(fig, update, frames=t_steps, interval=30, blit=False)
writer = FFMpegWriter(fps=7, bitrate=2000)
animation.save("jeffery-cm.mp4", writer=writer)
plt.axis('equal') 
plt.legend()
plt.show()  
