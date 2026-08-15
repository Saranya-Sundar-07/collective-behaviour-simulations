import matplotlib.pyplot as plt 
import matplotlib.patches 
from matplotlib.collections import PolyCollection
from matplotlib.animation import FuncAnimation 
import numpy as np 
from scipy.integrate import solve_ivp 
from matplotlib.animation import FFMpegWriter 

        
#get the airfoils 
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
    
    return np.column_stack((x_loop, y_loop))

file_path = r"D:\Summer 2026\Summer Project\codes\Important_codes\n0012.dat_copy.txt"
airfoil_blueprint = get_airfoils(file_path, chord=1.5)

x, y = np.loadtxt(file_path, dtype=float, unpack=True)

#rotating the airfoils
def get_transformed_airfoils(current_points, current_thetas):
    transformed_list = []
    for i in range(2):
        th = current_thetas[i]
        pos = current_points[i]

        cos_th, sin_th = np.cos(th), np.sin(th)
        R = np.array([[cos_th, -sin_th], 
                      [sin_th,  cos_th]])
        
        rotated_shape = airfoil_blueprint @ R.T
        translated_shape = rotated_shape + pos
        
        transformed_list.append(translated_shape)
    return transformed_list

#point vortex 
def point_vortex(t, state, gamma):
    N = len(gamma) 
    dstate_dt = np.zeros_like(state)

    # reshape - need to verify 
    positions = state.reshape((N,2))
    x = positions[:, 0]
    y = positions[:, 1]

    # initializing arrays 
    dx_dt = np.zeros(N)
    dy_dt = np.zeros(N)

# looping through each vortex 
    for i in range(N):
        for j in range(N):
            if i == j:
                continue 

            dx = x[i] - x[j]
            dy = y[i] - y[j]
            distance_squared = dx**2 + dy**2 

            if distance_squared<1e-8:
                continue 

            # point vortex formula 
            factor = gamma[j] / (2 * np.pi * distance_squared)
            dx_dt[i] += -factor * dy
            dy_dt[i] += factor * dx

    dstate_dt.reshape((N, 2))[:, 0] = dx_dt
    dstate_dt.reshape((N, 2))[:, 1] = dy_dt
    
    return dstate_dt

def get_fluid_velocity(x_pos, y_pos, v1, v2, gamma):
    r1_sq = (x_pos - v1[0])**2 + (y_pos - v1[1])**2 
    r2_sq = (x_pos - v2[0])**2 + (y_pos - v2[1])**2 

    U1 = -(gamma[0] / (2 * np.pi * (r1_sq))) * (y_pos - v1[1])
    V1 =  (gamma[0] / (2 * np.pi * (r1_sq))) * (x_pos - v1[0])

    U2 = -(gamma[1] / (2 * np.pi * (r2_sq))) * (y_pos - v2[1])
    V2 =  (gamma[1] / (2 * np.pi * (r2_sq))) * (x_pos - v2[0])

    return (U1 + U2), (V1 + V2)


# initial conditions 
gamma = np.array([2.0, 2.0])                              # gamma value 
initial_positions = np.array([                            # positions 
    [2.0, 2.0],
    [0.0, 0.0]
])

initial_state = initial_positions.flatten()

t_start = 0 
t_end = 20 
t_steps = 100
t_eval = np.linspace(t_start, t_end, t_steps) 
delta_t = (t_end - t_start) / (t_steps - 1)

# numerical method 
solution = solve_ivp(point_vortex,t_span = (t_start, t_end), y0 = initial_state, method = 'RK45', t_eval = t_eval, args = (gamma,), rtol = 1e-3, atol = 1e-7)
trajectories = solution.y.T.reshape((t_steps, len(gamma), 2))

airfoil_position = [np.array([5.0, 0.0]), np.array([1.0, 0.0])]
airfoil_angle = [np.radians(15), np.radians(5)]

x_grid = np.linspace(-6, 6, 20)
y_grid = np.linspace(-6, 6, 20) 
X, Y = np.meshgrid(x_grid, y_grid)

fig, ax = plt.subplots(figsize=(8, 7))
ax.set_xlim(-10,10)
ax.set_ylim(-10,10)

transformed_airfoil = get_transformed_airfoils(airfoil_position, airfoil_angle)
collection = PolyCollection(transformed_airfoil, facecolors='magenta', edgecolors='black', alpha=0.8)
ax.add_collection(collection)

stream_container = [None]
colorbar_container = [None]

colors = ['red' if g > 0 
          else 'blue' for g in gamma]

for i in range(len(gamma)):
    ax.plot(trajectories[:, i, 0], trajectories[:, i, 1], color=colors[i], alpha=0.3)

scat = ax.scatter(trajectories[0, :, 0], trajectories[0, :, 1], c=colors, s=30, edgecolor='black', zorder=3)

def update(frame):
    global airfoil_position, airfoil_angle

    if stream_container[0] is not None:
        stream_container[0].lines.remove()
        for a in ax.get_children():
            if isinstance(a, matplotlib.patches.FancyArrowPatch):
                a.remove()

    v1 = trajectories[frame, 0]
    v2 = trajectories[frame, 1] 

    U_live, V_live = get_fluid_velocity(X, Y, v1, v2, gamma)
    speed_live = np.sqrt(U_live**2 + V_live**2)

    stream_container[0] = ax.streamplot(X, Y, U_live, V_live, color=speed_live, linewidth=1.5, cmap='tab20b', zorder=1)  

    if colorbar_container[0] is None: 
        colorbar_container[0] = fig.colorbar(stream_container[0].lines, ax=ax, label="Fluid Speed")

    if frame > 0:
        new_positions = []
        new_angles = []
        
        for idx in range(len(airfoil_position)):
            pos = airfoil_position[idx]
            
            u_flow, v_flow = get_fluid_velocity(pos[0], pos[1], v1, v2, gamma)
            
            pos_new = pos + np.array([u_flow, v_flow]) * delta_t
            
            angle_new = np.arctan2(v_flow, u_flow)
            
            new_positions.append(pos_new)
            new_angles.append(angle_new)
            
        airfoil_position = new_positions
        airfoil_angle = new_angles

    airfoils_geometry = get_transformed_airfoils(airfoil_position, airfoil_angle)
    collection.set_verts(airfoils_geometry)

    scat.set_offsets(trajectories[frame])

    ax.set_title(f"Airfoils following the Flow Field of Point Vortices (t = {frame})")

    return scat, collection

animation = FuncAnimation(fig, update, frames = range(t_steps), interval = 50)
writer = FFMpegWriter(fps = 5, bitrate = 2000) 
animation.save("airfoil-follows-flowfield-of-vortices.mp4", writer = writer) 
plt.axis('equal')  
plt.legend()
plt.show()  