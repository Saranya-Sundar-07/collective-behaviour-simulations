import matplotlib.pyplot as plt 
import matplotlib.patches 
import numpy as np 
from matplotlib.animation import FuncAnimation 
from scipy.integrate import solve_ivp 
from matplotlib.animation import FFMpegWriter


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


# initial conditions 
gamma = np.array([-2.0, 2.0, -2.0])                            # enter your gamma value 
initial_positions = np.array([                                 # enter your positions 
    [1.5, 0.0],
    [-1.5, 0.0],
    [0.0, 2.60]
])

initial_state = initial_positions.flatten()

t_start = 0 
t_end = 20
t_steps = 100
t_eval = np.linspace(t_start, t_end, t_steps) 

# numerical method  
solution = solve_ivp(point_vortex,t_span = (t_start, t_end), y0 = initial_state, method = 'RK45', t_eval = t_eval, args = (gamma,), rtol = 1e-3, atol = 1e-7)

trajectories = solution.y.T.reshape((t_steps, len(gamma), 2))

x_grid = np.linspace(-9, 9, 20)
y_grid = np.linspace(-9, 9, 20) 
X, Y = np.meshgrid(x_grid, y_grid)

fig, ax = plt.subplots(figsize=(8, 6))

ax.set_xlim(-20,20)
ax.set_ylim(-20,20)
# verify_ax.set_title("Single point vortex flow field")

colors = ['red' if g > 0 
          else 'blue' for g in gamma]

for i in range(len(gamma)):
    ax.plot(trajectories[:, i, 0], trajectories[:, i, 1], color=colors[i], alpha=0.3)

scat = ax.scatter(trajectories[0, :, 0], trajectories[0, :, 1], c=colors, s=30, edgecolor='black', zorder=3)

stream_container = [None]
colorbar_container = [None]

def update(frame):

    if stream_container[0] is not None:
        stream_container[0].lines.remove()

        for a in ax.get_children():
            if isinstance(a, matplotlib.patches.FancyArrowPatch):
                a.remove()

    v1_x, v1_y = trajectories[frame, 0, 0], trajectories[frame, 0, 1]
    v2_x, v2_y = trajectories[frame, 1, 0], trajectories[frame, 1, 1] 
    v3_x, v3_y = trajectories[frame, 2, 0], trajectories[frame, 2, 1] 

    r1_sq = (X - v1_x)**2 + (Y - v1_y)**2 
    r2_sq = (X - v2_x)**2 + (Y - v2_y)**2 
    r3_sq = (X - v3_x)**2 + (Y - v3_y)**2 

    U1 = - (gamma[0] / (2 * np.pi * r1_sq)) * (Y - v1_y)
    V1 = (gamma[0] / (2 * np.pi * r1_sq)) * (X - v1_x)

    U2 = - (gamma[1] / (2 * np.pi * r2_sq)) * (Y - v2_y)
    V2 = (gamma[1] / (2 * np.pi * r2_sq)) * (X - v2_x)

    U3 = - (gamma[2] / (2 * np.pi * r3_sq)) * (Y - v3_y)
    V3 = (gamma[2] / (2 * np.pi * r3_sq)) * (X - v3_x)

    U_live = U1 + U2 + U3
    V_live = V1 + V2 + V3
    speed_live = np.sqrt(U_live**2 + V_live**2)

    stream_container[0] = ax.streamplot(X, Y, U_live, V_live, color=speed_live, linewidth=1.5, cmap='tab20b')  

    if colorbar_container[0] is None: 
        colorbar_container[0] = fig.colorbar(stream_container[0].lines, ax= ax, label="Fluid Speed")

    scat.set_offsets(trajectories[frame])

    ax.set_title(f"Flow field for three point vortices (t = {frame})")

    return scat,


animation = FuncAnimation(fig, update, frames=t_steps, interval=30, blit=False)
writer = FFMpegWriter(fps=7, bitrate=2000)
animation.save("3-vortices-flow-field.mp4", writer=writer)
plt.axis('equal') 
plt.legend()
plt.show()  
