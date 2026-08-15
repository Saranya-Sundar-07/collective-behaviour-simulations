import matplotlib.pyplot as plt 
import matplotlib.patches 
from matplotlib.animation import FuncAnimation 
import numpy as np 
from scipy.integrate import solve_ivp 
from matplotlib.animation import FFMpegWriter 

def point_vortex(t, state, gamma):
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
        # velocity_x = 0 
        # velocity_y = 0
        for j in range(N):
            if i == j:
                continue 

            dx = x[i] - x[j]
            dy = y[i] - y[j]
            distance_squared = dx**2 + dy**2 

            if distance_squared<1e-8:
                continue 

            # point vortex formula 
            factor = array_gamma[j] / (2 * np.pi * distance_squared)
            dx_dt[i] += -factor * dy
            dy_dt[i] += factor * dx

    # dstate_dt.reshape((N, 2))[:, 0] = dx_dt
    # dstate_dt.reshape((N, 2))[:, 1] = dy_dt
    
    dstate_dt = np.column_stack((dx_dt, dy_dt)).flatten()
    return dstate_dt


# initial conditions 
N = 10
gamma = np.random.default_rng(seed=42) 
array_gamma =  gamma.uniform(-2, 2, size = (N))
print(array_gamma)
initial_positions = np.random.default_rng(seed=42)
array_initial_positions = initial_positions.uniform(-5, 5, size = (N,2))
# print(array_initial_positions)

initial_state = array_initial_positions.flatten()

t_start = 0
t_end = 30
t_steps = 60
t_eval = np.linspace(t_start, t_end, t_steps) 

# numerical method 
solution = solve_ivp(point_vortex,t_span = (t_start, t_end), y0 = initial_state, method = 'RK45', t_eval = t_eval, args = (array_gamma,), rtol = 1e-3, atol = 1e-7)
trajectories = solution.y.T.reshape(t_steps, N, 2)

# plotting 
fig, ax = plt.subplots(figsize = (7, 7))
ax.set_xlim(-20,20)
ax.set_ylim(-20,20)
ax.set_aspect('equal')

colors = ['red' if g > 0 
          else 'blue' for g in array_gamma]

for i in range(N):
    ax.plot(trajectories[:, i, 0], trajectories[:, i, 1], color=colors[i], alpha=0.3)

scat = ax.scatter(trajectories[0, :, 0], trajectories[0, :, 1], c=colors, s=30, edgecolor='black', zorder=3)

x_grid = np.linspace(-9, 9, 30)
y_grid = np.linspace(-9, 9, 30) 
X, Y = np.meshgrid(x_grid, y_grid)

stream_container = [None]
colorbar_container = [None]


def update(frame):

    if stream_container[0] is not None:
        stream_container[0].lines.remove()

        for a in ax.get_children():
            if isinstance(a, matplotlib.patches.FancyArrowPatch):
                a.remove()

    U_live = np.zeros_like(X)
    V_live = np.zeros_like(Y)

    for i in range(N):

        v_x, v_y = trajectories[frame, i, 0], trajectories[frame, i, 1]
        r_sq = (X - v_x)**2 + (Y - v_y)**2 

        factor = array_gamma[i] / (2 * np.pi * r_sq)
        U = - factor * (Y - v_y)
        V =  factor * (X - v_x)

        U_live += U
        V_live += V
        speed_live = np.sqrt(U_live**2 + V_live**2)

    stream_container[0] = ax.streamplot(X, Y, U_live, V_live, color=speed_live, linewidth=1.5, cmap='tab20b')  

    if colorbar_container[0] is None: 
        colorbar_container[0] = fig.colorbar(stream_container[0].lines, ax=ax, label="Fluid Speed")

    scat.set_offsets(trajectories[frame])

    ax.set_title(f"10 point vortices flow field with random locations and circulation strengths (t = {frame})", fontsize = 8)
    return scat,

animation = FuncAnimation(fig, update, frames=range(t_steps), interval=30, blit=False)
writer = FFMpegWriter(fps=5, bitrate=2000)
animation.save("10_random_pv_ff.mp4", writer=writer)
plt.axis('equal') 
plt.legend()
plt.show()  