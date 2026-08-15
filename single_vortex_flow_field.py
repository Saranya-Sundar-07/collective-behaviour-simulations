import matplotlib.pyplot as plt 
import numpy as np 
from matplotlib.animation import FuncAnimation 
from scipy.integrate import solve_ivp 

def point_vortex(t, state, gamma):
    N = len(gamma) 
    dstate_dt = np.zeros_like(state)

    positions = state.reshape((N,2))
    x = positions[:, 0]
    y = positions[:, 1]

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
gamma = np.array([5.0])                              # gamma value 
initial_positions = np.array([                       # positions 
    [0.0, 0.0] 
])

initial_state = initial_positions.flatten()

t_start = 0 
t_end = 20 
t_steps = 200
t_eval = np.linspace(t_start, t_end, t_steps) 

# numerical method 
solution = solve_ivp(point_vortex, t_span = (t_start, t_end), y0 = initial_state, method = 'RK45', t_eval = t_eval, args = (gamma,))

trajectories = solution.y.T.reshape((t_steps, len(gamma), 2))

# streamplot 
x_grid = np.linspace(-10, 10, 30)
y_grid = np.linspace(-10, 10, 30) 
X, Y = np.meshgrid(x_grid, y_grid)

vortex_x = initial_positions[:, 0]
vortex_y = initial_positions[:, 1]

dx_grid_point = X - vortex_x
dy_grid_point = Y - vortex_y

dist_squared = dx_grid_point**2 + dy_grid_point**2 

grid_factor = gamma[0] / (2 * np.pi * dist_squared)
U = -grid_factor * dy_grid_point 
V = grid_factor * dx_grid_point


# checking 1/r relation 

distance_between_vortex_and_a_random_point = np.sqrt(dist_squared)
print(distance_between_vortex_and_a_random_point)

speed = np.sqrt(U**2 + V**2)

slice_grid = y_grid.shape[0] // 2
r_code = distance_between_vortex_and_a_random_point[slice_grid, :]
speed_code = speed[slice_grid, :]

### manual checking 
r_manual = np.linspace(0.3, 10, 100)
speed_manual = gamma[0] / (2 * np.pi * r_manual)

verify_fig, verify_ax = plt.subplots(1, 2, figsize=(13, 6), width_ratios = [5,5])

verify_ax[0].scatter(r_code, speed_code, color='orange', edgecolor='black', s=30, zorder=3, label=r'Computer Simulated Grid Points')

verify_ax[0].plot(r_manual, speed_manual, 'g-', linewidth=2.5, label=r'Theoretical: $v = \frac{|\gamma|}{2\pi r}$')
verify_ax[0].set_xlabel('Distance from Vortex Center ($r$)')
verify_ax[0].set_ylabel('Fluid Velocity Magnitude ($v$)')
verify_ax[0].set_title('Comparison: Computer Simulation vs Theoretical $1/r$ Law')
verify_ax[0].grid(True, linestyle=':', alpha=0.6)
verify_ax[0].legend()

# plotting 

strm = verify_ax[1].streamplot(X, Y, U, V, color=speed, linewidth=2, cmap='tab20b') 
verify_fig.colorbar(strm.lines)

verify_ax[1].set_xlim(-10,10)
verify_ax[1].set_ylim(-10,10)
verify_ax[1].set_title("Single point vortex flow field")

colors = ['red' if g > 0 
          else 'blue' for g in gamma]

for i in range(len(gamma)):
    verify_ax[0].plot(trajectories[:, i, 0], trajectories[:, i, 1], color=colors[i], alpha=0.3)

scat = verify_ax[1].scatter(trajectories[0, :, 0], trajectories[0, :, 1], c='red', s=30, edgecolor='black', zorder=3)

def update(frame):
    scat.set_offsets(trajectories[frame])
    return scat,

animation = FuncAnimation(verify_fig, update, frames = t_steps, interval = 50 )
plt.show() 