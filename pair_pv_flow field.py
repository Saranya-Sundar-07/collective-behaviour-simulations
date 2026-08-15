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
gamma = np.array([-2.0, 5.0])                              # gamma value 
initial_positions = np.array([                             # positions 
    [0.0, 2.0],
    [0.0, 0.0]
])

initial_state = initial_positions.flatten()

t_start = 0 
t_end = 20 
t_steps = 100
t_eval = np.linspace(t_start, t_end, t_steps) 

# numerical method 
solution = solve_ivp(point_vortex,t_span = (t_start, t_end), y0 = initial_state, method = 'RK45', t_eval = t_eval, args = (gamma,), rtol = 1e-3, atol = 1e-7)

trajectories = solution.y.T.reshape((t_steps, len(gamma), 2))

x_grid = np.linspace(-5, 5, 20)
y_grid = np.linspace(-5, 5, 20) 
X, Y = np.meshgrid(x_grid, y_grid)

# # checking 1/r relation 

# distance_between_vortex_and_a_random_point = np.sqrt(dist_squared)
# print(distance_between_vortex_and_a_random_point)

# speed = np.sqrt(U**2 + V**2)

# slice_grid = y_grid.shape[0] // 2
# r_code = distance_between_vortex_and_a_random_point[slice_grid, :]
# speed_code = speed[slice_grid, :]


# ### analytical checking 
# r_manual = np.linspace(0.3, 10, 100)
# speed_manual = gamma[0] / (2 * np.pi * r_manual)

verify_fig, verify_ax = plt.subplots(figsize=(8, 7))

# verify_ax[0].scatter(r_code, speed_code, color='orange', edgecolor='black', s=30, zorder=3, label=r'Computer Simulated Grid Points')

# verify_ax[0].plot(r_manual, speed_manual, 'g-', linewidth=2.5, label=r'Theoretical: $v = \frac{|\gamma|}{2\pi r}$')
# verify_ax[0].set_xlabel('Distance from Vortex Center ($r$)')
# verify_ax[0].set_ylabel('Fluid Velocity Magnitude ($v$)')
# verify_ax[0].set_title('Comparison: Computer Simulation vs Theoretical $1/r$ Law')
# verify_ax[0].grid(True, linestyle=':', alpha=0.6)
# verify_ax[0].legend()


# plotting 

# strm = verify_ax.streamplot(X, Y, U_total, V_total, color=speed_total, linewidth=2, cmap='tab20b') 
# verify_fig.colorbar(strm.lines)

verify_ax.set_xlim(-10,10)
verify_ax.set_ylim(-10,10)
# verify_ax.set_title("Single point vortex flow field")

colors = ['red' if g > 0 
          else 'blue' for g in gamma]

for i in range(len(gamma)):
    verify_ax.plot(trajectories[:, i, 0], trajectories[:, i, 1], color=colors[i], alpha=0.3)

scat = verify_ax.scatter(trajectories[0, :, 0], trajectories[0, :, 1], c=colors, s=30, edgecolor='black', zorder=3)

stream_container = [None]
colorbar_container = [None]


def update(frame):

    if stream_container[0] is not None:
        stream_container[0].lines.remove()

        for a in verify_ax.get_children():
            if isinstance(a, matplotlib.patches.FancyArrowPatch):
                a.remove()

    v1_x, v1_y = trajectories[frame, 0, 0], trajectories[frame, 0, 1]
    v2_x, v2_y = trajectories[frame, 1, 0], trajectories[frame, 1, 1] 

    r1_sq = (X - v1_x)**2 + (Y - v1_y)**2 
    r2_sq = (X - v2_x)**2 + (Y - v2_y)**2 

    U1 = -(gamma[0] / (2 * np.pi * r1_sq)) * (Y - v1_y)
    V1 =  (gamma[0] / (2 * np.pi * r1_sq)) * (X - v1_x)

    U2 =  -(gamma[1] / (2 * np.pi * r2_sq)) * (Y - v2_y)
    V2 =  (gamma[1] / (2 * np.pi * r2_sq)) * (X - v2_x)

    U_live = U1 + U2 
    V_live = V1 + V2
    speed_live = np.sqrt(U_live**2 + V_live**2)

    stream_container[0] = verify_ax.streamplot(X, Y, U_live, V_live, color=speed_live, linewidth=1.5, cmap='tab20b')  

    if colorbar_container[0] is None: 
        colorbar_container[0] = verify_fig.colorbar(stream_container[0].lines, ax=verify_ax, label="Fluid Speed")

    scat.set_offsets(trajectories[frame])
    verify_ax.set_title(f"Flow Field for Two Point Vortices with Diff Sign Diff Strengths(gamma = -2.0, 5.0) (t = {frame})", fontsize = 8)

    return scat,

animation = FuncAnimation(verify_fig, update, frames=range(t_steps), interval=30, blit=False)
writer = FFMpegWriter(fps=4, bitrate=2000)
animation.save("pair_pv_flow_field_diff-sign-diff-strengths.mp4", writer=writer)
plt.axis('equal') 
plt.legend()
plt.show()  


# analytical calculation of time period 
# t = (8 * (np.pi)**2 * ((initial_positions[1] - initial_positions[0])/2)**2) / gamma[0] 
# print(t)

# numerical calculation 
# 1. crossing x axis
# 2. arc length 
# 3. time to reach maxima and minima 
# 4. measuring time in plot itself 
# 5. time taken to reach the starting point  

# 1. crossing x axis
y_coordinate = trajectories[:, 1, 1] 

start_search_frame = 5

crossings = np.where((y_coordinate[start_search_frame:-1] <= 0) & (y_coordinate[start_search_frame+1:] >0))[0]
if len(crossings) > 0:
    lap_index = crossings[0] + start_search_frame + 1
    t_numerical_crossing = t_eval[lap_index]
    print(t_numerical_crossing)