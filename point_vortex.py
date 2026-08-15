import matplotlib.pyplot as plt 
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
            factor = gamma[j] / (2 * np.pi * distance_squared)
            dx_dt[i] += -factor * dy
            dy_dt[i] += factor * dx

    dstate_dt.reshape((N, 2))[:, 0] = dx_dt
    dstate_dt.reshape((N, 2))[:, 1] = dy_dt
    
    return dstate_dt



# initial conditions 
gamma = np.array([1.0, -1.0])
initial_positions = np.array([
    [0.0, 0.0],
    [1.5, 0.0]
])

initial_state = initial_positions.flatten()

t_start = 0
t_end = 15
t_steps = 300
t_eval = np.linspace(t_start, t_end, t_steps) 

# numerical method 
solution = solve_ivp(point_vortex,t_span = (t_start, t_end), y0 = initial_state, method = 'RK45', t_eval = t_eval, args = (gamma,))

trajectories = solution.y.T.reshape((t_steps, len(gamma), 2))

# plotting 
fig, ax = plt.subplots(figsize = (7,7))
ax.set_xlim(-6,6)
ax.set_ylim(-6,6)
ax.set_aspect('equal')

colors = ['red' if g > 0 
          else 'blue' for g in gamma]

for i in range(len(gamma)):
    ax.plot(trajectories[:, i, 0], trajectories[:, i, 1], color=colors[i], alpha=0.3)

scat = ax.scatter(trajectories[0, :, 0], trajectories[0, :, 1], c=colors, s=30, edgecolor='black', zorder=3)

def update(frame):
    scat.set_offsets(trajectories[frame])
    ax.set_title(f"Two Point Vortices with Opposite Circulation Strengths (gamma = 1,-1) (t = {frame})")
    return scat,

animation = FuncAnimation(fig, update, frames = range(t_steps), interval = 50)
writer = FFMpegWriter(fps = 20, bitrate = 2000) 
animation.save("point_vortex_opp.mp4", writer = writer) 
plt.axis('equal') 
plt.legend()
plt.show()  
