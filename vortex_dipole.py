import numpy as np 
import matplotlib.pyplot as plt 
from matplotlib.animation import FuncAnimation 
import matplotlib.patches
from matplotlib.animation import FFMpegWriter 

dipole_strength = 10.0                   
t_steps = 150
y_positions = np.linspace(-4, 4, t_steps) 

x_grid = np.linspace(-5, 5, 50)
y_grid = np.linspace(-5, 5, 50) 
X, Y = np.meshgrid(x_grid, y_grid)

fig, ax = plt.subplots(figsize=(8, 7))
ax.set_xlim(-10, 10)
ax.set_ylim(-10, 10)
ax.grid(visible = True, linestyle = '--')
scat = ax.scatter([0], [y_positions[0]], c='green', s=50, edgecolor='black', zorder=3)

stream_container = [None]
colorbar_container = [None]

def update(frame):
    # Remove old streamplot lines and arrows
    if stream_container[0] is not None:
        stream_container[0].lines.remove()
        for a in ax.get_children():
            if isinstance(a, matplotlib.patches.FancyArrowPatch):
                a.remove()

    # Current position of the single dipole center (always at x = 0)
    xc, yc = 0.0, y_positions[frame]

    # Relative coordinates from the dipole center to the grid points
    dX = X - xc
    dY = Y - yc
    r_sq = dX**2 + dY**2 + 1e-2 
    
    # vortex dipole (1/r^2) 
    factor = (dipole_strength / (2 * np.pi)) / (r_sq**2)
    U_live = factor * (2 * dX * dY)
    V_live = factor * (dY**2 - dX**2)
    speed_live = np.sqrt(U_live**2 + V_live**2)

    # Draw updated streamplot
    stream_container[0] = ax.streamplot(
        X, Y, U_live, V_live, 
        color=speed_live, 
        linewidth=1.2, 
        cmap='tab20c', 
        density=1.2,
        zorder=2
    )  

    if colorbar_container[0] is None: 
        colorbar_container[0] = fig.colorbar(stream_container[0].lines, ax= ax, label="Fluid Speed")


    # Update the visual position of the single dipole center
    scat.set_offsets([[xc, yc]])

    ax.set_title(f"Vortex Dipole (dipole_strength = 10.0) (t = {frame})")

    return scat,

animation = FuncAnimation(fig, update, frames = range(t_steps), interval = 50)
writer = FFMpegWriter(fps = 5, bitrate = 2000) 
animation.save("vortex_dipole.mp4", writer = writer) 
plt.axis('equal') 
plt.legend()
plt.show()  