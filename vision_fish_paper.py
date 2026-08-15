"""
I_parallel and noise - can be changed (same as paper)

This file contains potential code for the simulation done in 
"Model of Collective Fish Behavior with Hydrodynamic Interactions" paper 

# It does not include hydrodynamics 
hence swarming, schooling and milling - three phases can be observed here 
turning phase will be observed if hydrodynamics is incorporated. 

The simulation is mostly done with the help of numpy, scipy and matplotlib libraries. 

Parameters which needs to be changed to observe the different phases (values accrd to paper)

Swarming: I_parallel = 0.5 ; I_noise = 0.8
Schooling: I_parallel = 9 ; I_noise = 0.5
Milling: I_parallel = 1.5 ; I_noise = 0.3 
"""
# importing all the necessary libs
import numpy as np 
import numba as nb 
from scipy.spatial import Voronoi, voronoi_plot_2d
import matplotlib.pyplot as plt 
from matplotlib.collections import PolyCollection
from matplotlib.animation import FuncAnimation
from matplotlib.animation import FFMpegWriter

r""""
# important parameters 

v - constant speed relative to the flow 
kp (m^-1 s^-1) - attraction of each individual to its voronoi neighbours 
kv (m^-1) - alignment with it's neighbours
σ (rad s^-1/2) - standard deviation 

S = π(r0)^2 - swimmer surface 
r0 - length  

length scale - (v/kp)^1/2
timescale - 1/(v*kp)1/2

I_{\parallel} - alignment intensity = kv(v/kp)^1/2
I_{n} - noise = σ(v*kp)^-1/4
I_{f} - dipole intensity = (S*kp)/v 

dr/dt = e_{parallel}
"""
# incorporating airfoils by NACA UIUC airfoil database  
# splitting the upper and lower dataset points 

def load_clean_airfoil_blueprint(file_path, chord=0.8):
   
    # Load all valid coordinates, ignoring the empty/blank line separation
    raw_data = np.loadtxt(file_path)

    # Identify where the lower surface starts (the second occurrence of 0, 0)
    # We find where x == 0 and y == 0 after index 0
    zero_indices = np.where((raw_data[:, 0] == 0.0) & (raw_data[:, 1] == 0.0))[0]
    split_idx = zero_indices[1] if len(zero_indices) > 1 else len(raw_data) // 2
    
    upper = raw_data[:split_idx]     # Nose to tail (top)
    lower = raw_data[split_idx:]     # Nose to tail (bottom)
    
    # To create a perfect closed loop without zig-zagging through the middle:
    # 1. Flip the upper coordinates so we trace backwards from tail to nose
    # 2. Append the lower coordinates tracing forwards from nose to tail
    x_loop = np.concatenate([upper[::-1, 0], lower[:, 0]])
    y_loop = np.concatenate([upper[::-1, 1], lower[:, 1]])
    
    # Pivot adjustment: Shift the nose from (0,0) to look forward.
    # Moving the x coordinates back by 1.0 means the nose is at (0,0) 
    # and the body trails nicely along the negative x-axis behind it.
    x_loop = -x_loop
    
    # scaling factor
    x_loop *= chord
    y_loop *= chord
    
    return np.column_stack((x_loop, y_loop))

# getting the airfoils 
file_path = r"D:\Summer 2026\Summer Project\codes\Important_codes\n0012.dat_copy.txt"
airfoil_blueprint = load_clean_airfoil_blueprint(file_path, chord=0.7)

x, y = np.loadtxt(file_path, dtype=float, unpack=True)

points = np.random.rand(100,2) * 20 
theta = np.random.uniform(-np.pi, np.pi, 100)
v = 1.0
delta_t = 0.1

# plot characteristics 
fig, ax = plt.subplots(figsize=(7, 7))    
ax.set_facecolor("#1a1a24")

# characteristics of airfoil 
collection = PolyCollection([], facecolors='cyan', edgecolors='white', alpha=0.8)
ax.add_collection(collection)

# rotating the airfoils 
def get_transformed_airfoils(current_points, current_thetas):
    transformed_list = []
    for i in range(100):
        th = current_thetas[i]
        pos = current_points[i]

        cos_th, sin_th = np.cos(th), np.sin(th)
        R = np.array([[cos_th, -sin_th], 
                      [sin_th,  cos_th]])
        
        rotated_shape = airfoil_blueprint @ R.T
        translated_shape = rotated_shape + pos
        
        transformed_list.append(translated_shape)
    return transformed_list

# getting positions 
def update(frame):
    global points, theta

    # voronoi diagram 
    vor = Voronoi(points)
    neighbors = [set() for _ in range(100)] # partially clear 

    # populate neighbors 
    for [i,j] in vor.ridge_points:
        neighbors[i].add(j)
        neighbors[j].add(i)

    new_thetas = np.zeros(100)
    new_points = np.zeros((100, 2))

    # calculate visual weights 
    for i in range(100):

        total_force = 0.0
        total_weight = 0.0 
        I_parallel = 0.5   # should be changed to observe different phases     
        I_noise = 0.8    # should be changed to observe different phases 

        for j in neighbors[i]:    
            rij = points[j] - points[i]
            ρij = np.linalg.norm(rij)               

            # forward unit vector 
            ei = (np.cos(theta[i]), np.sin(theta[i]))

            # viewing angle 
            θij =  np.arctan2(rij[1], rij[0]) - theta[i]

            # weight 
            W = 1 + np.cos(θij) 

            # alignment angle 
            phi_ij = theta[j] -  theta[i]

            # attraction 
            attraction = ρij*np.sin(θij) 
            # alignment 
            alignment = I_parallel * np.sin(phi_ij) 

            # combined 
            combined_force = attraction + alignment
            total_force = total_force + (W * combined_force)
            total_weight = total_weight + W

        # in case total weight becomes 0 
        if total_weight > 0:
            w_social = total_force/total_weight
        else:
            w_social = 0.0

        # noise 
        randnormalspace = np.random.normal(0, 1)
        dtheta_dt = w_social + (I_noise * randnormalspace)

        # xi and yi 
        xi = points[i][0]
        yi = points[i][1]

        #euler method - update heading 
        theta_new = theta[i] + ((dtheta_dt) * delta_t)
        x_new = xi + ((v*np.cos(theta_new)) * delta_t)
        y_new = yi + ((v*np.sin(theta_new)) * delta_t)

        new_thetas[i] = theta_new  
        new_points[i] = [x_new, y_new]

        ax.set_title(f"Swarming Phase - I_parallel = 0.5; I_noise = 0.8 (t = {frame})")

    #update 
    theta = new_thetas
    points = new_points

    center_x = np.mean(points[:,0])
    center_y = np.mean(points[:,1])

    view_radius = 25 

    ax.set_xlim(center_x - view_radius, center_x + view_radius)
    ax.set_ylim(center_y - view_radius, center_y + view_radius)

    airfoils = get_transformed_airfoils(points, theta)
    collection.set_verts(airfoils)
    
    return collection, ax 

time_steps = range(0, 3000, 3)

animation = FuncAnimation(fig, update, frames=time_steps, interval=30, blit=False)
writer = FFMpegWriter(fps=15, bitrate=2000)
animation.save("swarming_phase.mp4", writer=writer)
plt.axis('equal') 
plt.legend()
plt.show()  
