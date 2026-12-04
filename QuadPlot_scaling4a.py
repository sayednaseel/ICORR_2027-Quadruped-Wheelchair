# QuadPlot_scaling4a
# Code to plot output data from Unitree quaruped
# Scaling output data from Go2W to Quadruped wheelchair
# Plots battery energy usaage
# Settings: 
# Select dataset to analyze. Line 30, Select time range for analysis. LIne 58-61, Select leg and joints for side/side plot. Line 296-299


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


## Switches to turn on anf off figures
graph_Ang        = True
graph_AngVel     = True
graph_Torque     = True
graph_Power      = True
graph_PowerTot   = True



from IPython.display import clear_output
plt.close('all')
clear_output()
# run_line_magic('reset', '-f')


## Select dataset
# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))
csv_file = os.path.join(script_dir, 'Stairs 2 block back', 'Go2W_Data.csv') # t 25 to 31
#csv_file = os.path.join(script_dir, 'MAKO Unitree controller 20kg-loaded flat', 'Go2W_time_Data.csv') # t 9 to 15




if not os.path.exists(csv_file):
    raise FileNotFoundError(f"CSV file not found: {csv_file}")


# Read the CSV file
df = pd.read_csv(csv_file)


# # Only for 'MAKO Unitree controller 20kg-loaded flat'. Timestamp isntead of tiem recording. assume 2 ms timestep. 
# fs = 500.0  # Hz
# time_s = pd.Series(df.index / fs)
# time_s = time_s - time_s[0]   # starts at 0
# # for all other datasets
time_s=df['Time']

## Select time range for analysis
#MAKO 20kg peak power range: 8 to 16 seconds
# MAKO 20 kg Peak torque range 57 to 61 seconds
#'Stairs 2 block back' 25 to 36
idx_start = np.searchsorted(time_s,0)
idx_end   = np.searchsorted(time_s, max(time_s))
idx_start = np.searchsorted(time_s,25)
idx_end   = np.searchsorted(time_s,31)

# %% Each leg figures

# Define leg structure (4 motors per leg)
legs = {
    'Front Right (Leg 0)': [0, 1, 2, 12],
    'Front Left (Leg 1)': [3, 4, 5, 13],
    'Rear Right (Leg 2)': [6, 7, 8, 14],
    'Rear Left (Leg 3)': [9, 10, 11, 15]
}

# Motor names for each position in a leg
motor_names = ['AbAd', 'Hip', 'Knee', 'Wheel']



# %% Clipping data to relevant sections

cols_Ang = [f'JointPosition{i}' for i in range(16)]
cols_AngVel = [f'JointVelocity{i}' for i in range(16)]
cols_Torque = [f'JointTorque{i}' for i in range(16)]
df_Ang = df[cols_Ang]
df_AngVel = df[cols_AngVel]
df_torque = df[cols_Torque]
cols_Power = [f'JointPower{i}' for i in range(16)]
df_Power = pd.DataFrame(df_AngVel.values * df_torque.values, columns=cols_Power, index=df_AngVel.index)







df_Ang2 = df_Ang.iloc[idx_start:idx_end]
df_AngVel2 = df_AngVel.iloc[idx_start:idx_end]
df_torque2 = df_torque.iloc[idx_start:idx_end]
df_Power2 = df_Power.iloc[idx_start:idx_end]
time_s2    = time_s[idx_start:idx_end]

df_Ang2      = df_Ang2.reset_index(drop=True)
df_AngVel2   = df_AngVel2.reset_index(drop=True)
df_torque2   = df_torque2.reset_index(drop=True)
df_Power2    = df_Power2.reset_index(drop=True)
time_s2      = time_s2.reset_index(drop=True)




# Scaling the data
M_Go2W=18
H_Go2W =0.5
M_quadWC=150
#H_quadWC=0.6
H_quadWC=0.5 # checking for hound 0.5 m height. 
g=9.81
tpend_Go2W=2*np.pi*np.sqrt(H_Go2W/9.81) # pendulum time for Go2W of 0.5 m height
Torque_ND=df_torque2/(M_Go2W*(H_Go2W/tpend_Go2W)**2)
tpend_quadWC=2*np.pi*np.sqrt(H_quadWC/g) # pendulum time for wheelchair of 0.6 m height

df_AngScaled = df_Ang2
df_AngVelScaled = (df_AngVel2*tpend_Go2W)/tpend_quadWC
df_torqueScaled = Torque_ND*(M_quadWC*(H_quadWC/tpend_quadWC)**2)
df_PowerScaled = pd.DataFrame(df_AngVelScaled.values * df_torqueScaled.values, columns=cols_Power, index=df_AngVelScaled.index)
df_PowerTotScaled = df_PowerScaled.abs().sum(axis=1)
time_Scaled = (time_s2/tpend_Go2W)*tpend_quadWC


# %% Plot dynamics for each leg-Scaled

# %% joint positions
if graph_Ang:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Joint Positions-clipped by Leg', fontsize=16, fontweight='bold')
    axes_flat = axes.flatten()
    for joint_idx, joint_name in enumerate(motor_names):
        ax = axes_flat[joint_idx]
        for leg_name, motor_indices in legs.items():
            motor_idx = motor_indices[joint_idx]
            column_name = f'JointPosition{motor_idx}'
            ax.plot(time_Scaled, np.degrees(df_AngScaled[column_name]), label=leg_name, linewidth=1.5)
        ax.set_title(joint_name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (s)', fontsize=10)
        ax.set_ylabel('Joint Position (deg)', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # Wheel motor indices
    wheel_indices = [12, 13, 14, 15]
    wheel_radius = 3.5 * 0.0254  # m
    wheel_distances = []

    print("\nWheel Linear Displacements")

    for idx in wheel_indices:
        theta = df_AngScaled[f'JointPosition{idx}']
        distance = wheel_radius * (theta.iloc[-1] - theta.iloc[0])
        wheel_distances.append(distance)
        print(f'Wheel {idx}: {distance:.3f} m')

    avg_distance = np.mean(wheel_distances)

    print(f'\nAverage wheel displacement: {avg_distance:.3f} m')

# %% Joint velocities
if graph_AngVel:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Joint Velocities by Joint Type', fontsize=16, fontweight='bold')
    axes_flat = axes.flatten()
    for joint_idx, joint_name in enumerate(motor_names):
        ax = axes_flat[joint_idx]
        for leg_name, motor_indices in legs.items():
            motor_idx = motor_indices[joint_idx]
            column_name = f'JointVelocity{motor_idx}'
            ax.plot(time_Scaled, df_AngVelScaled[column_name], label=leg_name, linewidth=1.5)
        ax.set_title(joint_name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (s)', fontsize=10)
        ax.set_ylabel('Joint Velocity (rad/s)', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()

# %% Joint torques
if graph_Torque:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Joint Torques by Joint Type', fontsize=16, fontweight='bold')
    axes_flat = axes.flatten()
    for joint_idx, joint_name in enumerate(motor_names):
        ax = axes_flat[joint_idx]
        for leg_name, motor_indices in legs.items():
            motor_idx = motor_indices[joint_idx]
            column_name = f'JointTorque{motor_idx}'
            ax.plot(time_Scaled, df_torqueScaled[column_name], label=leg_name, linewidth=1.5)
        ax.set_title(joint_name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (s)', fontsize=10)
        ax.set_ylabel('Joint Torque (Nm)', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()

# %% Joint powers
if graph_Power:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Joint Powers by Joint Type', fontsize=16, fontweight='bold')
    axes_flat = axes.flatten()
    for joint_idx, joint_name in enumerate(motor_names):
        ax = axes_flat[joint_idx]
        for leg_name, motor_indices in legs.items():
            motor_idx = motor_indices[joint_idx]
            column_name = f'JointPower{motor_idx}'
            ax.plot(time_Scaled, df_PowerScaled[column_name], label=leg_name, linewidth=1.5)
        ax.set_title(joint_name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Time (s)', fontsize=10)
        ax.set_ylabel('Joint Power (W)', fontsize=10)
        ax.legend(loc='best', fontsize=9)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()

    for motor_idx in range(0, 16):  # adjust range if you have a different number of motors
        column_name = f'JointPower{motor_idx}'

        if column_name in df_PowerScaled.columns:
            # Integrate power over time
            energy_joules = np.trapezoid(
                abs(df_PowerScaled[column_name]),
                x=time_Scaled
            )

            # Convert to Watt-hours
            energy_wh = energy_joules / 3600.0
            print(
                f"Motor {motor_idx:2d}: "
                f"{energy_joules:10.3f} J   "
                f"({energy_wh:.6f} Wh)"
            )

# %% Total power

if graph_PowerTot:
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle('Total Joint Power', fontsize=16, fontweight='bold')
    ax.plot(time_Scaled, df_PowerTotScaled,'r-', linewidth=1.5)
    ax.set_xlabel('Time (s)', fontsize=10)
    ax.set_ylabel('Total Power (W)', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    # Total energy used (Wh)
    energy_J = np.trapezoid(
        np.abs(df_PowerTotScaled.to_numpy()),
        x=np.asarray(time_Scaled)
    )

    energy_Wh = energy_J / 3600

    print(f'Total energy used = {energy_Wh:.3f} Wh')

# Reverse lookup: motor index → (leg name, joint name)
motor_lookup = {}
for leg_name, indices in legs.items():
    for joint_pos, motor_idx in enumerate(indices):
        motor_lookup[motor_idx] = (leg_name, motor_names[joint_pos])

# Excluding the wheels due to high AngVel/Power values
df_AngVelScaledB=df_AngVelScaled.iloc[:,0:12] 
df_torqueScaledB=df_torqueScaled.iloc[:,0:12]
df_PowerScaledB=df_PowerScaled.iloc[:,0:12]

datasets = {
    'Angular Velocity': df_AngVelScaledB,
    'Torque':           df_torqueScaledB,
    'Power':            df_PowerScaledB,
}

for label, df in datasets.items():
    stacked  = df.stack()
    max_val  = stacked.max()
    min_val  = stacked.min()
    row_idx_max, col_name_max = stacked.idxmax()
    row_idx_min, col_name_min = stacked.idxmin()
    motor_idx_max = int(''.join(filter(str.isdigit, col_name_max)))
    motor_idx_min = int(''.join(filter(str.isdigit, col_name_min)))
    leg_name_max, joint_name_max = motor_lookup[motor_idx_max]
    leg_name_min, joint_name_min = motor_lookup[motor_idx_min]
    t_max = time_Scaled[row_idx_max]
    t_min = time_Scaled[row_idx_min]
    print(f"{label:>20}: max = {max_val:8.4f}  |  t = {t_max:.3f} s  |  {leg_name_max}, {joint_name_max}")
    print(f"{label:>20}: min = {min_val:8.4f}  |  t = {t_min:.3f} s  |  {leg_name_min}, {joint_name_min}")




# %% Dynamics for 1 leg — two joints side by side (4×2)

## Select leg and joints here
selected_leg    = 'Rear Right (Leg 2)'  # Options: 'Front Right (Leg 0)', 'Front Left (Leg 1)', 'Rear Right (Leg 2)', 'Rear Left (Leg 3)'
selected_jointA = 'Hip'                   # Options: 'AbAd', 'Hip', 'Knee', 'Wheel'
selected_jointB = 'Knee'                  # Options: 'AbAd', 'Hip', 'Knee', 'Wheel'

motor_indices = legs[selected_leg]
motor_idxA    = motor_indices[motor_names.index(selected_jointA)]
motor_idxB    = motor_indices[motor_names.index(selected_jointB)]

data_rows = [
    (df_Ang2,    'Joint Angle (rad)'),
    (df_AngVel2, 'Joint Vel (rad/s)'),
    (df_torque2, 'Torque (N·m)'),
    (df_Power2,  'Power (W)'),
]

fig, axes = plt.subplots(4, 2, figsize=(14, 12))
fig.suptitle("Kinetics--" f'{selected_leg}', fontsize=14, fontweight='bold')

joints = [(motor_idxA, selected_jointA), (motor_idxB, selected_jointB)]

for row, (data_df, ylabel) in enumerate(data_rows):
    prefix = data_df.columns[0].rstrip('0123456789')
    for c, (motor_idx, joint_name) in enumerate(joints):
        ax = axes[row, c]
        col_name = f'{prefix}{motor_idx}'
        ax.plot(time_s2, data_df[col_name], linewidth=1.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.set_title(joint_name, fontsize=11, fontweight='bold')
        if row == len(data_rows) - 1:
            ax.set_xlabel('Time (s)', fontsize=10)

plt.tight_layout()


# %% Dynamics for 1 leg —Scaled- two joints side by side (4×2)

# # Select leg and joints here
# selected_leg    = 'Rear Right (Leg 2)'  # Options: 'Front Right (Leg 0)', 'Front Left (Leg 1)', 'Rear Right (Leg 2)', 'Rear Left (Leg 3)'
# selected_jointA = 'Hip'                   # Options: 'AbAd', 'Hip', 'Knee', 'Wheel'
# selected_jointB = 'Knee'                  # Options: 'AbAd', 'Hip', 'Knee', 'Wheel'

motor_indices = legs[selected_leg]
motor_idxA    = motor_indices[motor_names.index(selected_jointA)]
motor_idxB    = motor_indices[motor_names.index(selected_jointB)]

data_rows = [
    (df_AngScaled,    'Joint Angle (rad)'),
    (df_AngVelScaled, 'Joint Vel (rad/s)'),
    (df_torqueScaled, 'Torque (N·m)'),
    (df_PowerScaled,  'Power (W)'),
]

fig, axes = plt.subplots(4, 2, figsize=(14, 12))
fig.suptitle("Kinetics Scaled--"f'{selected_leg}', fontsize=14, fontweight='bold')

joints = [(motor_idxA, selected_jointA), (motor_idxB, selected_jointB)]

for row, (data_df, ylabel) in enumerate(data_rows):
    prefix = data_df.columns[0].rstrip('0123456789')
    for c, (motor_idx, joint_name) in enumerate(joints):
        ax = axes[row, c]
        col_name = f'{prefix}{motor_idx}'
        ax.plot(time_Scaled, data_df[col_name],'r-', linewidth=1.5)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, alpha=0.3)
        if row == 0:
            ax.set_title(joint_name, fontsize=11, fontweight='bold')
        if row == len(data_rows) - 1:
            ax.set_xlabel('Time (s)', fontsize=10)

plt.tight_layout()


# # Use block in VSC to allow scrpit compeltion. not needed in Spyder. 
plt.show()   
input("Press Enter to continue...") # blocks until all figure windows are closed (works in VS Code and Spyder)
plt.close('all')

# %% Export scaled joint data to CSV
def get_col(df, motor_idx):
    prefix = df.columns[0].rstrip('0123456789')
    return f'{prefix}{motor_idx}'

df_export = pd.DataFrame({
    'time_Scaled':                          time_Scaled.values,
    f'AngScaled({selected_jointA})':        df_AngScaled[get_col(df_AngScaled,    motor_idxA)].values,
    f'AngScaled({selected_jointB})':        df_AngScaled[get_col(df_AngScaled,    motor_idxB)].values,
    f'AngVelScaled({selected_jointA})':     df_AngVelScaled[get_col(df_AngVelScaled, motor_idxA)].values,
    f'AngVelScaled({selected_jointB})':     df_AngVelScaled[get_col(df_AngVelScaled, motor_idxB)].values,
    f'TorqueScaled({selected_jointA})':     df_torqueScaled[get_col(df_torqueScaled, motor_idxA)].values,
    f'TorqueScaled({selected_jointB})':     df_torqueScaled[get_col(df_torqueScaled, motor_idxB)].values,
    f'PowerScaled({selected_jointA})':      df_PowerScaled[get_col(df_PowerScaled,  motor_idxA)].values,
    f'PowerScaled({selected_jointB})':      df_PowerScaled[get_col(df_PowerScaled,  motor_idxB)].values,
})

# csv_out = os.path.join(script_dir, 'Go2W_loadgait_scaled_addname.csv')
# df_export.to_csv(csv_out, index=False)
# print(f"Exported to: {csv_out}")
