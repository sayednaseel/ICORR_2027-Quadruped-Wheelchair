# CSVreplacetime
# the first column of Go2W data ouptut is timestamp. Replacing it with time. 

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os


# Get the directory of the current script
script_dir = os.path.dirname(os.path.abspath(__file__))
#csv_file = os.path.join(script_dir, 'loaded-slope-5-blocks', 'Go2W_Data.csv')

#csv_file = os.path.join(script_dir, 'quadWC_20261123_2147.csv')
csv_file = os.path.join(script_dir, 'Go2W_time_Data.csv')


# Read the CSV file
df = pd.read_csv(csv_file)

# Only for 'MAKO Unitree controller 20kg-loaded flat'. Timestamp isntead of tiem recording. assume 2 ms timestep. 
fs = 500.0  # Hz
time_s = pd.Series(df.index / fs)
time_s = time_s - time_s[0]   # starts at 0
# for all other datasets
#time_s=df['Time']

# Replace first column with time_s and overwrite the same CSV
df[df.columns[0]] = time_s.values
df.columns = ['Time'] + list(df.columns[1:])
df.to_csv(csv_file, index=False)