import argparse
import csv
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt

import pandas as pd
from datetime import datetime
from pathlib import Path
import re

###############
# CSV PARSING #
###############
def detect_parsing_strategy(file_path: Path) -> str:
    """
    Detects the parsing strategy based on the file content.
    """
    # Read the first few lines of the file to determine its structure
    with open(file_path, 'r') as f:
        first_line = f.readline()
        if 'tInc' in first_line:
            return 'rigol'
        else:
            return 'hantek'

################
# BASE FUNCTIONS
################
# get sampling config
def get_sampling_config(file_path: Path):
    """
    Looks at the top col and finds the channels 
        CH1V,CH2V,t0 =-3.000000e-02, tInc = 1.600000e-09,
        CH1V,CH2V,CH3V,t0 =-1.595700e-02, tInc = 3.200000e-09,
        CH1V,t0 =-1.595700e-02, tInc = 3.200000e-09,
        CH1V,CH2V,CH3V,CH4V,t0 =-1.595700e-02, tInc = 3.200000e-09,

    input: file path
    output: list of channels AND sampling config
    """
    sample_rate_entry = None
    channels = None

    if detect_parsing_strategy(file_path) == 'rigol':
        # Rigol specific parsing
        csv_reader = csv.reader(open(file_path, 'r'))
        row1 = csv_reader.__next__()
        # find number of channel names of CHXX
        channels = [item for item in row1 if re.match(r'CH\d+V', item)]

        sample_rate_entry = [item for item in row1 if 'tInc' in item][0] # there should only be one tInc entry
        print(sample_rate_entry)
        sample_rate_entry = float(sample_rate_entry.split('=')[-1])
    
    if detect_parsing_strategy(file_path) == 'hantek':
        csv_reader = csv.reader(open(file_path, 'r'))
        row1 = csv_reader.__next__()
        # find number of channel names of CHXX
        channels = [item for item in row1 if re.match(r'CH\d', item)]

        # find the sample rate by taking first two rows and finding delta between the two samples 
        # assumes sampling time is the same
        row2 = csv_reader.__next__()
        row3 = csv_reader.__next__()
        sample_rate_entry = float(row3[0]) - float(row2[0])

    if sample_rate_entry is None:
        raise ValueError("Could not find sampling rate in the file.")
    
    if channels is None:
        raise ValueError("Could not find channel names in the file.")

    sample_rate = 1/float(sample_rate_entry)

    return channels, sample_rate
    
# identify the sampling rate
def identify_sampling_rate(file_path: Path) -> float:
    """
    parses the first col and  returns the sample rate
    """
    channels, sample_rate = get_sampling_config(file_path)
    return sample_rate

# identify the number of channels and channel names
def identify_channel_names(file_path: Path) -> List[str]:
    """
    parses the first col and returns the channel names
    """
    channels, sample_rate = get_sampling_config(file_path)
    return channels

# parse csv into pandas dataframe
def parse_csv_to_dataframe(file_path: Path) -> pd.DataFrame:
    """
    Parses the CSV file into a pandas DataFrame.
    """
    channel_names = identify_channel_names(file_path)
    df = pd.read_csv(file_path, header=None, names=channel_names, skiprows=1, index_col=False)

    df = df[channel_names]
    df = df.apply(pd.to_numeric, errors='coerce')

    return df

# decimate the signal
def decimate_signal_df(df: pd.DataFrame, factor: int) -> pd.DataFrame:
    """
    Decimates the DataFrame by the given factor.
    """
    if factor < 1:
        raise ValueError("Decimation factor must be greater than or equal to 1.")

    return df.iloc[::factor, :].reset_index(drop=True)

##############
# OPERATIONS #
##############
# make analog into digital and save csv
    # may opt to decimate if required
def make_analog_digital_from_df(df: pd.DataFrame, threshold: float = 1.5, decimation_factor: Optional[int] = None):
    """
    Takes the file path, parses into csv then parses into logical high and low
    decimation factor to be applies optionally if required
    """
    tmp_df = df.copy()
    if decimation_factor:
        tmp_df = decimate_signal_df(df, factor=decimation_factor)
    
    df_digital = tmp_df.copy()
    df_digital = df_digital.applymap(lambda x: 1 if x > threshold else 0)

    return df_digital

# plot analog d+ and d- lines
    # may opt to apply digital lines if nessesary
def plot_usb_wave_from_df(df: pd.DataFrame, d_p_name: str, d_n_name: str, overlay_binary: bool = False):
    """
    plots the waveform given the dataframe and the column names
    sharex to also have the binary waveform on the bottom of the plot too
    """
    subplot_count = 2 if overlay_binary else 1

    df_usb = df[[d_p_name, d_n_name]].copy()
    if overlay_binary:
        df_digital = make_analog_digital_from_df(df_usb, decimation_factor=1)  # ensure binary conversion
    
    fig, ax = plt.subplots(subplot_count, sharex=True, figsize=(12, 6))
    ax[0].plot(df_usb.index, df_usb[d_p_name], label=d_p_name)
    ax[0].plot(df_usb.index, df_usb[d_n_name], label=d_n_name)
    ax[0].set_ylabel("Amplitude")
    ax[0].legend()

    if overlay_binary:
        ax[1].plot(df_digital.index, df_digital[d_p_name], label=d_p_name)
        ax[1].plot(df_digital.index, df_digital[d_n_name], label=d_n_name)
        ax[1].set_ylabel("Digital Signal")
        ax[1].legend()

    return fig, ax

########
# MAIN #
########
def main():
    # parser configs
    parser = argparse.ArgumentParser(description="Process and visualize USB waveforms from CSV files.")
    parser.add_argument("file_path", type=Path, help="Path to the CSV file containing the waveform data.")
    parser.add_argument("--decimation_factor", "-d", type=int, default=1, help="Factor by which to decimate the signal.")
    parser.add_argument("--plot", "-p", action="store_true", help="Whether to plot the waveform.")
    parser.add_argument("--dp_channel", "-dp", default="CH1V", help="Differential pair channel to plot.")
    parser.add_argument("--dn_channel", "-dn", default="CH2V", help="Differential pair channel to plot.")
    parser.add_argument("--threshold", "-t", type=float, default=1.5, help="Threshold for digital conversion.")
    args = parser.parse_args()

    # get filepath and identify root directory
    file_dir = args.file_path.parent
    # new processed file is YYYY-MM-DD_HHSS_SAMPLE_FREQ
    date_string = datetime.now().strftime("%Y-%m-%d_%H%M")
    equiv_data_rate = identify_sampling_rate(args.file_path)
    if args.decimation_factor:
        equiv_data_rate /= args.decimation_factor

    processed_file_name = f"{date_string}_{int(equiv_data_rate)}.csv"
    file_path = f"{file_dir}/{processed_file_name}"

    df = parse_csv_to_dataframe(args.file_path)
    df_dig = make_analog_digital_from_df(df, decimation_factor=args.decimation_factor, threshold=args.threshold)
    df_dig.to_csv(file_path, index=False)

    # plot if required
    if args.plot:
        df_display = decimate_signal_df(df, factor=args.decimation_factor)
        fig, ax = plot_usb_wave_from_df(df_display, args.dp_channel, args.dn_channel, overlay_binary=True)
        plt.show()

if __name__ == "__main__":
    main()