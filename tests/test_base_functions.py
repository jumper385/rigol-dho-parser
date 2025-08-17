import pytest
import matplotlib.pyplot as plt

from main import get_samplig_config, parse_csv_to_dataframe, decimate_signal_df, make_analog_digital_from_df, plot_usb_wave_from_df

@pytest.mark.parametrize(
    "file_path, channels, sample_rate", [
        ("tests/data0.csv", ["CH1V", "CH2V"], 156250000),
        ("tests/data1.csv", ["CH1V", "CH2V", "CH3V"], 312500000.0),
    ]
)
def test_get_sampling_config(file_path, channels, sample_rate):
    channel_read, sample_rate_read = get_samplig_config(file_path)

    assert channel_read == channels, f"Expected {channels}, got {channel_read}"
    assert sample_rate_read == sample_rate, f"Expected {sample_rate}, got {sample_rate_read}"

@pytest.mark.parametrize(
    "file_path, channels, sample_rate", [
        ("tests/data0.csv", ["CH1V", "CH2V"], 12500000.0),
        ("tests/data1.csv", ["CH1V", "CH2V", "CH3V"], 312500000.0),
    ]
)
def test_csv_to_dataframe(file_path, channels, sample_rate):
    df = parse_csv_to_dataframe(file_path)
    print(df.head())
    df_channels = df.columns.tolist()
    assert df_channels == channels, f"Expected columns {channels}, got {df_channels}"
    assert all(df.dtypes == float), "Not all channels are float"

@pytest.mark.parametrize(
    "file_path, decimation_factor, original_length", [
        ("tests/data0.csv", 10, 1000),
        ("tests/data0.csv", 3, 1000),
    ]
)
def test_decimate_signal_df(file_path, decimation_factor, original_length):
    df = parse_csv_to_dataframe(file_path)
    decimated_df = decimate_signal_df(df, factor=decimation_factor)
    expected_length = original_length // decimation_factor

    assert len(decimated_df) == expected_length, f"Expected length {expected_length}, got {len(decimated_df)}"

@pytest.mark.parametrize(
    "file_path, decimation_factor, expected_array", [
        ("tests/data2.csv", 1, [0,1,1,0,1,0]),
    ]
)
def test_make_analog_digital_from_df(file_path, decimation_factor, expected_array):
    df_orig = parse_csv_to_dataframe(file_path)
    df = make_analog_digital_from_df(df_orig, threshold=1.5, decimation_factor=decimation_factor)
    print(list(df['CH1V'].to_numpy()))
    assert list(df['CH1V'].to_numpy()) == expected_array, "Expected binary values in CH1V after processing"

@pytest.mark.parametrize(
    "file_path, decimation_factor", [
        ("tests/data0.csv", 2),
        ("tests/data2.csv", 5),
    ]
)
def test_plot_usb_wave_from_df(file_path, decimation_factor):
    df = parse_csv_to_dataframe(file_path)
    fig, ax = plot_usb_wave_from_df(df, 'CH1V', 'CH2V', overlay_binary=True)
    plt.show()