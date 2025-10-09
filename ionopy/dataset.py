"""
Ionospheric TEC Dataset Module

This module provides the MadrigalDatasetTimeSeries class for loading, preprocessing, and managing
ionospheric Total Electron Content (TEC) data from GNSS measurements along with complementary
space weather time series datasets.

The dataset integrates multiple data sources including:
- Madrigal GNSS TEC measurements (ground truth)
- OMNI space weather indices (solar wind, magnetic field, geomagnetic activity)
- JPLD Global Ionosphere Maps
- TIMED SEE Level 3 solar irradiance data
- Space Environment Technologies (SET) solar flux proxies
- Celestrack geomagnetic activity indices

Author: ionopy contributors
License: MIT
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import Dataset, Subset
import pandas as pd
import numpy as np
from sklearn.preprocessing import PowerTransformer
from tqdm import tqdm

# TEC normalization constants derived from training data statistics
TEC_MEAN_LOG1P = 2.34  # Mean of log1p-transformed TEC values
TEC_STD_LOG1P = 0.82   # Standard deviation of log1p-transformed TEC values

# DTEC (TEC uncertainty) median value for handling missing data
DTEC_MEDIAN = 0.9271219968795776


class MadrigalDatasetTimeSeries(Dataset):
    """
    PyTorch Dataset for ionospheric TEC forecasting using multi-source space weather data.
    
    This dataset loads and preprocesses Madrigal GNSS TEC measurements along with various
    space weather time series datasets. It handles temporal alignment, feature engineering,
    normalization, and train/validation/test splitting for machine learning applications.
    
    The dataset supports multiple auxiliary data sources with configurable time lags and
    resolutions, enabling comprehensive ionospheric modeling that incorporates solar wind
    conditions, geomagnetic activity, and solar irradiance measurements.
    
    Attributes:
        input_features (torch.Tensor): Static input features (location, time encoding)
        tec (torch.Tensor): Normalized TEC target values
        dtec (torch.Tensor): Normalized TEC uncertainty values
        dates (np.ndarray): Datetime array for all samples
        time_series_data (dict): Dictionary containing loaded time series datasets
        train_indices (list): Indices for training samples
        val_indices (list): Indices for validation samples  
        test_indices (list): Indices for test samples
    """
    
    def __init__(self, 
                 config, 
                 torch_type=torch.float32,
                 min_date=pd.to_datetime("2010-06-13 00:00:00"),
                 max_date=pd.to_datetime("2024-07-31 23:45:00"),
                 features_to_exclude_timed=None):
        """
        Initialize the MadrigalDatasetTimeSeries dataset.
        
        Args:
            config (dict): Configuration dictionary containing data paths and processing parameters.
                Required keys:
                - 'madrigal_path': Path to Madrigal GNSS TEC CSV file
                - 'use_*': Boolean flags for each auxiliary dataset
                - '*_path': Paths to auxiliary data files
                - 'lag_*': Temporal lags for each dataset
                - '*_resolution': Temporal resolutions for resampling
                
            torch_type (torch.dtype, optional): PyTorch tensor data type. Defaults to torch.float32.
            
            min_date (pd.Timestamp, optional): Minimum date for dataset filtering. 
                Defaults to "2010-06-13 00:00:00".
                
            max_date (pd.Timestamp, optional): Maximum date for dataset filtering.
                Defaults to "2024-07-31 23:45:00".
                
            features_to_exclude_timed (list, optional): Features to exclude from TIMED dataset.
                Defaults to None.
        
        Raises:
            FileNotFoundError: If required data files are not found at specified paths.
            ValueError: If configuration parameters are invalid.
        """
        self.min_date = min_date
        self.max_date = max_date
        print(f"\nMadrigalDatasetTimeSeries initialized with min_date: {self.min_date} and max_date: {self.max_date}")
        
        # Initialize data structures
        self.time_series_data = {}
        self.config = config
        self.torch_type = torch_type
        self.features = []
        
        print("Loading Madrigal dataset with config:\n", config)
        
        # Load and preprocess Madrigal GNSS TEC data
        self._load_madrigal_data()
        
        # Extract and encode input features
        self._extract_input_features()
        
        # Process TEC target values
        self._process_tec_targets()
        
        # Load auxiliary time series datasets
        self._load_auxiliary_datasets()
    
    def _load_madrigal_data(self):
        """
        Load and preprocess the main Madrigal GNSS TEC dataset.
        
        This method handles:
        - Loading CSV data from the specified path
        - Filtering by date range
        - Removing invalid TEC values (< 0.1 TECU or <= 0)
        - Sorting by datetime
        - Basic data validation
        """
        # Load raw data
        self.data = pd.read_csv(self.config['madrigal_path'])
        print(f"Madrigal data loaded with shape: {self.data.shape}")
        
        # Filter by date range
        self.data = self.data[
            (pd.to_datetime(self.data['all__dates_datetime__']) >= self.min_date) & 
            (pd.to_datetime(self.data['all__dates_datetime__']) <= self.max_date)
        ]
        
        # Remove low-quality TEC values
        print("Discarding Madrigal TEC values < 0.1")
        mask = self.data['madrigal__tec__[TECU]'].values > 0.1
        self.data = self.data[mask]
        self.data.reset_index(drop=True, inplace=True)
        
        # Convert and sort by datetime
        dates = pd.DatetimeIndex(self.data['all__dates_datetime__'].values)
        self.data['all__dates_datetime__'] = dates
        self.data = self.data.sort_values('all__dates_datetime__').reset_index(drop=True)
        
        # Remove zero TEC values
        print("Now removing 0 TEC values...")
        self.data = self.data[self.data['madrigal__tec__[TECU]'].values > 0]
        self.data.reset_index(drop=True, inplace=True)
        print(f"Madrigal data processed, final shape: {self.data.shape}")
        
        # Final cleanup
        self.data.sort_values('all__dates_datetime__', inplace=True)
        self.data.reset_index(drop=True, inplace=True)
        
        # Update date range based on actual data
        self.min_date = self.data['all__dates_datetime__'].min()
        self.max_date = self.data['all__dates_datetime__'].max()
        
        # Create datetime arrays for indexing
        self.dates = self.data['all__dates_datetime__'].values
        self.dates_str = pd.to_datetime(self.dates).strftime('%Y-%m-%d %H:%M:%S.%f')
    
    def _extract_input_features(self):
        """
        Extract and encode static input features from the dataset.
        
        Features include:
        - Day of year (cyclical sin/cos encoding)
        - Seconds in day (cyclical sin/cos encoding) 
        - Normalized latitude (-1 to 1)
        - Longitude (sin/cos encoding)
        - Latitude classification (low/mid/high latitude zones)
        
        All temporal features use cyclical encoding to preserve periodicity.
        """
        self.input_features = []
        self.input_features_names = []
        dt = self.data['all__dates_datetime__'].dt
        
        # Day of year (cyclical encoding)
        self.doy = torch.tensor(dt.dayofyear, dtype=self.torch_type)
        feature_as_radian = (2 * np.pi * (self.doy - 1.) / (366. - 1.))
        self.input_features.append(feature_as_radian.sin())
        self.input_features.append(feature_as_radian.cos())
        self.input_features_names += ['doy_sin', 'doy_cos']
        
        # Seconds in day (cyclical encoding)
        self.sid = torch.tensor(
            dt.hour * 3600 + dt.minute * 60 + dt.second + dt.microsecond / 1e6, 
            dtype=self.torch_type
        )
        feature_as_radian = (2. * np.pi * (self.sid - 0.) / (86400. - 0.))
        self.input_features.append(feature_as_radian.sin())
        self.input_features.append(feature_as_radian.cos())
        self.input_features_names += ['sid_sin', 'sid_cos']
        
        # Latitude processing
        self.latitudes = torch.tensor(
            np.deg2rad(self.data['all__latitudes__[deg]'].values), 
            dtype=self.torch_type
        )
        
        # Create latitude classification zones
        latitude_bins_classification = {
            0: 'Low latitude (<30 deg)', 
            1: 'Mid latitude (30-60 deg)', 
            2: 'High latitude (>60 deg)'
        }
        latitude_bins = np.deg2rad(np.array([30, 60, 91]))
        latitude_classification = np.digitize(abs(self.latitudes.numpy()), latitude_bins)
        latitude_classification = [latitude_bins_classification[v] for v in latitude_classification]
        self.latitude_classification = latitude_classification
        
        # Normalize latitude to [-1, 1] range
        self.input_features.append(
            2 * (self.latitudes - (-np.pi/2)) / (np.pi/2 - (-np.pi/2)) - 1
        )
        self.input_features_names += ['latitudes_normalized']
        
        # Longitude (cyclical sin/cos encoding)
        self.longitudes = torch.tensor(
            np.deg2rad(self.data['all__longitudes__[deg]'].values), 
            dtype=self.torch_type
        )
        self.input_features.append(self.longitudes.sin())
        self.input_features.append(self.longitudes.cos())
        self.input_features_names += ['longitudes_sin', 'longitudes_cos']
        
        # Stack all features into a single tensor
        self.input_features = torch.stack(self.input_features).T
        print(f"Input features shape: {self.input_features.shape}")
    
    def _process_tec_targets(self):
        """
        Process and normalize TEC target values and uncertainties.
        
        TEC Processing:
        - Apply log1p transformation to handle skewed distribution
        - Standardize using pre-computed mean and standard deviation
        
        DTEC (Uncertainty) Processing:
        - Replace NaN values with median
        - Clip extreme values to [0, 10] TECU range
        - Apply log1p transformation
        - Min-max scale to [-1, 1] range
        """
        self.features_to_exclude_timed = features_to_exclude_timed
        
        # Process TEC values
        tec = self.data['madrigal__tec__[TECU]'].values
        self.tec = torch.tensor(
            (np.log1p(tec) - TEC_MEAN_LOG1P) / TEC_STD_LOG1P, 
            dtype=self.torch_type
        )
        
        # Process DTEC (uncertainty) values
        dtec = self.data['madrigal__dtec__[TECU]'].values
        # Replace NaN values with median
        dtec[np.isnan(dtec)] = DTEC_MEDIAN
        # Clip extreme values
        dtec = np.clip(dtec, 0., 10.)
        self.dtec = torch.tensor(np.log1p(dtec), dtype=self.torch_type)
        # Min-max scale to [-1, 1]
        self.dtec = 2 * (self.dtec - 0.) / (np.log1p(10.) - 0.) - 1.
        
        # Print normalization statistics
        print("Before normalization:")
        print(f"Min TEC: {self.data['madrigal__tec__[TECU]'].min()}, Max TEC: {self.data['madrigal__tec__[TECU]'].max()}")
        print(f"Min dTEC: {self.data['madrigal__dtec__[TECU]'].min()}, Max dTEC: {self.data['madrigal__dtec__[TECU]'].max()}")
        print("After normalization:")
        print(f"Min TEC: {self.tec.min().item()}, Max TEC: {self.tec.max().item()}")
        print(f"Min dTEC: {self.dtec.min().item()}, Max dTEC: {self.dtec.max().item()}")
    
    def _load_auxiliary_datasets(self):
        """
        Load auxiliary space weather datasets based on configuration flags.
        
        Supported datasets:
        - TIMED SEE Level 3: Solar irradiance measurements
        - JPLD: Global Ionosphere Maps
        - OMNI indices: Geomagnetic activity indices (AE, AL, AU)
        - OMNI solar wind: Solar wind parameters
        - OMNI magnetic field: Interplanetary magnetic field
        - SET solar wind: Space Environment Technologies data
        - Celestrack: Geomagnetic activity and storm classification
        """
        # TIMED SEE Level 3 dataset
        if self.config.get("use_timed", False):
            print("\nLoading TIMED SEE Level 3 dataset.")
            if self.features_to_exclude_timed is not None:
                self.features_to_exclude_timed += ["all__dates_datetime__"]
            else:
                self.features_to_exclude_timed = ["all__dates_datetime__"]
            self._add_time_series_data(
                "timed",
                self.config["timed_path"],
                self.config['lag_days_timed'],
                self.config['timed_resolution'],
                self.features_to_exclude_timed,
            )
        
        # JPLD Global Ionosphere Maps
        if self.config.get("use_jpld", False):
            print("\nLoading JPLD dataset.")
            self._add_time_series_data(
                "jpld",
                self.config["jpld_path"],
                self.config['lag_minutes_jpld'],
                self.config['jpld_resolution'],
                ["all__dates_datetime__"],
            )
        
        # OMNI geomagnetic indices
        if self.config.get("use_omni_indices", False):
            print("\nLoading Omni indices.")
            self._add_time_series_data(
                "omni_indices",
                self.config["omni_indices_path"],
                self.config['lag_minutes_omni'],
                self.config['omni_resolution'],
                ["all__dates_datetime__", "source__gaps_flag__", 
                 "omniweb__ae_index__[nT]", "omniweb__al_index__[nT]", "omniweb__au_index__[nT]"],
            )
        
        # OMNI solar wind parameters
        if self.config.get('use_omni_solar_wind', False):
            print("\nLoading Omni Solar Wind.")
            self._add_time_series_data(
                "omni_solar_wind",
                self.config["omni_solar_wind_path"],
                self.config['lag_minutes_omni'],
                self.config['omni_resolution'],
                ["all__dates_datetime__", "source__gaps_flag__"],
            )
        
        # OMNI magnetic field data
        if self.config.get('use_omni_magnetic_field', False):
            print("\nLoading Omni Magnetic Field.")
            self._add_time_series_data(
                "omni_magnetic_field",
                self.config["omni_magnetic_field_path"],
                self.config['lag_minutes_omni'],
                self.config['omni_resolution'],
                ["all__dates_datetime__", "source__gaps_flag__"],
            )
        
        # SET Solar Wind data
        if self.config.get("use_set_sw", False):
            print("\nLoading SET Solar Wind data.")
            self._add_time_series_data(
                "set_sw",
                self.config["set_sw_path"],
                self.config['lag_days_proxies'],
                self.config['proxies_resolution'],
                ["all__dates_datetime__"],
            )
        
        # Celestrack geomagnetic activity data
        if self.config.get("use_celestrack", False):
            print("\nLoading Celestrack data.")
            self._add_time_series_data(
                "celestrack",
                self.config["celestrack_path"],
                self.config['lag_days_proxies'],
                self.config['proxies_resolution'],
                ["all__dates_datetime__"],
            )
    
    def _add_time_series_data(self, data_name, data_path, lag, resolution, excluded_features):
        """
        Load and preprocess auxiliary time series datasets.
        
        This method handles different data types with appropriate preprocessing:
        - High-frequency data (OMNI, JPLD): minute-level resolution with forward fill
        - Daily data (SET, Celestrack, TIMED): day-level resolution 
        - Applies Yeo-Johnson transformation for normalization
        - Creates activity classification schemes (solar, geomagnetic)
        
        Args:
            data_name (str): Identifier for the dataset
            data_path (str): Path to the CSV data file
            lag (int): Temporal lag in minutes (OMNI/JPLD) or days (others)
            resolution (int): Temporal resolution for resampling
            excluded_features (list): Column names to exclude from processing
        
        Raises:
            FileNotFoundError: If data file is not found
            ValueError: If data processing fails due to invalid data
        """
        # Initialize data structure
        self.time_series_data[data_name] = {}
        
        if data_name in ["omni_indices", "omni_solar_wind", "omni_magnetic_field", "jpld"]:
            # High-frequency datasets (minutes resolution)
            print(f"Loading time series data for {data_name}")
            self.time_series_data[data_name]["data"] = pd.read_csv(data_path)
            self.time_series_data[data_name]["data"]['all__dates_datetime__'] = pd.DatetimeIndex(
                self.time_series_data[data_name]["data"]['all__dates_datetime__']
            )
            
            # Data cleaning and preprocessing
            print(f"Normalizing time series data for {data_name}")
            # Remove outliers and infinite values
            self.time_series_data[data_name]["data"] = self.time_series_data[data_name]["data"].replace(
                [np.inf, -np.inf], None
            )
            self.time_series_data[data_name]["data"] = self.time_series_data[data_name]["data"].dropna()
            
            # Set datetime index and sort
            self.time_series_data[data_name]["data"].index = pd.to_datetime(
                self.time_series_data[data_name]["data"]["all__dates_datetime__"]
            )
            self.time_series_data[data_name]["data"].sort_index(inplace=True)
            
            # Remove excluded columns
            self.time_series_data[data_name]["data"] = self.time_series_data[data_name]["data"].drop(
                columns=excluded_features, axis=1
            )
            
            # Resample to specified resolution with forward fill
            self.time_series_data[data_name]["data"] = (
                self.time_series_data[data_name]["data"].resample(f"{resolution}min").ffill()
            )
            
            # Store metadata
            self.time_series_data[data_name]["date_start"] = min(
                self.time_series_data[data_name]["data"].index
            )
            self.time_series_data[data_name]["column_names"] = (
                self.time_series_data[data_name]["data"].columns
            )
            self.time_series_data[data_name]["features_names"] = [
                f'{column}_yeojohnson_zscore' for column in self.time_series_data[data_name]["data"].columns
            ]
            
            # Apply Yeo-Johnson transformation for normalization
            scaler = PowerTransformer(method='yeo-johnson', standardize=True)
            vals = self.time_series_data[data_name]["data"].values
            vals = scaler.fit_transform(vals)
            vals = torch.tensor(vals, dtype=self.torch_type)
            self.time_series_data[data_name]["data"] = vals
            
            # Store processing parameters
            self.time_series_data[data_name]["lag"] = lag
            self.time_series_data[data_name]["scaler"] = scaler
            self.time_series_data[data_name]["resolution"] = resolution
            
        elif data_name.startswith("set"):
            # SET solar flux datasets (daily resolution)
            tmp = pd.read_csv(data_path)
            self.time_series_data[data_name]["data"] = tmp
            self.time_series_data[data_name]["data"]["all__dates_datetime__"] = pd.DatetimeIndex(
                tmp['all__dates_datetime__']
            )
            self.time_series_data[data_name]["data"]['all__dates_datetime__'] = pd.DatetimeIndex(
                self.time_series_data[data_name]["data"]['all__dates_datetime__']
            )
            
            # Data cleaning
            self.time_series_data[data_name]["data"] = self.time_series_data[data_name]["data"].dropna()
            self.time_series_data[data_name]["data"].index = pd.to_datetime(
                self.time_series_data[data_name]["data"]["all__dates_datetime__"]
            )
            self.time_series_data[data_name]["data"].sort_index(inplace=True)
            
            # Remove excluded columns and resample
            self.time_series_data[data_name]["data"] = self.time_series_data[data_name]["data"].drop(
                columns=excluded_features, axis=1
            )
            self.time_series_data[data_name]["data"] = (
                self.time_series_data[data_name]["data"].resample(f"{resolution}D").ffill()
            )
            
            # Extract F10.7 values for solar activity classification
            f107_obs = self.time_series_data[data_name]["data"]['space_environment_technologies__f107_obs__'].values
            print(f"Normalizing time series data for {data_name}")
            
            # Store metadata
            self.time_series_data[data_name]["date_start"] = min(
                self.time_series_data[data_name]["data"].index
            )
            self.time_series_data[data_name]["column_names"] = (
                self.time_series_data[data_name]["data"].columns
            )
            self.time_series_data[data_name]["features_names"] = [
                f'{column}_yeo' for column in self.time_series_data[data_name]["data"].columns
            ]
            
            # Apply Yeo-Johnson transformation
            scaler = PowerTransformer(method='yeo-johnson', standardize=True)
            vals = self.time_series_data[data_name]["data"].values
            vals = scaler.fit_transform(vals)
            vals = torch.tensor(vals, dtype=self.torch_type)
            
            self.time_series_data[data_name]["data"] = vals
            self.time_series_data[data_name]["lag"] = lag
            self.time_series_data[data_name]["resolution"] = resolution
            self.time_series_data[data_name]["scaler"] = scaler
            
            # Create solar activity classification based on F10.7 values
            solar_activity_bins_classification = {
                0: 'F10.7: 0-70 (low)',
                1: 'F10.7: 70-150 (moderate)',
                2: 'F10.7: 150-200 (moderate-high)',
                3: 'F10.7: 200+ (high)'
            }
            solar_activity_bins = np.array([0, 70, 150, 200, 1000])
            solar_activity_classification = np.digitize(f107_obs, solar_activity_bins) - 1
            solar_activity_classification = [
                solar_activity_bins_classification[v] for v in solar_activity_classification
            ]
            self.time_series_data[data_name]["solar_activity_classification"] = solar_activity_classification
            
        elif data_name in ["celestrack", "timed"]:
            # Daily datasets (Celestrack Ap indices, TIMED)
            tmp = pd.read_csv(data_path)
            self.time_series_data[data_name]["data"] = tmp
            self.time_series_data[data_name]["data"]["all__dates_datetime__"] = pd.DatetimeIndex(
                tmp['all__dates_datetime__']
            )
            
            # Data cleaning and preprocessing
            self.time_series_data[data_name]["data"] = self.time_series_data[data_name]["data"].dropna()
            self.time_series_data[data_name]["data"].index = pd.to_datetime(
                self.time_series_data[data_name]["data"]["all__dates_datetime__"]
            )
            self.time_series_data[data_name]["data"].sort_index(inplace=True)
            self.time_series_data[data_name]["data"] = self.time_series_data[data_name]["data"].drop(
                columns=excluded_features, axis=1
            )
            
            # Resample to daily resolution
            self.time_series_data[data_name]["data"] = (
                self.time_series_data[data_name]["data"].resample(f"{resolution}D").ffill()
            )
            
            print(f"Normalizing time series data for {data_name}")
            
            # Store metadata
            self.time_series_data[data_name]["date_start"] = min(
                self.time_series_data[data_name]["data"].index
            )
            self.time_series_data[data_name]["column_names"] = (
                self.time_series_data[data_name]["data"].columns
            )
            self.time_series_data[data_name]["features_names"] = [
                f'{column}_yeojohnson_zscore' for column in self.time_series_data[data_name]["data"].columns
            ]
            
            # Extract Ap values for geomagnetic storm classification (Celestrack only)
            if data_name.startswith("celestrack"):
                self.ap_average = self.time_series_data[data_name]["data"]['celestrack__ap_average__'].values
            
            # Apply Yeo-Johnson transformation
            scaler = PowerTransformer(method='yeo-johnson', standardize=True)
            vals = self.time_series_data[data_name]["data"].values
            vals = scaler.fit_transform(vals)
            vals = torch.tensor(vals, dtype=self.torch_type)
            
            self.time_series_data[data_name]["scaler"] = scaler
            self.time_series_data[data_name]["data"] = vals
            self.time_series_data[data_name]["lag"] = lag
            self.time_series_data[data_name]["resolution"] = resolution
            
            # Create geomagnetic storm classification (Celestrack only)
            if data_name.startswith("celestrack"):
                # NOAA G-scale classification based on Ap index
                ap_values_bins = np.array([0, 39, 67, 111, 179, 300, 4001])
                ap_values_classification = {
                    0: 'G0',  # No storm
                    1: 'G1',  # Minor storm
                    2: 'G2',  # Moderate storm
                    3: 'G3',  # Strong storm
                    4: 'G4',  # Severe storm
                    5: 'G5'   # Extreme storm
                }
                storm_classification = np.digitize(self.ap_average, ap_values_bins) - 1
                storm_classification = [ap_values_classification[v] for v in storm_classification]
                ap_average = torch.tensor(self.ap_average, dtype=self.torch_type)
                self.time_series_data[data_name]["storm_classification"] = storm_classification
                self.time_series_data[data_name]["ap_average"] = ap_average
    
    def _set_indices(self, test_month_idx, validation_month_idx, custom=None):
        """
        Create train/validation/test splits based on temporal cross-validation strategy.
        
        This method implements a rotating monthly split strategy where different months
        are used for training/validation/testing across different years. This approach
        helps ensure models are evaluated on diverse seasonal and solar cycle conditions.
        
        Args:
            test_month_idx (list): Month indices (0-11) to use for testing
            validation_month_idx (list): Month indices (0-11) to use for validation  
            custom (dict, optional): Custom year-specific splits overriding the rotation.
                Format: {year: {"validation": month_idx, "test": month_idx}}
                Example: {2015: {"validation": 2, "test": 3}} for Mar/Apr 2015
        
        The method creates:
            - train_indices: Indices for training samples
            - val_indices: Indices for validation samples
            - test_indices: Indices for testing samples
        
        Example:
            # Standard monthly rotation
            dataset._set_indices(test_month_idx=[2], validation_month_idx=[4])
            
            # With custom events (e.g., specific space weather periods)
            custom = {2015: {"validation": 2, "test": 3}}  # St. Patrick's Day storm
            dataset._set_indices([2], [4], custom=custom)
        """
        years = list(range(self.min_date.year, self.max_date.year + 1))
        months = np.array(range(1, 13))
        
        # Calculate training months (all months except validation and test)
        train_month_idx = sorted(
            list(
                set(list(range(0, 12)))
                - set(validation_month_idx)
                - set(test_month_idx)
            )
        )
        
        # Initialize index lists
        self.train_indices = []
        self.val_indices = []
        self.test_indices = []
        date_column = self.data["all__dates_datetime__"]
        
        print("Creating training, validation and test sets.")
        for idx_year, year in enumerate(tqdm(years, desc=f"{len(years)} years to iterate through.")):
            # Check for custom event-specific splits
            if custom is not None and year in custom:
                year_months_val = [custom[year]['validation']]
                year_months_test = [custom[year]['test']]
                year_months_train = sorted(
                    list(set(list(range(0, 12))) - set(validation_month_idx) - set(test_month_idx))
                )
            else:
                # Standard rotating monthly splits
                year_months_train = list(np.roll(months, idx_year)[train_month_idx])
                year_months_val = list(np.roll(months, idx_year)[validation_month_idx])
                year_months_test = list(np.roll(months, idx_year)[test_month_idx])
            
            # Filter data for current year
            correct_year = date_column.dt.year.astype(int) == int(year)
            date_as_month = date_column.dt.month
            
            # Add indices for each split
            self.train_indices += list(
                self.data[
                    (correct_year & date_as_month.isin(year_months_train))
                ].index
            )
            self.val_indices += list(
                self.data[
                    (correct_year & date_as_month.isin(year_months_val))
                ].index
            )
            self.test_indices += list(
                self.data[
                    (correct_year & date_as_month.isin(year_months_test))
                ].index
            )
        
        # Sort indices for consistency
        self.train_indices = sorted(self.train_indices)
        self.val_indices = sorted(self.val_indices)
        self.test_indices = sorted(self.test_indices)
        
        print(f"Train size: {len(self.train_indices)}")
        print(f"Validation size: {len(self.val_indices)}")
        print(f"Test size: {len(self.test_indices)}")
    
    def date_to_index(self, date, date_start, resolution_seconds):
        """
        Convert datetime to dataset index based on temporal resolution.
        
        Args:
            date (pd.Timestamp): Target datetime
            date_start (pd.Timestamp): Dataset start datetime
            resolution_seconds (int): Temporal resolution in seconds
        
        Returns:
            int: Corresponding dataset index
        """
        delta = date - date_start
        index = int(delta.total_seconds() / resolution_seconds)
        return index
    
    def __len__(self):
        """
        Get the total number of samples in the dataset.
        
        Returns:
            int: Number of samples
        """
        return len(self.dates_str)
    
    def train_dataset(self):
        """
        Get training dataset subset.
        
        Returns:
            Subset: PyTorch Subset containing training samples
        """
        return Subset(self, self.train_indices)
    
    def validation_dataset(self):
        """
        Get validation dataset subset.
        
        Returns:
            Subset: PyTorch Subset containing validation samples
        """
        return Subset(self, self.val_indices)
    
    def test_dataset(self):
        """
        Get test dataset subset.
        
        Returns:
            Subset: PyTorch Subset containing test samples
        """
        return Subset(self, self.test_indices)
    
    def __getitem__(self, idx):
        """
        Get a single sample from the dataset.
        
        This method constructs time series windows for each auxiliary dataset based on
        configured lags and resolutions. The returned sample contains static features,
        target values, and time series data aligned to the sample timestamp.
        
        Args:
            idx (int): Sample index
        
        Returns:
            dict: Sample dictionary containing:
                - 'inputs': Static input features (location, time encoding)
                - 'tec': Normalized TEC target value
                - 'dtec': Normalized TEC uncertainty
                - 'date': Sample timestamp string
                - 'latitude_classification': Latitude zone classification
                - Auxiliary time series data (if configured):
                  - 'omni_indices', 'omni_solar_wind', 'omni_magnetic_field'
                  - 'jpld', 'timed', 'set_sw', 'celestrack'
                - Activity classifications:
                  - 'storm_classification' (from Celestrack)
                  - 'solar_activity_classification' (from SET)
        
        Note:
            Time series data is returned as [lag_index:now_index+1, :] where:
            - First row (index 0): Data at lag time (older)
            - Last row (index -1): Data at current time (newer)
        """
        sample = {}
        
        # Basic sample information
        sample["date"] = self.dates_str[idx]
        sample["inputs"] = self.input_features[idx]
        sample["tec"] = self.tec[idx]
        sample["dtec"] = self.dtec[idx]
        sample["latitude_classification"] = self.latitude_classification[idx]
        
        # Process auxiliary time series data
        for data_name, data in self.time_series_data.items():
            # Determine if this is high-frequency (minutes) or daily data
            is_omni_or_jpl = "omni" in data_name or "jpld" in data_name
            
            # Calculate resolution and lag parameters
            resolution_seconds = (
                data["resolution"] * 60 if is_omni_or_jpl 
                else data["resolution"] * 24 * 3600
            )
            lag = data["lag"]
            lag_timedelta = (
                pd.Timedelta(minutes=lag) if is_omni_or_jpl 
                else pd.Timedelta(days=lag)
            )
            
            # Calculate time indices
            now_index = self.date_to_index(
                date=pd.to_datetime(sample['date']),
                date_start=data["date_start"],
                resolution_seconds=resolution_seconds
            )
            
            lagged_index = self.date_to_index(
                date=pd.to_datetime(sample['date']) - lag_timedelta,
                date_start=data["date_start"],
                resolution_seconds=resolution_seconds
            )
            
            # Extract time series window
            # Note: [lagged_index:now_index+1] creates a window from lag time to current time
            sample[data_name] = data["data"][lagged_index:(now_index + 1), :]
            
            # Add activity classifications if available
            if data_name.startswith("celestrack"):
                sample["storm_classification"] = data["storm_classification"][now_index]
            if data_name.startswith("set"):
                sample["solar_activity_classification"] = data["solar_activity_classification"][now_index]
        
        return sample
