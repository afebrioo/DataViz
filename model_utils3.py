import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from xgboost import XGBRegressor
import xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GridSearchCV
import numpy as np
from prophet import Prophet
import warnings
warnings.filterwarnings('ignore')

def mean_absolute_percentage_error(y_true, y_pred):
    """Calculate Mean Absolute Percentage Error, handling division by zero."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Avoid division by zero
    non_zero_mask = y_true != 0
    if not np.any(non_zero_mask):
        return np.inf  # Return infinity if all true values are zero
    
    # Handle case where y_true values are very small
    epsilon = 1e-10
    denominator = np.maximum(np.abs(y_true[non_zero_mask]), epsilon)
    mape = np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / denominator)) * 100
    
    # Cap MAPE at reasonable value to avoid extreme values
    return min(mape, 1000.0)

def create_lag_features(df, n_lags=3):
    """Create lag features for time series data"""
    for i in range(1, n_lags + 1):
        df[f'Harga_lag{i}'] = df['Harga'].shift(i)
    return df

def create_rolling_features(df, windows=[3, 7, 14]):
    """Create rolling window features"""
    for window in windows:
        if len(df) > window:
            df[f'Harga_rolling_mean_{window}'] = df['Harga'].rolling(window=window, min_periods=1).mean()
            df[f'Harga_rolling_std_{window}'] = df['Harga'].rolling(window=window, min_periods=1).std()
    return df

def create_date_features(df):
    """Create date-based features"""
    df['year'] = df['Tanggal'].dt.year
    df['month'] = df['Tanggal'].dt.month
    df['quarter'] = df['Tanggal'].dt.quarter
    df['dayofyear'] = df['Tanggal'].dt.dayofyear
    # Add cyclic features for better seasonality capture
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['quarter_sin'] = np.sin(2 * np.pi * df['quarter'] / 4)
    df['quarter_cos'] = np.cos(2 * np.pi * df['quarter'] / 4)
    return df

def create_trend_features(df):
    """Create trend and momentum features"""
    df = df.sort_values('Tanggal').reset_index(drop=True)
    
    # Price differences and momentum
    df['price_diff_1'] = df['Harga'].diff(1)
    df['price_diff_2'] = df['Harga'].diff(2)
    df['price_pct_change'] = df['Harga'].pct_change()
    
    # Momentum indicators
    df['momentum_3'] = df['Harga'] / df['Harga'].shift(3) - 1
    df['momentum_6'] = df['Harga'] / df['Harga'].shift(6) - 1
    
    # Volatility
    df['volatility_3'] = df['Harga'].rolling(window=3, min_periods=1).std()
    df['volatility_6'] = df['Harga'].rolling(window=6, min_periods=1).std()
    
    return df

def clean_price_data(df):
    """
    Enhanced data cleaning function to handle various price data issues
    """
    # Basic data type conversion
    df['Tanggal'] = pd.to_datetime(df['Tanggal'], errors='coerce')
    df['Harga'] = pd.to_numeric(df['Harga'], errors='coerce')
    
    # Remove rows with invalid dates or prices
    df = df.dropna(subset=['Tanggal', 'Harga'])
    
    # Remove duplicate dates (keep the last occurrence)
    df = df.drop_duplicates(subset=['Tanggal'], keep='last')
    
    # Handle zero or negative prices
    original_count = len(df)
    zero_negative_count = len(df[df['Harga'] <= 0])
    
    if zero_negative_count > 0:
        print(f"Warning: Ditemukan {zero_negative_count} data dengan harga <= 0 dari {original_count} data")
        
        # Option 1: Remove zero/negative prices
        df_cleaned = df[df['Harga'] > 0].copy()
        
        # If too many zeros, try to salvage some data
        if len(df_cleaned) < original_count * 0.5:
            print("Terlalu banyak data dengan harga 0. Mencoba mengganti dengan interpolasi...")
            
            # Sort by date first
            df = df.sort_values('Tanggal').reset_index(drop=True)
            
            # Replace zeros with NaN and interpolate
            df.loc[df['Harga'] <= 0, 'Harga'] = np.nan
            
            # Linear interpolation
            df['Harga'] = df['Harga'].interpolate(method='linear')
            
            # If still have NaN at the beginning or end, use forward/backward fill
            df['Harga'] = df['Harga'].fillna(method='ffill').fillna(method='bfill')
            
            # Remove any remaining NaN
            df_cleaned = df.dropna(subset=['Harga'])
        else:
            df_cleaned = df_cleaned
    else:
        df_cleaned = df.copy()
    
    # Handle extreme values (potential scale issues)
    # Check if values are suspiciously large (> 1e10)
    if df_cleaned['Harga'].max() > 1e10:
        print(f"Warning: Harga maksimum sangat besar ({df_cleaned['Harga'].max():.2e})")
        print("Mencoba mendeteksi unit yang salah...")
        
        # Common scale corrections
        potential_scales = [1e6, 1e9, 1e12, 1e15]
        
        for scale in potential_scales:
            scaled_prices = df_cleaned['Harga'] / scale
            if scaled_prices.max() < 1e6 and scaled_prices.min() > 0.01:  # Reasonable range
                print(f"Menggunakan skala koreksi: dibagi {scale}")
                df_cleaned['Harga'] = scaled_prices
                break
    
    # Statistical outlier removal (more conservative)
    q1 = df_cleaned['Harga'].quantile(0.1)   # Use 10th percentile
    q3 = df_cleaned['Harga'].quantile(0.9)   # Use 90th percentile
    iqr = q3 - q1
    
    if iqr > 0:
        # Use more conservative multiplier (3.0 instead of 1.5)
        lower = q1 - 3.0 * iqr
        upper = q3 + 3.0 * iqr
        
        # But don't go below 0 for lower bound
        lower = max(0, lower)
        
        outliers_count = len(df_cleaned[(df_cleaned['Harga'] < lower) | (df_cleaned['Harga'] > upper)])
        
        if outliers_count > 0:
            print(f"Removing {outliers_count} outliers (< {lower:.2f} atau > {upper:.2f})")
            df_cleaned = df_cleaned[(df_cleaned['Harga'] >= lower) & (df_cleaned['Harga'] <= upper)]
    else:
        # IQR is zero, possibly due to uniform or very skewed data
        print("IQR is zero, no outliers removed using IQR method. Trying Isolation Forest...")
        
        # Initialize and fit the Isolation Forest model
        iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
        iso_forest.fit(df_cleaned[['Harga']])
        
        # Get outlier labels (-1 for outliers, 1 for inliers)
        outlier_labels = iso_forest.predict(df_cleaned[['Harga']])
        outliers_count = (outlier_labels == -1).sum()
        
        if outliers_count > 0:
            print(f"Isolation Forest identified and removing {outliers_count} outliers.")
            
            # Create a mask to keep only inliers
            inlier_mask = outlier_labels == 1
            df_cleaned = df_cleaned[inlier_mask].copy()
        else:
            print("Isolation Forest did not identify any outliers.")
    
    # If still no variance, log a warning
    if df_cleaned['Harga'].std() < 1e-6:
        print("Warning: Data harga masih sangat uniform setelah pembersihan outlier.")
    
    # Sort by date and reset index
    df_cleaned = df_cleaned.sort_values('Tanggal').reset_index(drop=True)
    
    print(f"Data cleaning selesai: {original_count} → {len(df_cleaned)} data points")
    print(f"Rentang harga: {df_cleaned['Harga'].min():.2f} - {df_cleaned['Harga'].max():.2f}")
    
    return df_cleaned

def train_and_predict(df, komoditas, model_type, forecast_horizon, currency_formatter_func=None):
    if df is None or df.empty:
        raise ValueError("Dataset kosong atau tidak valid")

    if komoditas not in df['Komoditas'].unique():
        raise ValueError(f"Komoditas '{komoditas}' tidak ditemukan dalam dataset")

    df_filtered = df[df['Komoditas'] == komoditas].copy()

    # Enhanced data cleaning
    df_filtered = clean_price_data(df_filtered)

    if len(df_filtered) < 10:
        raise ValueError("Data terlalu sedikit setelah cleaning. Minimal 10 baris diperlukan.")
    
    # Check for constant/uniform data
    price_variance = df_filtered['Harga'].var()
    price_std = df_filtered['Harga'].std()
    
    print(f"Data stats - Mean: {df_filtered['Harga'].mean():.2f}, Std: {price_std:.2f}, Variance: {price_variance:.2f}")
    
    if price_std < df_filtered['Harga'].mean() * 0.01:  # Less than 1% coefficient of variation
        print("Warning: Data harga sangat uniform, menambahkan noise kecil untuk model training")
        # Add small random noise to break uniformity
        noise = np.random.normal(0, df_filtered['Harga'].mean() * 0.001, len(df_filtered))
        df_filtered['Harga'] = df_filtered['Harga'] + noise
    
    # Fill any gaps in time series if needed
    date_range = pd.date_range(start=df_filtered['Tanggal'].min(), 
                               end=df_filtered['Tanggal'].max(), 
                               freq='MS')  # Monthly start frequency
    
    if len(date_range) > len(df_filtered) and len(date_range) - len(df_filtered) > len(df_filtered) * 0.2:
        print(f"Mengisi gap data: {len(date_range)} vs {len(df_filtered)} data points")
        df_complete = pd.DataFrame({'Tanggal': date_range})
        df_filtered = pd.merge(df_complete, df_filtered, on='Tanggal', how='left')
        df_filtered['Komoditas'] = komoditas  # Fill missing commodity names
        df_filtered['Harga'] = df_filtered['Harga'].interpolate(method='linear')
        df_filtered = df_filtered.dropna(subset=['Harga'])

    # Prophet Model
    if model_type == "Prophet":
        prophet_df = df_filtered[['Tanggal', 'Harga']].rename(columns={'Tanggal': 'ds', 'Harga': 'y'})
        
        # Calculate cap and floor with safety checks
        price_mean = prophet_df['y'].mean()
        price_std = prophet_df['y'].std()
        
        # More robust cap and floor calculation
        floor = max(prophet_df['y'].min() * 0.8, price_mean - 2 * price_std)
        cap = min(prophet_df['y'].max() * 1.2, price_mean + 2 * price_std)
        
        # Ensure floor is positive and cap > floor
        floor = max(1, floor)  # Minimum floor of 1
        cap = max(floor * 1.5, cap)  # Ensure cap is at least 50% higher than floor
        
        prophet_df['cap'] = cap
        prophet_df['floor'] = floor

        # Configure Prophet with appropriate parameters
        model = Prophet(
            growth='logistic', 
            yearly_seasonality=True,
            weekly_seasonality=False,  # Disable for monthly data
            daily_seasonality=False,   # Disable for monthly data
            changepoint_prior_scale=0.1,  # More conservative
            seasonality_prior_scale=0.1   # More conservative
        )
        
        model.fit(prophet_df)

        future = model.make_future_dataframe(periods=forecast_horizon, freq='MS')
        future['cap'] = cap
        future['floor'] = floor

        forecast = model.predict(future)

        # Model evaluation
        y_true = prophet_df['y'].values
        y_pred = forecast.loc[:len(y_true)-1, 'yhat'].values
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        mape = mean_absolute_percentage_error(y_true, y_pred)

        # Prepare forecast results
        forecast_df = forecast[forecast['ds'] > prophet_df['ds'].max()][['ds', 'yhat', 'yhat_lower', 'yhat_upper']].rename(
            columns={'ds': 'Tanggal', 'yhat': 'Forecast', 'yhat_lower': 'Lower_Bound', 'yhat_upper': 'Upper_Bound'}
        )

        # --- Plotting Interaktif dengan Plotly ---
        fig = go.Figure()

        # Data Aktual
        fig.add_trace(go.Scatter(x=prophet_df['ds'], y=prophet_df['y'], mode='lines+markers', name='Data Aktual', line=dict(color='blue', width=2)))
        
        # Prediksi Model (pada data historis)
        fig.add_trace(go.Scatter(x=prophet_df['ds'], y=y_pred, mode='lines', name='Prediksi Model (Historis)', line=dict(color='orange', width=2)))

        # Forecast
        fig.add_trace(go.Scatter(x=forecast_df['Tanggal'], y=forecast_df['Forecast'], mode='lines', name='Forecast', line=dict(color='red', dash='dash')))
        
        # Confidence Interval
        fig.add_trace(go.Scatter(x=forecast_df['Tanggal'], y=forecast_df['Upper_Bound'], fill=None, mode='lines', line_color='rgba(255,0,0,0.2)', showlegend=False))
        fig.add_trace(go.Scatter(x=forecast_df['Tanggal'], y=forecast_df['Lower_Bound'], fill='tonexty', mode='lines', line_color='rgba(255,0,0,0.2)', name='Confidence Interval'))

        # Add vertical line to mark forecast start
        if not forecast_df.empty:
            forecast_start_date = forecast_df['Tanggal'].min()
            fig.add_vline(x=forecast_start_date, line_width=2, line_dash="dash", line_color="grey")
            fig.add_annotation(
                x=forecast_start_date, y=1, yref="paper",
                text="Start of Forecast", showarrow=True, arrowhead=1,
                font=dict(color="grey"),
                ax=0, ay=-40
            )

        fig.update_layout(
            title=f"Forecast Harga {komoditas} ({model_type})<br><sup>RMSE: {rmse:,.2f} | MAE: {mae:,.2f} | MAPE: {mape:.2f}%</sup>",
            xaxis_title="Tanggal",
            yaxis_title="Harga (Rp)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
            template="plotly_white"
        )
        fig.update_yaxes(tickprefix="Rp ", tickformat=",.0f")
        fig.update_xaxes(
            rangeslider_visible=True, # Tambahkan range slider untuk navigasi mudah
        )

        return fig, rmse, mae, mape, forecast_df

    # Machine Learning Models (XGBoost & Random Forest)
    df_feat = create_date_features(df_filtered.copy())
    df_feat = create_trend_features(df_feat)
    df_feat = create_lag_features(df_feat, n_lags=6)  # More lags for better patterns
    
    # Adjust rolling windows based on data length
    if len(df_feat) > 6:
        rolling_windows = [3, 6] if len(df_feat) <= 24 else [3, 6, 12]
        df_feat = create_rolling_features(df_feat, windows=rolling_windows)
    
    df_feat = df_feat.dropna()

    # Enhanced feature selection
    feature_cols = [col for col in df_feat.columns if col.startswith(('Harga_lag', 'Harga_rolling', 'price_diff', 'price_pct', 'momentum', 'volatility')) or col in ['year', 'month', 'quarter', 'dayofyear', 'month_sin', 'month_cos', 'quarter_sin', 'quarter_cos']]
    X = df_feat[feature_cols]
    y = df_feat['Harga']

    if len(X) < 5:
        raise ValueError("Tidak cukup data untuk training model ML setelah feature engineering")

    # Check for feature variance and handle it
    print(f"Feature variance check:")
    for col in X.columns:
        var = X[col].var()
        print(f"  {col}: {var:.6f}")
        if var < 1e-10:  # Very low variance
            print(f"    Warning: Feature {col} has very low variance, adding noise")
            X[col] = X[col] + np.random.normal(0, X[col].std() * 0.01 + 1e-6, len(X))

    # Split data
    split_idx = max(1, int(len(X) * 0.8))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # --- Model Training with Hyperparameter Tuning (GridSearchCV) ---
    if model_type == "XGBoost":
        print("Starting GridSearchCV for XGBoost...")
        # A small grid for demonstration to keep it relatively fast
        param_grid = {
            'max_depth': [4, 6],
            'learning_rate': [0.05, 0.1],
            'n_estimators': [500] # Fixed to speed up tuning
        }
        
        base_model = XGBRegressor(
            random_state=42,
            reg_alpha=0.1,
            reg_lambda=0.1,
            min_child_weight=1,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0.1
        )
        
        grid_search = GridSearchCV(estimator=base_model, param_grid=param_grid,
                                   cv=3, n_jobs=-1, verbose=0, scoring='neg_mean_squared_error')
        
        grid_search.fit(X_train, y_train)
        
        print(f"Best XGBoost parameters found: {grid_search.best_params_}")
        model = grid_search.best_estimator_

    else:  # Random Forest
        print("Starting GridSearchCV for RandomForest...")
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20],
            'min_samples_split': [2, 5]
        }

        base_model = RandomForestRegressor(
            random_state=42,
            bootstrap=True,
            n_jobs=-1,
            max_features='sqrt'
        )

        grid_search = GridSearchCV(estimator=base_model, param_grid=param_grid,
                                   cv=3, n_jobs=-1, verbose=0, scoring='neg_mean_squared_error')
        grid_search.fit(X_train, y_train)
        print(f"Best RandomForest parameters found: {grid_search.best_params_}")
        model = grid_search.best_estimator_

    # Model evaluation
    if len(X_test) > 0:
        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        mape = mean_absolute_percentage_error(y_test, y_pred)
    else:
        y_pred = model.predict(X_train)
        rmse = np.sqrt(mean_squared_error(y_train, y_pred))
        mae = mean_absolute_error(y_train, y_pred)
        mape = mean_absolute_percentage_error(y_train, y_pred)

    print(f"Model performance: RMSE={rmse:.2f}, MAE={mae:.2f}, MAPE={mape:.2f}%")

    # --- IMPROVED Future Prediction with better uncertainty modeling ---
    
    # Get historical volatility for noise injection
    historical_volatility = df_filtered['Harga'].pct_change().std()
    price_std = df_filtered['Harga'].std()
    
    # Enhanced future prediction with multiple scenarios
    last_features = df_feat.iloc[-1].copy()
    price_history = list(df_feat['Harga'])
    future_preds = []
    
    # Create future dates
    last_date = df_filtered['Tanggal'].max()
    future_dates = [last_date + pd.DateOffset(months=i+1) for i in range(forecast_horizon)]

    # Calculate trend from recent data
    recent_prices = df_filtered['Harga'].tail(min(12, len(df_filtered))).values
    if len(recent_prices) > 1:
        trend_slope = np.polyfit(range(len(recent_prices)), recent_prices, 1)[0]
    else:
        trend_slope = 0

    for i in range(forecast_horizon):
        # Create multiple scenarios for ensemble prediction
        scenario_predictions = []
        
        for scenario in range(5):  # 5 different scenarios
            # Prepare input with slight variations
            input_data = last_features[feature_cols].copy()
            
            # Add controlled randomness based on historical patterns
            if scenario > 0:
                # Add noise to lag features to simulate uncertainty
                for lag_col in [col for col in feature_cols if 'lag' in col]:
                    if lag_col in input_data.index:
                        noise_factor = np.random.normal(0, historical_volatility * 0.1)
                        input_data[lag_col] = input_data[lag_col] * (1 + noise_factor)
                
                # Add noise to rolling features
                for roll_col in [col for col in feature_cols if 'rolling' in col]:
                    if roll_col in input_data.index:
                        noise_factor = np.random.normal(0, historical_volatility * 0.05)
                        input_data[roll_col] = input_data[roll_col] * (1 + noise_factor)
            
            # Make prediction
            input_array = input_data.values.reshape(1, -1)
            scenario_pred = model.predict(input_array)[0]
            scenario_predictions.append(scenario_pred)
        
        # Combine scenarios (weighted average with trend)
        base_pred = np.mean(scenario_predictions)
        
        # Add trend component that decays over time
        trend_component = trend_slope * (i + 1) * np.exp(-i * 0.1)
        
        # Add seasonal component (simple sine wave)
        seasonal_component = price_std * 0.05 * np.sin(2 * np.pi * (i + 1) / 12)
        
        # Combine all components
        final_pred = base_pred + trend_component + seasonal_component
        
        # Add small random walk component
        if i > 0:
            random_walk = np.random.normal(0, price_std * 0.02)
            final_pred += random_walk
        
        # Ensure prediction is positive
        final_pred = max(final_pred, price_history[-1] * 0.1)
        
        future_preds.append(final_pred)
        price_history.append(final_pred)

        # Update features for next iteration
        next_date = future_dates[i]
        last_features['year'] = next_date.year
        last_features['month'] = next_date.month
        last_features['quarter'] = next_date.quarter
        last_features['dayofyear'] = next_date.dayofyear
        last_features['month_sin'] = np.sin(2 * np.pi * next_date.month / 12)
        last_features['month_cos'] = np.cos(2 * np.pi * next_date.month / 12)
        last_features['quarter_sin'] = np.sin(2 * np.pi * next_date.quarter / 4)
        last_features['quarter_cos'] = np.cos(2 * np.pi * next_date.quarter / 4)

        # Update lag features
        for lag in range(1, 7):
            if f'Harga_lag{lag}' in last_features.index:
                if lag == 1:
                    last_features[f'Harga_lag{lag}'] = price_history[-1]
                else:
                    last_features[f'Harga_lag{lag}'] = price_history[-lag] if len(price_history) >= lag else price_history[0]

        # Update rolling features
        for window in rolling_windows:
            if f'Harga_rolling_mean_{window}' in last_features.index:
                last_features[f'Harga_rolling_mean_{window}'] = np.mean(price_history[-window:])
            if f'Harga_rolling_std_{window}' in last_features.index:
                last_features[f'Harga_rolling_std_{window}'] = np.std(price_history[-window:]) if len(price_history) >= 2 else 0

        # Update trend features
        if len(price_history) >= 2:
            last_features['price_diff_1'] = price_history[-1] - price_history[-2]
            last_features['price_pct_change'] = (price_history[-1] - price_history[-2]) / price_history[-2]
        
        if len(price_history) >= 4:
            last_features['momentum_3'] = price_history[-1] / price_history[-4] - 1
            last_features['volatility_3'] = np.std(price_history[-3:])
        
        if len(price_history) >= 7:
            last_features['momentum_6'] = price_history[-1] / price_history[-7] - 1
            last_features['volatility_6'] = np.std(price_history[-6:])

    # Create forecast dataframe
    forecast_df = pd.DataFrame({
        'Tanggal': future_dates,
        'Forecast': future_preds
    })
    
    print(f"Forecast range: {min(future_preds):.2f} - {max(future_preds):.2f}")
    print(f"Forecast std: {np.std(future_preds):.2f}")

    # --- Plotting Interaktif dengan Plotly ---
    fig = go.Figure()

    # Data Aktual (Train & Test)
    fig.add_trace(go.Scatter(x=df_feat['Tanggal'], y=y, mode='lines+markers', name='Data Aktual', line=dict(color='blue', width=2)))

    # Prediksi Model (pada data test)
    if len(X_test) > 0:
        fig.add_trace(go.Scatter(x=df_feat.iloc[split_idx:]['Tanggal'], y=y_pred, mode='lines', name='Prediksi Model (Test)', line=dict(color='orange', width=2)))

    # Forecast
    fig.add_trace(go.Scatter(x=forecast_df['Tanggal'], y=forecast_df['Forecast'], mode='lines', name='Forecast', line=dict(color='red', dash='dash')))

    # Add vertical line to mark forecast start
    if not forecast_df.empty:
        forecast_start_date = forecast_df['Tanggal'].min()
        fig.add_vline(x=forecast_start_date, line_width=2, line_dash="dash", line_color="grey")
        fig.add_annotation(
            x=forecast_start_date, y=1, yref="paper",
            text="Start of Forecast", showarrow=True, arrowhead=1,
            font=dict(color="grey"),
            ax=0, ay=-40
        )

    fig.update_layout(
        title=f"Forecast Harga {komoditas} ({model_type})<br><sup>RMSE: {rmse:,.2f} | MAE: {mae:,.2f} | MAPE: {mape:.2f}%</sup>",
        xaxis_title="Tanggal",
        yaxis_title="Harga (Rp)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
        template="plotly_white"
    )
    fig.update_yaxes(tickprefix="Rp ", tickformat=",.0f")
    fig.update_xaxes(
        rangeslider_visible=True,
    )

    return fig, rmse, mae, mape, forecast_df