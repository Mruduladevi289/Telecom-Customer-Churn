import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from feature_engine.outliers import Winsorizer, OutlierTrimmer
from Visuals import plot_kde_comparison
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import logging
from log_code import Logger
log_obj = Logger()
logger = log_obj.get_logs('Outliers')


class Outlier:
    def Winzos(self,df, method='gaussian', fold=2.5):
        try:
            logger.info(f"Starting Winsorization: {df.shape}")
            df_num = df.select_dtypes(include=['number']).copy()

            # Drop low-variance columns
            low_var_cols = [col for col in df_num.columns if df_num[col].nunique() <= 2]
            if low_var_cols:
                logger.warning(f"Skipping low-variance columns: {low_var_cols}")
                df_num = df_num.drop(columns=low_var_cols)

            tf = Winsorizer(capping_method=method, tail='both', fold=fold)
            df_o1 = tf.fit_transform(df_num)
            df[df_o1.columns] = df_o1[df_o1.columns]
            logger.info('Done')
            logger.info(df_o1.head(5))

            return df
        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f'{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}')
            return None

    # def Outlier_trim(self): Data is lossing
    #     try:
    #         log.info("Outlier_trim has started................")
    #         tf1 = OutlierTrimmer()
    #     except Exception:
    #         exc_type, exc_msg, exc_tb = sys.exc_info()
    #         log.error(f'{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}')

    def Isolation_forests(self, df):
        try:
            logger.info(f'Before checking the shape: {df.shape}')
            logger.info("IsolationForest with capping has started...")

            # Step 1: Select only numeric columns
            df_num = df.select_dtypes(include=['number']).copy()
            logger.info(f"Selected numeric columns: {list(df_num.columns)}")

            # Step 2: Drop columns with NaNs or constant values
            df_num = df_num.dropna(axis=1, how='any')
            df_num = df_num.loc[:, df_num.nunique() > 1]

            if df_num.empty:
                logger.warning("No valid numeric columns found for IsolationForest.")
                return df

            # Step 3: Fit IsolationForest safely
            iso = IsolationForest(contamination=0.1, random_state=42)
            df_num['Outlier'] = iso.fit_predict(df_num)
            logger.info("IsolationForest fitting complete.")

            # Step 4: Cap values based on IQR for outliers only
            for col in df_num.columns:
                if col != 'Outlier':
                    try:
                        Q1 = df_num[col].quantile(0.25)
                        Q3 = df_num[col].quantile(0.75)
                        IQR = Q3 - Q1
                        lower_limit = Q1 - 1.5 * IQR
                        upper_limit = Q3 + 1.5 * IQR

                        mask_outliers = df_num['Outlier'] == -1
                        df_num.loc[mask_outliers & (df_num[col] < lower_limit), col] = lower_limit
                        df_num.loc[mask_outliers & (df_num[col] > upper_limit), col] = upper_limit

                    except Exception as inner_e:
                        logger.warning(f"Skipping column {col} due to error: {inner_e}")

            # Step 5: Drop Outlier flag safely
            if 'Outlier' in df_num.columns:
                df_num.drop(columns=['Outlier'], inplace=True)

            # Step 6: Update original dataframe
            df[df_num.columns] = df_num[df_num.columns]

            logger.info(f'After checking the shape: {df.shape}')
            logger.info("IsolationForest capping completed successfully.")
            return df

        except Exception as e:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")
            return df

    def percentail_cap(self,df, lower_per=0.01, upper_per=0.99):
        try:
            df = df.copy()
            for col in df.columns:
                lower = df[col].quantile(lower_per)
                upper = df[col].quantile(upper_per)
                df[col] = df[col].clip(lower, upper)
            plot_kde_comparison(df, '_qt', 'r', f'Outlier-percentile')
        except Exception as e:
            logger.error(f"Error in IsolationForest: {str(e)}")
            return df


if __name__ == '__main__':
    obj = Outlier()
    df = pd.read_csv('C:\\Mrudula\\PycharmProjects\\Telco_Churn_project\\churn_updated.csv')
    obj.Winzos(df,method = 'gaussian',fold =2.5)
    obj.Isolation_forests(df)
    obj.percentail_cap(df)