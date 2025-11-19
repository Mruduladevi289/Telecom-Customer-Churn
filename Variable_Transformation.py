import numpy as np
import pandas as pd
from sklearn.preprocessing import power_transform, quantile_transform, QuantileTransformer
import logging
from log_code import Logger
log_obj = Logger()
logger = log_obj.get_logs('Variable_Transformation')
import sys



class VariableTrans:

    def power_transform_check(self,df, method='box-cox'):
        try:
            df_num = df.select_dtypes(include=['number']).copy()
            transformed = power_transform(df_num, method=method)
            df_pt = pd.DataFrame(transformed, columns=[col + '_pt' for col in df_num.columns], index=df.index)
            df_out = pd.concat([df, df_pt], axis=1)
            logger.info("Power transformation completed successfully.")
            return df_out
        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")
            return df


    def quantile_transform_check(self,df):
        try:
            df_num = df.select_dtypes(include=['number']).copy()
            transformed = quantile_transform(df_num, output_distribution='normal', random_state=42)
            df_qt = pd.DataFrame(transformed, columns=[col + '_qt' for col in df_num.columns], index=df.index)
            df_out = pd.concat([df, df_qt], axis=1)
            logger.info("Quantile transformation completed successfully.")
            logger.info(df_out.isnull().sum())
            logger.info(df_out.head(10))
            return df_out
        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")

    def sqrt_transform_check(self,df):
        try:
            df_num = df.select_dtypes(include=['number']).copy()

            for i in df_num.columns:
                df_num[i+'_sqrt'] = np.sqrt(df_num[i])

            logger.info("Square Root transformation completed successfully.")
            logger.info(np.isfinite(df_num))
            return df_num

        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")
            return df

    def log_transform_check(self,df):
        try:
            df_num = df.select_dtypes(include=['number']).copy()

            for i in df_num.columns:
                df_num[i+'_log'] = np.log(df_num[i] + 1)
            # df_log = pd.DataFrame(, columns=[col + '_log' for col in df_num.columns], index=df.index)
            # df_out = pd.concat([df, df_log], axis=1)
            logger.info(df_num.columns)
            logger.info(type(df_num))
            logger.info("Log(+1) transformation completed successfully.")
            logger.info(np.isfinite(df_num))
            return df_num

        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")
            return df

    def exp_transform_check(self,df):
        try:
            df_num = df.select_dtypes(include=['number']).copy()
            logger.info(df_num.isnull().sum())
            for i in df_num.columns:
                df_num[i+'_exp'] = np.exp(df_num[i] + 1)
            # df_log = pd.DataFrame(, columns=[col + '_log' for col in df_num.columns], index=df.index)
            # df_out = pd.concat([df, df_log], axis=1)
            logger.info(df_num.columns)
            logger.info(type(df_num))
            logger.info(np.isfinite(df_num).sum())
            logger.info("exp transformation completed successfully.")
            return df_num

        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")
            return df

    def cbrt_transform_check(self,df):
        try:
            df_num = df.select_dtypes(include=['number']).copy()

            for i in df_num.columns:
                df_num[i+'_cbrt'] = np.cbrt(df_num[i])

            logger.info("Cube root Root transformation completed successfully.")
            return df_num

        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")
            return df


    def tanh_transform_check(self,df):
        try:
            df_num = df.select_dtypes(include=['number']).copy()

            for i in df_num.columns:
                df_num[i+'_tanh'] = np.tanh(df_num[i])

            logger.info("Tanh root Root transformation completed successfully.")
            return df_num

        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")
            return df

    def quantile_rank_transform_check(self,df):
        try:
            df_num = df.select_dtypes(include=['number']).copy()
            transformed = QuantileTransformer(output_distribution='normal', random_state=42)
            transformed = transformed.fit_transform(df_num)
            df_qtr = pd.DataFrame(transformed, columns=[col + '_qtr' for col in df_num.columns], index=df.index)
            df_out = pd.concat([df, df_qtr], axis=1)
            logger.info("Quantile rank transformation completed successfully.")
            return df_out
        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")

    def power_trans(self,df):
        try:
            df_num = df.select_dtypes(include=['number']).copy()
            for i in df_num.columns:
                df_num[i + '_tsqrt'] = 1/np.sqrt(df_num[i])
            return df_num
        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")

if __name__ == "__main__":
    obj = VariableTrans()
    df = pd.read_csv('C:\\Mrudula\\PycharmProjects\\Telco_Churn_project\\churn_updated.csv')
    obj.power_transform_check(df)
    obj.quantile_transform_check(df)
    obj.sqrt_transform_check(df)
    obj.log_transform_check(df)
    obj.exp_transform_check(df)
    obj.cbrt_transform_check(df)
    obj.tanh_transform_check(df)
    obj.quantile_rank_transform_check(df)
    obj.power_trans(df)
