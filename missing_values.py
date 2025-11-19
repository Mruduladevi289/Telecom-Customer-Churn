from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import numpy as np
import sys
import logging
from log_code import Logger
log_obj = Logger()
logger = log_obj.get_logs('missing_values')

class Iterative:
    def it_imp(self,df):
        try:
            logger.info('Iterative imputer started...')
            numeric_df = df.select_dtypes(include=[np.number])
            logger.info(f'Checking the null values :-\n{numeric_df.isnull().sum()}')

            logger.info(f"Numeric columns selected for imputation: {list(numeric_df.columns)}")

            imputer = IterativeImputer(estimator=DecisionTreeRegressor(),max_iter=10, initial_strategy='mean')

            df_imputed = imputer.fit_transform(numeric_df)
            df1= pd.DataFrame(df_imputed, columns=numeric_df.columns, index=numeric_df.index)

            # Replace the original numeric columns with the imputed ones
            df[numeric_df.columns] = df_imputed

            logger.info(f"Imputation complete. Shape: {df1.shape}")
            logger.info(f"Missing values after imputation:\n{df1.isnull().sum()}")

            return df1

        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f'{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}')
if __name__ == '__main__':
    df = pd.read_csv('C:\\Mrudula\\PycharmProjects\\Telco_Churn_project\\churn_updated.csv')
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)

    obj = Iterative()
    df_imputed = obj.it_imp(df)