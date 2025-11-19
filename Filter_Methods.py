import numpy as np
import pandas as pd
import sys
import logging
from log_code import Logger
log_obj = Logger()
logger = log_obj.get_logs('Filter_Methods')
from sklearn.feature_selection import chi2, f_classif, f_regression, SelectKBest, mutual_info_classif, VarianceThreshold
from scipy.stats import ttest_ind, pearsonr, spearmanr
from sklearn.model_selection import train_test_split


class FilterMethod:
    def chisquare(self,df, df1 , y):
        try:
            logger.info(f"Before shape:{df.shape}")
            selector = SelectKBest(score_func=chi2, k='all')
            x_new = selector.fit_transform(df, y)
            #Score card creation
            chi2_score = pd.DataFrame(
                {
                    'Features':df.columns,
                    'Chi_score': selector.scores_,
                    'p values':selector.pvalues_
                }
            ).sort_values(by='Chi_score', ascending=False)
            logger.info(f'Chi score data frame :\n {chi2_score}')
            if 'sim' in chi2_score['Features'].values:
                chi2_score = chi2_score[chi2_score['Features'] != 'sim']

            remove_features = chi2_score[chi2_score['p values'] > 0.05]['Features']
            df_filtered = df.drop(columns=remove_features)
            df_filtered1 = df1.drop(columns=remove_features)
            logger.info(f"Removed columns: {list(remove_features)}")
            logger.info(f"After shape:{df_filtered.shape}")
            return df_filtered, df_filtered1
        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")

    def Anova_test(self,df,y):
        try:
            logger.info(df.columns)
            selector1 =SelectKBest(score_func=f_classif, k='all')
            x_new1 = selector1.fit_transform(df, y)
            anova = pd.DataFrame(
                {
                    'features':df.columns,
                    'Anova':selector1.scores_,
                    'p_values':selector1.pvalues_
                }
            ).sort_values(by='Anova', ascending=False)

            logger.info(anova)
            remove_feature1 = anova[anova['p_values'] >= 0.05]['features']
            df_filtered = df.drop(columns=remove_feature1)
            logger.info(f"Columns remove are: {list(remove_feature1)}")
            return df_filtered
        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")

    def multi_classif(self,df, y):
        try:
            m_selector = SelectKBest(score_func=mutual_info_classif, k='all')
            fl = m_selector.fit(df, y)
            multi_df = pd.DataFrame(
                {
                    'features': df.columns,
                    'Score': m_selector.scores_,
                }
            )
            logger.info(multi_df)
            return multi_df
        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            logger.error(f"{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}")

    def constant(self,x_train,x_test):
        try:
            con_v = VarianceThreshold(threshold=0)
            logger.info('Constant filter Constant method is applied....')
            logger.info(x_train)
            logger.info(x_train.shape)
            con_v.fit(x_train)
            logger.info(f'Columns in the train data are : {len(x_train.columns)} -> After applyin the constant columns with variance not 0 are : {sum(con_v.get_support())} and variance with 0 are : {sum(~con_v.get_support())}')
            x_train = x_train.drop(x_train.columns[~con_v.get_support()], axis=1)
            x_test = x_test.drop(x_test.columns[~con_v.get_support()], axis=1)
            logger.info(f'Columns after droping are : {x_train.columns}')
            return x_train, x_test
        except Exception as e:
            exc_type, exc_msg, exc_line = sys.exc_info()
            logger.error(f'{exc_type} at {exc_line.tb_lineno} as {exc_msg}')

    def quasi_constant(self,x_train, x_test):
        try:
            qcon_v = VarianceThreshold(threshold=0.01)
            # qcon_v.fit(x_train,x_test)
            logger.info('Constant filter Quasi Constant method is applied....')
            qcon_v.fit(x_train)
            logger.info(f'Columns in the train data are : {len(x_train.columns)} -> After applyin the constant columns with variance not 0 are : {sum(qcon_v.get_support())} and variance with 0 are : {sum(~qcon_v.get_support())}')
            x_train = x_train.drop(x_train.columns[~qcon_v.get_support()], axis=1)
            x_test = x_test.drop(x_test.columns[~qcon_v.get_support()], axis=1)
            logger.info(f'Columns after droping are : {x_train.columns}')
            return  x_train,x_test
        except Exception as e:
            exc_type, exc_msg, exc_line = sys.exc_info()
            logger.error(f'{exc_type} at {exc_line.tb_lineno} as {exc_msg}')

    def t_test_filter(self,df, df1, y):
        try:
            selected = []
            for i in df.columns:
                g1 = df[y==0][i]
                g2 = df[y==1][i]
                if g1.empty or g2.empty:
                    log.warning(f"{i}: empty groups, check y alignment.")
                    continue

                t, p = ttest_ind(g1, g2, nan_policy='omit')
                logger.info(f"T={t:.3f}, P={p:.5f}")
                if p < 0.05:
                    selected.append(i)

            logger.info(f"Selected Features: {selected}")
            return df[selected],df1[selected]
        except Exception as e:
            exc_type, exc_msg, exc_line = sys.exc_info()
            logger.error(f'{exc_type} at {exc_line.tb_lineno} as {exc_msg}')

    def co_relation(self,df,df1, y):
        try:
            # log.info(y)
            # log.info(y.isnull().sum())
            # y = y.map({'Yes':1, 'No':0}).astype(int)
            features_significant = []
            for i in df.columns:
                r, p = pearsonr(df[i], y)
                logger.info(f'{i}----->{r}')
                if p < 0.05:
                    features_significant.append(i)
            logger.info(f'{features_significant}')
            return df[features_significant], df1[features_significant]
        except Exception as e:
            exc_type, exc_msg, exc_line = sys.exc_info()
            logger.error(f'{exc_type} at {exc_line.tb_lineno} as {exc_msg}')


if __name__ == '__main__':
    obj = FilterMethod()
    df = pd.read_csv('C:\\Mrudula\\PycharmProjects\\Telco_Churn_project\\churn_updated.csv')
    X = df.drop(columns=['Churn'])
    y = df['Churn'].map({'Yes': 1, 'No': 0})  # if categorical target
    X = X.select_dtypes(include=['int64', 'float64'])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    obj.chisquare(X_train, X_test, y_train)
    obj.Anova_test(X_train, y_train)
    obj.multi_classif(X_train, y_train)
    obj.constant(X_train, X_test)
    obj.quasi_constant(X_train, X_test)
    obj.t_test_filter(X_train, X_test, y_train)
    obj.co_relation(X_train, X_test, y_train)