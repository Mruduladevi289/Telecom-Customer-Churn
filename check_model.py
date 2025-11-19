import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV
import logging
from log_code import Logger
log_obj = Logger()
logger = log_obj.get_logs('check_model')
import sys

def  che(train_ind,train_dep):
    try:
        logger.info("Started....")
        reg = LogisticRegression()
        reg.fit(train_ind,train_dep)
        logger.info(f'test accuracy : {accuracy_score(train_dep, reg.predict(train_ind))}')

        param_grid = [
            # L2 penalty (works with lbfgs, newton-cg, sag, saga)
            {
                'penalty': ['l2'],
                'C': [0.001, 0.01, 0.1, 1.0, 10.0],
                'solver': ['lbfgs', 'newton-cg', 'sag', 'saga'],
                'class_weight': [None, 'balanced'],
                'max_iter': [200, 500],
            },
            # L1 penalty (works with liblinear and saga)
            {
                'penalty': ['l1'],
                'C': [0.001, 0.01, 0.1, 1.0, 10.0],
                'solver': ['liblinear', 'saga'],
                'class_weight': [None, 'balanced'],
                'max_iter': [200, 500],
            },
            # ElasticNet penalty (only works with saga)
            {
                'penalty': ['elasticnet'],
                'C': [0.001, 0.01, 0.1, 1.0],
                'solver': ['saga'],
                'class_weight': [None, 'balanced'],
                'l1_ratio': [0.25, 0.5, 0.75],
                'max_iter': [500, 1000],
            },
            # No regularization
            {
                'penalty': ['none'],
                'solver': ['lbfgs', 'newton-cg', 'sag', 'saga'],
                'max_iter': [200, 500],
            }
        ]

        grid = GridSearchCV(reg, param_grid, cv=5, scoring='accuracy')
        grid.fit(train_ind, train_dep)
        logger.info(f'Best :{grid.best_params_}')
        logger.info(f'Best score:{grid.best_score_}')
    except Exception as e:
        er_ty, er_msg, er_lin = sys.exc_info()
        logger.error(f'Issue is : {er_lin.tb_lineno} : due to : {er_msg}')
if __name__ == '__main__':
    X = np.random.rand(100, 5)
    y = np.random.randint(0, 2, 100)
    che(X, y)