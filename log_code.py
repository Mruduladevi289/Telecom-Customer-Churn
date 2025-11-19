import logging
import os
import sys

class Logger:
    def get_logs(self, log_name):
        try:
            # Define log directory
            log_dir = 'C:\\Mrudula\\PycharmProjects\\Telco_Churn_project\\log_files'
            os.makedirs(log_dir, exist_ok=True)  # Create directory if it doesn’t exist

            # Define log file path
            log_path = os.path.join(log_dir, f'{log_name}.log')

            # Create logger
            logger = logging.getLogger(log_name)
            logger.setLevel(logging.DEBUG)

            # Create file handler
            handler = logging.FileHandler(log_path)
            formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)

            # Avoid duplicate handlers
            if not logger.handlers:
                logger.addHandler(handler)

            return logger

        except Exception:
            exc_type, exc_msg, exc_tb = sys.exc_info()
            print(f'{exc_type} at line {exc_tb.tb_lineno}: {exc_msg}')

