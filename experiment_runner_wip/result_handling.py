
import os
import json
import logging

from abc import ABC, abstractmethod

class ResultHandler(ABC):
    @abstractmethod
    def handle_result(self, result, **kwargs):
        pass

class ResultPrinter(ResultHandler):
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

    def handle_result(self, result, **kwargs):
        self.logger.info(result)
        # print(result)

# TODO Change this so it saves the result and the expected output as well into csv -> independent of the dataset used
class ResultTxtSaver(ResultHandler):
    def __init__(self, save_path: str, path_to_root:str, folder_naming_format:str, file_naming_format:str) -> None:
        self.save_path = save_path
        self.path_to_root = path_to_root
        self.folder_naming_format = folder_naming_format
        self.file_naming_format = file_naming_format
        self.result_subfolder_name = None

    def handle_result(self, result, **kwargs):
        experiment_settings = kwargs.get('experiment_settings')

        if experiment_settings is None:
            raise ValueError("No experiment settings provided")
        if self.result_subfolder_name is None:
            self.result_subfolder_name = os.path.join(self.path_to_root, self.save_path, self.folder_naming_format.format(**experiment_settings))
            if not os.path.exists(self.result_subfolder_name):
                os.mkdir(os.path.join(self.path_to_root, self.save_path, self.folder_naming_format.format(**experiment_settings)))

        result_file_path = os.path.join(self.result_subfolder_name, self.file_naming_format.format(**experiment_settings))
        result_subfolder = os.path.dirname(result_file_path)
        if not os.path.exists(result_subfolder):
            os.mkdir(result_subfolder)
            
        with open(result_file_path, 'a') as f:
            f.write(result + '\n')
            f.write(kwargs.get('expected') + '\n')


class CombinedHandler(ResultHandler):
    def __init__(self, handlers: 'list[ResultHandler]') -> None:
        self.handlers : 'list[ResultHandler]'= handlers

    def handle_result(self, result):
        for handler in self.handlers:
            handler.handle_result(result)

# TODO Before EVALUATOR - Implement the rest of the class
class ResultLoader:
    pass

# TODO Implement the rest of the class
class ResultEvaluator:
    pass


__all__ = ['ResultHandler', 'ResultPrinter', 'ResultTxtSaver', 'ResultLoader', 'ResultEvaluator']