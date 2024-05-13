
# Done Add result handler class
# Done Add result saver
# Done Add result loader
# Done Add result evaluator

import logging

from abc import ABC, abstractmethod

class ResultHandler(ABC):
    @abstractmethod
    def handle_result(self, result):
        pass

    @abstractmethod
    def save_result(self, result):
        pass

class ResultPrinter(ResultHandler):
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger(__name__)

    def handle_result(self, result):
        self.logger.info(result)
        print(result)

    def save_result(self, result):
        pass

# TODO After RUNNER - Implement the rest of the class
class ResultSaver(ResultHandler):
    pass

# TODO Before EVALUATOR - Implement the rest of the class
class ResultLoader(ResultHandler):
    pass

# TODO Implement the rest of the class
class ResultEvaluator(ResultHandler):
    pass

__all__ = ['ResultHandler', 'ResultPrinter', 'ResultSaver', 'ResultLoader', 'ResultEvaluator']