def getLogger(name = None):
    from logging import getLogger
    return getLogger("experiments")


def setupLogging(out_log_level, file_log_level, experiment_name, path_to_root):
    """This function sets up logging for the experiment to save all experiment logs to a file and to print them to the console."""
    import logging
    from datetime import datetime
    from sys import stdout
    time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    logger = getLogger()
    logger.setLevel(min(out_log_level, file_log_level))

    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    ch = logging.StreamHandler(stdout)
    fh = logging.FileHandler(path_to_root + f'./experiments/logs/{experiment_name}-{time}.log')
    ch.setLevel(out_log_level)
    fh.setLevel(file_log_level)

    ch.setFormatter(formatter)
    fh.setFormatter(formatter)

    logger.addHandler(ch)
    logger.addHandler(fh)

    return logger

class TextNormalizer:
    """This class is used to normalize the text data to achieve better results when calculating the similarity between the texts."""
    def __init__(self, tokenizer = None, detokenizer = None):
        from sacremoses import MosesTokenizer, MosesDetokenizer
        self.tokenizer = tokenizer or MosesTokenizer(lang='en')
        self.detokenizer = detokenizer or MosesDetokenizer(lang='en')
            
    @staticmethod
    def identity(tokens: list[str]):
        return tokens
    
    @staticmethod
    def lower_tokens(tokens: list[str]):
        return [token.lower() for token in tokens]

    @staticmethod
    def filter_empty(tokens: list[str]):
        return [token for token in tokens if token.strip() != '']

    @staticmethod
    def filter_punctuation(tokens: list[str]):
        return [token for token in tokens if token not in set(list('.,!?'))]

    def __call__(self, text : str, transforms:list[str] = ['lower_tokens', 'filter_empty', 'filter_punctuation']) -> str:
        tokens = self.tokenizer.tokenize(text)
        tokens = self.formatting_pipeline(tokens, transforms)
        result = self.detokenizer.detokenize(tokens)
        return result

    def formatting_pipeline(self, tokens: list[str] | str, transforms):
        for transform in transforms:
            tokens = getattr(self, f'{transform}', self.identity)(tokens)
        return tokens