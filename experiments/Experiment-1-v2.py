# %% [markdown]
# # Experiment 1
# 
# This experiment is tring to figure out ways to improve the performance of the Whisper model using prompt-engineering techniques.
# Since we are trying to improve the text generation performance of the model for Python code dictation, we will use the following prompt-engineering techniques:
# 1. Adding a prompt that describes commonly used Python keywords, functions, and libraries, shortly said, what should the Whisper model expect.

# %%
# imports
import dataset_loader as dl

import faster_whisper as fw

import logging
import jiwer
import json
import utils

# %%
# default values
in_dev = False
just_test = False

# %%
# experiment values
experiment_name = 'Experiment_1-v2'


# %%
# Automatic settings generation
path_to_root = '../' #if in_dev else './'

logger = utils.setupLogging(logging.INFO, logging.DEBUG, experiment_name, path_to_root)

just_test = False

model_size = 'base.en' if just_test else 'large-v3'

download_root =  path_to_root + './.cache/whisper_models/'

dataset_part = 'test' if just_test else 'tts_conala_dataset'

experiment_name_info = {
    'model_size': model_size,
    'dataset_part': dataset_part
}

# %%
# dataset loading
loader = dl.DatasetLoader('./dataset/', path_to_root=path_to_root)
dataset = loader.load(dataset_part)

# component preparation
model = fw.WhisperModel(model_size_or_path=model_size,
                        device='cuda',
                        download_root=download_root)
print('Model loaded')


# %%
# experiment - expected values
normalizer = utils.TextNormalizer()
from os.path import basename

use_intro_text = False
separator = " "



keywords_ordered = [ "def", "return", "if", "for", "in", "import", "else", "elif", "class", "True", "False", "while", "with", "try", "except", "finally", "as", "from", "pass", "and", "or", "not", "is", "raise", "lambda", "global", "continue", "break", "yield", "assert", "async", "await", "nonlocal", "del"]
# brace_list = "opening parenthesis, closing parenthesis, opening bracket, closing bracket, opening brace, closing brace".split(", ")
standard_libraries = [ "os", "sys", "math", "statistics", "random", "datetime", "time", "collections", "itertools", "functools", "re", "json", "csv", "os.path", "shutil", "subprocess", "unittest", "threading", "multiprocessing", "http.client", "urllib", "hashlib", "socket", "argparse", "logging"]
popular_libraries = [ "NumPy", "Pandas", "Matplotlib", "Seaborn", "Scikit-learn", "TensorFlow", "Keras", "PyTorch", "NLTK (Natural Language Toolkit)", "SpaCy", "Scrapy", "BeautifulSoup", "Requests", "Flask", "Django", "SQLAlchemy", "Pillow (PIL)", "OpenCV", "Plotly", "Dash", "Bokeh", "PyTest", "Celery", "Paramiko", "Pygame"]
library_names_list = standard_libraries + popular_libraries
builtin_functions = [ "print", "len", "type", "int", "float", "str", "list", "dict", "set", "tuple", "sum", "min", "max", "abs", "round", "sorted", "zip", "map", "filter", "range", "enumerate", "all", "any", "open", "input"]

keywords = ("The following text may contain Python keywords like: " if use_intro_text else "") + separator.join(keywords_ordered)
# braces = ("The following text may contain braces like as words: " if use_intro_text else "") + separator.join(brace_list)
libraries = ("The following text may contain library names like: " if use_intro_text else "") + separator.join(library_names_list)
builtin = ("The following text may contain builtin functions like: " if use_intro_text else "") + separator.join(builtin_functions)

# The round robin of the prompts
prompt = []
for i in zip(keywords_ordered, popular_libraries, standard_libraries, builtin_functions):
    prompt.append(separator.join(i))
prompt = separator.join(reversed(prompt))

transcribe_settings = {
    "initial_prompt": prompt,
}

logger.info(f'Starting the experiment - {experiment_name}')
results = []
for data in dataset:
    file_path = data.file_path
    expected = data.transcript

    logger.info(f'Processing      {basename(data.file_path)}')
    

    transcript, _ = model.transcribe(file_path, **transcribe_settings)
    output = " ".join([segment.text for segment in transcript])
    
    logger.debug(f'Unfiltered      Expected: {expected}')
    logger.debug(f'Unfiltered      Output: {output}')


    # tokenization and detokenization
    formated_output = normalizer(output)
    formated_expected = normalizer(expected)
    
    # composing the results text
    logger.debug(f'Used/normalized Expected: {formated_expected}')
    logger.debug(f'Used/normalized Output: {formated_output}')
    result_text = {"expected": formated_expected,
                   "predicted": formated_output}

    # composing the results values
    formated_wer_value = jiwer.wer(formated_expected, formated_output)
    wer_value = jiwer.wer(expected, output)

    logger.debug(f'Unfiltered      WER: {wer_value:4.4f}')
    logger.debug(f'Used/normalized WER: {formated_wer_value:4.4f}')
    result_values = {"wer" : formated_wer_value}

    results.append(result_text | result_values)

logger.info('Experiment finished')
corpus_wer = jiwer.wer([result["expected"] for result in results], [result["predicted"] for result in results])
logger.info(f'WER aggregated: {corpus_wer}')

# %%
# Results saving
json_dict = experiment_name_info | {"results": results, "corpus_wer": corpus_wer} | {"transcribe_settings": transcribe_settings}

with open(f'./results/{experiment_name}_results.json', 'w') as f:
    logger.info('Saving the results')
    json.dump(json_dict, f, indent=4)

# %%


# %%
# ploting results

# %%
# anti import measure
__all__ = []
assert __name__ == '__main__', f'Module {experiment_name} is not intended to be imported'


