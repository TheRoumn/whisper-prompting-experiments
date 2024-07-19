# %% [markdown]
# # Experiment 2
# 
# This experiment is tring to figure out ways to improve the performance of the Whisper model using prompt-engineering techniques.
# Since we are trying to improve the text generation performance of the model for Python code dictation, we will use the following prompt-engineering techniques:
# 1. Adding a template that the model can use as a style/format to match.
# 2. We will also iterate over the dataset to try and find the best number of templates that can be used to improve the model's performance.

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
experiment_name = 'Experiment_2'

# %%
# Automatic settings generation
path_to_root = '../' #if in_dev else './'
logger = utils.setupLogging(logging.INFO, logging.DEBUG, experiment_name, path_to_root)

model_size = 'base.en' if just_test else 'large-v1'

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


# %%
# experiment - templates
from collections import defaultdict
normalizer = utils.TextNormalizer()
from os.path import basename
# logger.setLevel(logging.INFO)

logger.debug('Loading templates')
# load the knowledgebase
with open(path_to_root + './experiments/Experiment-2-knowledgebase.json') as file:
    conala_train_split_knowledgebase = json.load(file)

# extracting the normalized text
conala_train_split_knowledgebase = [normalizer(template["text"]) for template in conala_train_split_knowledgebase["data"]]

# creating a dictionary of words to examples
word2example = defaultdict(lambda: set())
for idx, example in enumerate(conala_train_split_knowledgebase):
    for word in example.split():
        word2example[word].add(idx)

# function for finding the best example to use as a template
def find_best_example(transcript):
    found_examples = defaultdict(lambda: 0) # example -> number of matching words from the transcript
    for word in transcript.split():
        for example_id in word2example[word]:
            found_examples[example_id] += 1
    found_examples = sorted([(example_id, count) for example_id, count in found_examples.items()], key=lambda item: item[1], reverse=True)
    if len(found_examples) == 0:
        return "" 
    return conala_train_split_knowledgebase[found_examples[0][0]]
logger.debug('Templates loaded')
logger.info('Starting the experiment')
logger.debug(f'Using model:   {model_size}')
logger.debug(f'Using dataset: {dataset_part}')

results = []
for data in dataset:
    file_path = data.file_path
    expected = data.transcript
    transcribe_settings = {
        "initial_prompt": None,
        "language": "en"
    }

    logger.info(f'Processing      {basename(data.file_path)}')
    

    transcript, _ = model.transcribe(file_path, **transcribe_settings)
    output = " ".join([segment.text for segment in transcript])

    # find the best template for normalized output
    best_template = find_best_example(normalizer(output))
    transcribe_settings["initial_prompt"] = best_template
    logger.debug(f'Base transcribe: {output}')
    logger.debug(f'Best match:      {best_template}')

    formated_output = normalizer(output)
    formated_expected = normalizer(expected)
    base_wer = jiwer.wer(formated_expected, formated_output)
    logger.debug(f'Base WER: {base_wer:4.4f}')

    transcript, _ = model.transcribe(file_path, **transcribe_settings)
    output = " ".join([segment.text for segment in transcript])

    
    logger.debug(f'Unfiltered      Expected: {expected}')
    logger.debug(f'Unfiltered      Output:   {output}')


    # tokenization and detokenization
    formated_output = normalizer(output)
    
    # composing the results text
    logger.debug(f'Used/normalized Expected: {formated_expected}')
    logger.debug(f'Used/normalized Output:   {formated_output}')

    result_text = {"expected": formated_expected,
                   "predicted": formated_output}

    # composing the results values
    wer_value = jiwer.wer(expected, output)
    formated_wer_value = jiwer.wer(formated_expected, formated_output)

    logger.debug(f'Unfiltered      WER: {wer_value:4.4f}')
    logger.debug(f'Used/normalized WER: {formated_wer_value:4.4f}')
    result_values = {"wer" : formated_wer_value}

    results.append(result_text | result_values)

logger.info('Experiment finished')

corpus_wer = jiwer.wer([result["expected"] for result in results], [result["predicted"] for result in results])
logger.info(f'WER aggregated: {corpus_wer}')


# %%
# Results saving
json_dict = experiment_name_info | {"results": results, "corpus_wer": corpus_wer}

with open(f'./results/{experiment_name}_{model_size}_results.json', 'w') as f:
    logger.info('Saving the results')
    json.dump(json_dict, f, indent=4)

# %%


# %%
# ploting results

# %%
# anti import measure
__all__ = []
assert __name__ == '__main__', f'Module {experiment_name} is not intended to be imported'


