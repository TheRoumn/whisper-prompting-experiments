import argparse
import transformers
import soundfile as sf
import torch
from datasets import load_dataset
import logging
import json, os
from collections import namedtuple
import numpy as np
from sacremoses import MosesTokenizer, MosesDetokenizer
from num2words import num2words
import re

# Run with: python tts_dataset_generation --tasks json dataset --transform

TTSData = namedtuple("TTSData", ["name", "text", "id"])

def dataset_contraints(dataset_item, constraints: dict = {"partition": "valid"}):
    return all(dataset_item[key] == value for key, value in constraints.items())


class CoNaLaDatasetGenerator:
    def __init__(self, split = "test"):
        self.conala_dataset = load_dataset("neulab/conala", "curated", split=split)

    def get_dataset(self):
        return self.conala_dataset

    def get_generator(self, key = None):
        return (item[key] if key is not None else item for item in self.conala_dataset)

# TODO implement converting text to format that can be read by the model without skipping words
class SnippetTransformer:
    def __init__(self, max_tokens = None) -> None:
        self.max_tokens = max_tokens
        self.punctuation_to_words = {
            ".": "dot",
            ",": "comma",
            ";": "semicolon",
            ":": "colon",
            "!": "exclamation mark",
            "?": "question mark",
            "(": "opening parenthesis",
            ")": "closing parenthesis",
            "[": "opening bracket",
            "]": "closing bracket",
            "{": "opening curly",
            "}": "closing curly",
            "<": "opening angle",
            ">": "closing angle",
            "+": "plus",
            "-": "minus",
            "*": "times",
            "/": "divide",
            "=": "equals",
            "%": "percent",
            "&": "and",
            "|": "or",
            "^": "xor",
            "~": "not",
            "@": "at",
            "#": "hashtag",
            "$": "dollar sign",
            "_": "underscore",
            "`": "backtick",
            "'": "single quote",
            "\"": "double quote",
            "\\": "backslash",
            "/": "forward slash",
            # " ": "space",
            # "\n": "new line",
            # "\t": "tab"
        }
        self.number_pattern = re.compile(r'^[-+]?\d+(\.\d+)?$')

    def transform(self, text : str):
        text = text.lstrip()
        # skip comments and docstrings
        if text.startswith("#") or text.startswith("//") or text.startswith("/*") or text.startswith("'''") or text.startswith('"""'):
            return ""
        found_substitution = self.punctuation_to_words.get(text)
        if found_substitution:
            return self.punctuation_to_words[text]
        # replace all punctuation with their respective words if the text is not a punctuation itself
        for key, value in self.punctuation_to_words.items():
            text = " ".join(word for word in text.replace(key, " " + value + " ").strip().split(' ') if len(word) > 0) # TODO find a way to replace duble spaces with single spaces
        # replace numbers with words
        # Find all numbers in the text
        text = " ".join(num2words(word) if self.number_pattern.match(word) is not None else word for word in text.split(' ')) # TODO find a way transcribe floats to words
        return text
        

    def __call__(self, text):
        if isinstance(text, str):
            return self.transform(text)
        elif isinstance(text, list):
            resulting_list = [transformed for item in text if len(transformed := self.transform(item)) > 0]
            resulting_list = resulting_list[:self.max_tokens if self.max_tokens else len(resulting_list)]
            return resulting_list
        else:
            raise ValueError("Unsupported type for text")
        
class CodeTokenFilter:
    pass


class GenFileLoader:
    def __init__(self, path, path_to_root):
        self.path = path
        self.path_to_root = path_to_root

    def load_into_generator(self):
        path_to_file = os.path.join(self.path_to_root, self.path)
        
        with open(path_to_file, "r") as file:
            data = json.load(file)
        return ( TTSData(os.path.join(self.path_to_root, data['destination'], str(data['naming_scheme']).format(**item) + '.wav'), item['text'], item['id']) for item in data["data"])
    
    def get_file(self):
        path_to_file = os.path.join(self.path_to_root, self.path)
        with open(path_to_file, "r") as file:
            return json.load(file)


class TTSAudioGenerator:
    def __init__(self):
        import torch
        self.embeddings_dataset = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
        self.speaker_embedding = torch.tensor(self.embeddings_dataset[7306]['xvector']).unsqueeze(0).to(torch.float32)
        torch.cuda.is_available()
        self.pipeline = transformers.pipeline("text-to-speech", model="microsoft/speecht5_tts", device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    def generate(self, text, name, speaker_embedding = None):
        # pipeline = transformers.pipeline("text-to-speech", model="microsoft/speecht5_tts", device=torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        audio = self.pipeline(text, forward_params={"speaker_embeddings": speaker_embedding or self.speaker_embedding})
        return audio["audio"], audio["sampling_rate"]

def main(args, logger : logging.Logger):
    # Creating the JSON file from the base dataset
    if 'json' in args.tasks:
        logger.info("Generating JSON file")
        python_generator = CoNaLaDatasetGenerator(args.dataset_split).get_generator()
        tokenizer = MosesTokenizer()
        transformer = SnippetTransformer(args.max_tokens)
        filter = None
        
        records = []
        for i, item in enumerate(python_generator):
            if i >= args.start_index:
                snippet = item['snippet']
                tokens = tokenizer.tokenize(snippet, escape=False)
                if args.transform:
                    tokens = transformer(tokens)
                # if filter(transformed):
                if filter is not None and not filter(tokens):
                    continue
                records.append({
                    "id": i - args.start_index + 1,
                    "text": tokens if isinstance(tokens, str) else " ".join(tokens)
                })
            if args.count is not None and i >= args.start_index + args.count:
                break

        json_data = {
            "name": args.name,
            "dataset": args.base_dataset,
            "dataset_part": args.dataset_name,
            "split": args.dataset_split,
            "destination": args.destination,
            "naming_scheme": args.naming_scheme,
            "data": records
        }

        with open(os.path.join(args.path_to_root, args.destination_file), "w") as file:
            json.dump(json_data, file, indent=4)

        del json_data # free up memory
    # Generating the dataset from the JSON file above using TTS model
    if 'dataset' in args.tasks:
        logger.info("Generating Dataset")
        json_loader = GenFileLoader(args.gen_file, args.path_to_root)
        tts_data = json_loader.load_into_generator()
        tts_file = json_loader.get_file()
        generator = TTSAudioGenerator()

        info_dict = {
            "name": tts_file["name"],
            "location": "Unknown",
            "format": "wav",
            "sampleRate": -1,
            "sampleType": "Unknown",
            "files": []
        }

        
        for data in tts_data:
            audio, sampling_rate = generator.generate(data.text, data.name)
            if not os.path.exists(dirname := os.path.dirname(data.name)):
                os.makedirs(dirname)
            sf.write(data.name, audio, sampling_rate)
            logger.info(f"Generated audio for {os.path.basename(data.name)}")
            info_dict["files"].append({
                "name": os.path.basename(data.name),
                "expectedOutput": data.text
            })
        info_dict['location'] = os.path.relpath(dirname, args.path_to_root)
        info_dict['sampleRate'] = sampling_rate
        info_dict['sampleType'] = audio.dtype.name

        logger.info(f"Saving info file to {os.path.join(dirname, 'info.json')}")
        with open(os.path.join(dirname, 'info.json'), "w") as file:
            json.dump(info_dict, file, indent=4)

    

logging.basicConfig(level=logging.ERROR)

if __name__ == '__main__':
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    parser = argparse.ArgumentParser(description='Text to Speech Dataset Generation')
    parser.add_argument('-t','--tasks', type=str, nargs='+', choices=['json', 'dataset'], help='The tasks to run')
    group = parser.add_argument_group('Dataset Generation JSON', description='The following arguments are used only when the task "json" is selected')
    # group.add_argument('--generate_json', action='store_true', help='Generate a JSON file for tts data generation')
    group.add_argument('--base_dataset', type=str, default='neulab/conala', help='Dataset to use as base for the generation of tts data')
    group.add_argument('--dataset_name', type=str, default='curated', help='Name of the dataset part to use as base for the generation of tts data from the base dataset')
    group.add_argument('--dataset_split', type=str, default='test', help='Split of the dataset to use as base for the generation of tts data')
    group.add_argument('--start_index', type=int, default=0, help='Index from the dataset to start the generation from')
    group.add_argument('--count', type=int, default=None, help='Number of items to generate from the dataset')

    group.add_argument('--max_tokens', type=int, default=30, help='Maximum number of tokens to generate from code_tokens in base dataset')

    group.add_argument('--transform', action='store_true', help='Transform the text to a format that can be read by the model without skipping words')
    
    group.add_argument('--name', type=str, default='TTS CoNaLa Dataset', help='Name of the dataset in the generation file')
    group.add_argument('--naming_scheme', type=str, default='tts_conala_dataset_{id}', help='Naming scheme for the generated files')
    group.add_argument('--destination', type=str, default='dataset/tts_conala_dataset', help='Destination folder for the generated files')
    group.add_argument('--destination_file', type=str, default='./dataset/tts_conala_generation.json', help='Path to the JSON file to save the generation data')
    
    group = parser.add_argument_group('Dataset Generation from JSON via TTS', description='The following arguments are used only when the task "dataset" is selected')
    # group.add_argument('--generate_dataset', action='store_true', help='Generate the dataset from the tts data generation json file')
    group.add_argument('--gen_file', type=str, default='dataset/tts_conala_generation.json', help='Path to the JSON file holding the generation data')
    
    group = parser.add_argument_group('Helper Arguments')
    group.add_argument('-r','--path_to_root', type=str, default='../', help='Path to the root directory of the project')
    
    args = parser.parse_args([] if "__file__" not in globals() else None)
    # additional arguments processing
    args.tasks = set(args.tasks) if args.tasks else set()
    
    main(args, logger)

__all__ = []