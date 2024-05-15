import argparse
import transformers
import soundfile as sf
import torch
from datasets import load_dataset
import logging
import json, os
from collections import namedtuple
import numpy as np

TTSData = namedtuple("TTSData", ["name", "text", "id"])

# TODO implement converting text to format that can be read by the model without skipping words
class SnippetTransformer:

    def __call__(self, text):
        return text

# TODO implement reading from JSON file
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
        self.embeddings_dataset = load_dataset("Matthijs/cmu-arctic-xvectors", split="validation")
        self.speaker_embedding = torch.tensor(self.embeddings_dataset[7306]['xvector']).unsqueeze(0).to(torch.float32)
        self.pipeline = transformers.pipeline("text-to-speech", model="microsoft/speecht5_tts")

    def generate(self, text, name, speaker_embedding = None):
        pipeline = transformers.pipeline("text-to-speech", model="microsoft/speecht5_tts")
        audio = pipeline(text, forward_params={"speaker_embeddings": speaker_embedding or self.speaker_embedding})
        return audio["audio"], audio["sampling_rate"]
        


def main(args, logger : logging.Logger):
    json_loader = GenFileLoader(args.path, args.path_to_root)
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
    with open(os.path.join(dirname, 'info.json'), "w") as file:
        json.dump(info_dict, file, indent=4)

    

logging.basicConfig(level=logging.ERROR)

if __name__ == '__main__':
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    parser = argparse.ArgumentParser(description='Text to Speech Dataset Generation')
    parser.add_argument('--path_to_root', type=str, default='../', help='Path to the root directory of the project')
    parser.add_argument('--path', type=str, default='./dataset/generation_test.json', help='Path to the JSON file holding the generation data')
    args = parser.parse_args([] if "__file__" not in globals() else None)
    main(args, logger)

__all__ = []