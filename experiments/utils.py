
def transcribeDataset():
    pass

def evaluateResults():
    pass

WhisperModelCtorArgs = [
'model_size_or_path',
'device',
'device_index',
'compute_type',
'cpu_threads',
'num_workers',
'download_root',
'local_files_only',
'files',
]

WhisperModelTranscribeArgs = [
"audio",
"language",
"task",
"beam_size",
"best_of",
"patience",
"length_penalty",
"repetition_penalty",
"no_repeat_ngram_size",
"temperature",
"compression_ratio_threshold",
"log_prob_threshold",
"no_speech_threshold",
"condition_on_previous_text",
"prompt_reset_on_temperature",
"initial_prompt",
"prefix",
"suppress_blank",
"suppress_tokens",
"without_timestamps",
"max_initial_timestamp",
"word_timestamps",
"prepend_punctuations",
"append_punctuations",
"vad_filter",
"vad_parameters",
"max_new_tokens",
"chunk_length",
"clip_timestamps",
"hallucination_silence_threshold",
"hotwords",
"language_detection_threshold",
"language_detection_segments"
]

formatting_dict_available_variables = [
'model',
'dataset',
'name',
'id',
'date',
'experiments'
]

python_keywords = "False, await, else, import, pass, None, break, except, in, raise, True, class, finally, is, return, and, continue, for, lambda, try, as, def, from, nonlocal, while, assert, del, global, not, with async, elif, if, or, yield".split(", ")

