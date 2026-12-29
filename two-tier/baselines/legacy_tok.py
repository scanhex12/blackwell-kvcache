"""The tokenizer for the baselines on transformers 4.43.1 (KIVI, ShadowKV)."""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))


def legacy_tokenizer(repo):
    """The tokenizer of repo for tokenizers 0.19 (pinned by transformers 4.43.1), which cannot read the merges of a
    tokenizer.json written by tokenizers >= 0.20 as pairs: a copy with the merges as "a b" strings, the format of
    0.19, in tok-legacy/. The same ids and text as in the main environment (checked on the prompts of all tasks)."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    d = os.path.join(HERE, 'tok-legacy', repo.replace('/', '--'))
    if not os.path.exists(os.path.join(d, 'tokenizer.json')):
        os.makedirs(d, exist_ok=True)
        for f in ('tokenizer_config.json', 'special_tokens_map.json', 'config.json'):
            shutil.copy(hf_hub_download(repo, f), os.path.join(d, f))
        t = json.load(open(hf_hub_download(repo, 'tokenizer.json')))
        m = t['model']['merges']
        if m and isinstance(m[0], list):
            assert all(' ' not in a and ' ' not in b for a, b in m)
            t['model']['merges'] = [f'{a} {b}' for a, b in m]
        t['model'].pop('ignore_merges', None)
        json.dump(t, open(os.path.join(d, 'tokenizer.json.tmp'), 'w'), ensure_ascii=False)
        os.replace(os.path.join(d, 'tokenizer.json.tmp'), os.path.join(d, 'tokenizer.json'))
    return AutoTokenizer.from_pretrained(d)
