# Discrete Embedding-Space Adversarial Attacks on Transformer Classifiers
This repository is the main wrapper/runner for the adversarial attack code for my thesis. Currently, I am doing basic experimenting with 2 Jupyter notebooks on Colab and gradually converting them into a more structured set of scripts to run on a server. 

I worked mainly with the code from repositories by original paper authors or with my own fork:
- [GBDA repo(my fork)](https://github.com/otabrzak/text-adversarial-attack)
- [TextAttack repo](https://github.com/QData/TextAttack)

Both the scripts and their documentation are in progress and are not currently complete. 

# Performed experiments

I already tried both GBDA and HotFlip against [bert-base-uncased finetuned on imdb](https://huggingface.co/textattack/bert-base-uncased-imdb). For HotFlip, I had to write my own code for the word swapping, since TextAttack's version works on the character level. Both attacks worked in the Colab notebook and can be run again from the [attack_notebook.ipynb](attack_notebook.ipynb), but they both need parameter tuning. 

---


# Repository overview
```markdown
attack-thesis
 ┣ attacks
 ┃ ┣ attack_gbda.py
 ┃ ┗ attack_hotflip.py
 ┣ config
 ┣ data
 ┃ ┗ dataset.py
 ┣ eval
 ┃ ┗ gbda_evaluate_adv_samples.py
 ┣ models
 ┣ .env.example
 ┣ .gitignore
 ┣ README.md
 ┣ attack_notebook.ipynb
 ┣ finetuning_notebook.ipynb
 ┗ requirements.txt
```

## Running the scripts (the following is work in progress) 
### Install dependencies
```console
# on Windows
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

```


```console
# on Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Note: fine-tuning and attacking a BERT style model on your own hardware ~6 gigabytes of VRAM.
