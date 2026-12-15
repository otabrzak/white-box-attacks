# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.

import argparse
from tqdm import tqdm
import os
import torch
from transformers import GPT2LMHeadModel, GPT2Config


!pip install jiwer #for Colab
from bert_score.utils import get_idf_dict
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoModelForCausalLM
import transformers
import math
import argparse
import math
import jiwer
import numpy as np
import os
import warnings
transformers.logging.set_verbosity(transformers.logging.ERROR)
import time
import torch
import torch.nn.functional as F

def target_offset(examples):
    examples["label"] = list(map(lambda x: x - 1, examples["label"]))
    return examples

def load_data(args):
    if args.dataset == "dbpedia14":
        dataset = load_dataset("csv", column_names=["label", "title", "sentence"],
                                data_files={"train": os.path.join(args.data_folder, "dbpedia_csv/train.csv"),
                                            "validation": os.path.join(args.data_folder, "dbpedia_csv/test.csv")})
        dataset = dataset.map(target_offset, batched=True)
        num_labels = 14
    elif args.dataset == "ag_news":
        dataset = load_dataset("ag_news")
        num_labels = 4
    elif args.dataset == "imdb":
        dataset = load_dataset("stanfordnlp/imdb")
        num_labels = 2
    elif args.dataset == "yelp":
        dataset = load_dataset("yelp_polarity")
        num_labels = 2
    elif args.dataset == "mnli":
        dataset = load_dataset("glue", "mnli")
        num_labels = 3
    dataset = dataset.shuffle(seed=0)

    return dataset, num_labels

def wer(x, y):
    x = " ".join(["%d" % i for i in x])
    y = " ".join(["%d" % i for i in y])

    return jiwer.wer(x, y)


def bert_score(refs, cands, weights=None):
    refs_norm = refs / refs.norm(2, -1).unsqueeze(-1)
    if weights is not None:
        refs_norm *= weights[:, None]
    else:
        refs_norm /= refs.size(1)
    cands_norm = cands / cands.norm(2, -1).unsqueeze(-1)
    cosines = refs_norm @ cands_norm.transpose(1, 2)
    # remove first and last tokens; only works when refs and cands all have equal length (!!!)
    cosines = cosines[:, 1:-1, 1:-1]
    R = cosines.max(-1)[0].sum(1)
    return R


def log_perplexity(logits, coeffs):
    shift_logits = logits[:, :-1, :].contiguous()
    shift_coeffs = coeffs[:, 1:, :].contiguous()
    shift_logits = shift_logits[:, :, :shift_coeffs.size(2)]
    return -(shift_coeffs * F.log_softmax(shift_logits, dim=-1)).sum(-1).mean()



FALSY_STRINGS = {'off', 'false', '0'}
TRUTHY_STRINGS = {'on', 'true', '1'}
def bool_flag(s):
    """
    Parse boolean arguments from the command line.
    """
    if s.lower() in FALSY_STRINGS:
        return False
    elif s.lower() in TRUTHY_STRINGS:
        return True
    else:
        raise argparse.ArgumentTypeError("invalid value for a boolean flag")

# offset target by 1 if labels start from 1
def target_offset(examples):
    examples["label"] = list(map(lambda x: x - 1, examples["label"]))
    return examples

def get_output_file(args, model, start, end):
    suffix = ''
    if args.finetune:
        suffix += '_finetune'
    if args.dataset == 'mnli':
        dataset_str = f"{args.dataset}_{args.mnli_option}_{args.attack_target}"
    else:
        dataset_str = args.dataset
    attack_str = args.adv_loss
    if args.adv_loss == 'cw':
        attack_str += f'_kappa={args.kappa}'

    model_name = model.replace('/', '-')
    output_file = f"{model_name}_{dataset_str}{suffix}_{start}-{end}"
    output_file += f"_iters={args.num_iters}_{attack_str}_lambda_sim={args.lam_sim}_lambda_perp={args.lam_perp}_emblayer={args.embed_layer}_{args.constraint}.pth"

    return output_file

def load_checkpoints(args):
    if args.dataset == 'mnli':
        adv_log_coeffs = {'premise': [], 'hypothesis': []}
        clean_texts = {'premise': [], 'hypothesis': []}
        adv_texts = {'premise': [], 'hypothesis': []}
    else:
        adv_log_coeffs, clean_texts, adv_texts = [], [], []
    clean_logits, adv_logits, times, labels = [], [], [], []

    for i in tqdm(range(args.start_index, args.end_index, args.num_samples)):
        output_file = get_output_file(args, args.surrogate_model, i, i + args.num_samples)
        output_file = os.path.join(args.adv_samples_folder, output_file)
        if os.path.exists(output_file):
            checkpoint = torch.load(output_file)
            clean_logits.append(checkpoint['clean_logits'])
            adv_logits.append(checkpoint['adv_logits'])
            labels += checkpoint['labels']
            times += checkpoint['times']
            if args.dataset == 'mnli':
                adv_log_coeffs['premise'] += checkpoint['adv_log_coeffs']['premise']
                adv_log_coeffs['hypothesis'] += checkpoint['adv_log_coeffs']['hypothesis']
                clean_texts['premise'] += checkpoint['clean_texts']['premise']
                clean_texts['hypothesis'] += checkpoint['clean_texts']['hypothesis']
                adv_texts['premise'] += checkpoint['adv_texts']['premise']
                adv_texts['hypothesis'] += checkpoint['adv_texts']['hypothesis']
            else:
                adv_log_coeffs += checkpoint['adv_log_coeffs']
                clean_texts += checkpoint['clean_texts']
                adv_texts += checkpoint['adv_texts']
        else:
            print('Skipping %s' % output_file)
    clean_logits = torch.cat(clean_logits, 0)
    adv_logits = torch.cat(adv_logits, 0)
    return clean_texts, adv_texts, clean_logits, adv_logits, adv_log_coeffs, labels, times

def print_args(args):
    args_dict = vars(args)
    for arg_name, arg_value in sorted(args_dict.items()):
        print(f"\t{arg_name}: {arg_value}")

def embedding_from_weights(w):
    layer = torch.nn.Embedding(w.size(0), w.size(1))
    layer.weight.data = w

    return layer

def load_gpt2_from_dict(dict_path, output_hidden_states=False):
    state_dict = torch.load(dict_path)['model']

    config = GPT2Config(
        vocab_size=30522,
        n_embd=1024,
        n_head=8,
        activation_function='relu',
        n_layer=24,
        output_hidden_states=output_hidden_states
    )
    model = GPT2LMHeadModel(config)
    model.load_state_dict(state_dict)
    # The input embedding is not loaded automatically
    model.set_input_embeddings(embedding_from_weights(state_dict['transformer.wte.weight'].cpu()))

    return model

def main(args):
    pretrained = args.model.startswith('textattack')
    output_file = get_output_file(args, args.model, args.start_index, args.start_index + args.num_samples)
    output_file = os.path.join(args.adv_samples_folder, output_file)
    print(f"Outputting files to {output_file}")
    if os.path.exists(output_file):
        print('Skipping batch as it has already been completed.')
        return

    # Load dataset
    dataset, num_labels = load_data(args)
    label_perm = lambda x: x
    if pretrained and args.model == 'textattack/bert-base-uncased-MNLI':
        label_perm = lambda x: (x + 1) % 3

    # Load tokenizer, model, and reference model
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    tokenizer.model_max_length = 512
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=num_labels).cuda()
    if not pretrained:
        # Load model to attack
        suffix = '_finetune' if args.finetune else ''
        model_checkpoint = os.path.join(args.result_folder, '%s_%s%s.pth' % (args.model.replace('/', '-'), args.dataset, suffix))
        print('Loading checkpoint: %s' % model_checkpoint)
        if os.path.exists(model_checkpoint):
            model.load_state_dict(torch.load(model_checkpoint))
        else:
            print(f'Checkpoint {model_checkpoint} not found. Using default pre-trained HuggingFace weights.')
        tokenizer.model_max_length = 512
    if args.model == 'gpt2':
        tokenizer.padding_side = "right"
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id

    ref_model = AutoModelForCausalLM.from_pretrained(args.model, output_hidden_states=True).cuda()

    with torch.no_grad():
        embeddings = model.get_input_embeddings()(torch.arange(0, tokenizer.vocab_size).long().cuda())
        ref_embeddings = ref_model.get_input_embeddings()(torch.arange(0, tokenizer.vocab_size).long().cuda())

    # encode dataset using tokenizer
    if args.dataset == "mnli":
        testset_key = "validation_%s" % args.mnli_option
        preprocess_function = lambda examples: tokenizer(
            examples['premise'], examples['hypothesis'], max_length=256, truncation=True)
    else:
        text_key = 'text' if (args.dataset in ["ag_news", "imdb", "yelp"]) else 'sentence'
        testset_key = 'test' if (args.dataset in ["ag_news", "imdb", "yelp"]) else 'validation'
        preprocess_function = lambda examples: tokenizer(examples[text_key], max_length=256, truncation=True)
    encoded_dataset = dataset.map(preprocess_function, batched=True)

    # Compute idf dictionary for BERTScore
    if args.constraint == "bertscore_idf":
        if args.dataset == 'mnli':
            idf_dict = get_idf_dict(dataset['train']['premise'] + dataset['train']['hypothesis'], tokenizer, nthreads=20)
        else:
            idf_dict = get_idf_dict(dataset['train'][text_key], tokenizer, nthreads=20)

    if args.dataset == 'mnli':
        adv_log_coeffs = {'premise': [], 'hypothesis': []}
        clean_texts = {'premise': [], 'hypothesis': []}
        adv_texts = {'premise': [], 'hypothesis': []}
    else:
        adv_log_coeffs, clean_texts, adv_texts = [], [], []
    clean_logits = []
    adv_logits = []
    token_errors = []
    times = []

    assert args.start_index < len(encoded_dataset[testset_key]), 'Starting index %d is larger than dataset length %d' % (args.start_index, len(encoded_dataset[testset_key]))
    end_index = min(args.start_index + args.num_samples, len(encoded_dataset[testset_key]))
    adv_losses, ref_losses, perp_losses, entropies = torch.zeros(end_index - args.start_index, args.num_iters), torch.zeros(end_index - args.start_index, args.num_iters), torch.zeros(end_index - args.start_index, args.num_iters), torch.zeros(end_index - args.start_index, args.num_iters)
    for idx in range(args.start_index, end_index):
        input_ids = encoded_dataset[testset_key]['input_ids'][idx]
        if args.model == 'gpt2':
            token_type_ids = None
        else:
            token_type_ids = encoded_dataset[testset_key]['token_type_ids'][idx]
        label = label_perm(encoded_dataset[testset_key]['label'][idx])
        clean_logit = model(input_ids=torch.LongTensor(input_ids).unsqueeze(0).cuda(),
                             token_type_ids=(None if token_type_ids is None else torch.LongTensor(token_type_ids).unsqueeze(0).cuda())).logits.data.cpu()
        print('LABEL')
        print(label)
        print('TEXT')
        print(tokenizer.decode(input_ids))
        print('LOGITS')
        print(clean_logit)

        forbidden = np.zeros(len(input_ids)).astype('bool')
        # set [CLS] and [SEP] tokens to forbidden
        forbidden[0] = True
        forbidden[-1] = True
        offset = 0 if args.model == 'gpt2' else 1
        if args.dataset == 'mnli':
            # set either premise or hypothesis to forbidden
            premise_length = len(tokenizer.encode(encoded_dataset[testset_key]['premise'][idx]))
            input_ids_premise = input_ids[offset:(premise_length-offset)]
            input_ids_hypothesis = input_ids[premise_length:len(input_ids)-offset]
            if args.attack_target == "hypothesis":
                forbidden[:premise_length] = True
            else:
                forbidden[(premise_length-offset):] = True
        forbidden_indices = np.arange(0, len(input_ids))[forbidden]
        forbidden_indices = torch.from_numpy(forbidden_indices).cuda()
        token_type_ids_batch = (None if token_type_ids is None else torch.LongTensor(token_type_ids).unsqueeze(0).repeat(args.batch_size, 1).cuda())

        start_time = time.time()
        with torch.no_grad():
            orig_output = ref_model(torch.LongTensor(input_ids).cuda().unsqueeze(0)).hidden_states[args.embed_layer]
            if args.constraint.startswith('bertscore'):
                if args.constraint == "bertscore_idf":
                    ref_weights = torch.FloatTensor([idf_dict[idx] for idx in input_ids]).cuda()
                    ref_weights /= ref_weights.sum()
                else:
                    ref_weights = None
            elif args.constraint == 'cosine':
                # GPT-2 reference model uses last token embedding instead of pooling
                if args.model == 'gpt2' or 'bert-base-uncased' in args.model:
                    orig_output = orig_output[:, -1]
                else:
                    orig_output = orig_output.mean(1)
            log_coeffs = torch.zeros(len(input_ids), embeddings.size(0))
            indices = torch.arange(log_coeffs.size(0)).long()
            log_coeffs[indices, torch.LongTensor(input_ids)] = args.initial_coeff
            log_coeffs = log_coeffs.cuda()
            log_coeffs.requires_grad = True

        optimizer = torch.optim.Adam([log_coeffs], lr=args.lr)
        start = time.time()
        for i in range(args.num_iters):
            optimizer.zero_grad()
            coeffs = F.gumbel_softmax(log_coeffs.unsqueeze(0).repeat(args.batch_size, 1, 1), hard=False) # B x T x V
            inputs_embeds = (coeffs @ embeddings[None, :, :]) # B x T x D
            pred = model(inputs_embeds=inputs_embeds, token_type_ids=token_type_ids_batch).logits
            if args.adv_loss == 'ce':
                adv_loss = -F.cross_entropy(pred, label * torch.ones(args.batch_size).long().cuda())
            elif args.adv_loss == 'cw':
                top_preds = pred.sort(descending=True)[1]
                correct = (top_preds[:, 0] == label).long()
                indices = top_preds.gather(1, correct.view(-1, 1))
                adv_loss = (pred[:, label] - pred.gather(1, indices).squeeze() + args.kappa).clamp(min=0).mean()

            # Similarity constraint
            ref_embeds = (coeffs @ ref_embeddings[None, :, :])
            pred = ref_model(inputs_embeds=ref_embeds)
            if args.lam_sim > 0:
                output = pred.hidden_states[args.embed_layer]
                if args.constraint.startswith('bertscore'):
                    ref_loss = -args.lam_sim * bert_score(orig_output, output, weights=ref_weights).mean()
                else:
                    if args.model == 'gpt2' or 'bert-base-uncased' in args.model:
                        output = output[:, -1]
                    else:
                        output = output.mean(1)
                    cosine = (output * orig_output).sum(1) / output.norm(2, 1) / orig_output.norm(2, 1)
                    ref_loss = -args.lam_sim * cosine.mean()
            else:
                ref_loss = torch.Tensor([0]).cuda()

            # (log) perplexity constraint
            if args.lam_perp > 0:
                perp_loss = args.lam_perp * log_perplexity(pred.logits, coeffs)
            else:
                perp_loss = torch.Tensor([0]).cuda()

            # Compute loss and backward
            total_loss = adv_loss + ref_loss + perp_loss
            total_loss.backward()

            entropy = torch.sum(-F.log_softmax(log_coeffs, dim=1) * F.softmax(log_coeffs, dim=1))
            if i % args.print_every == 0:
                print('Iteration %d: loss = %.4f, adv_loss = %.4f, ref_loss = %.4f, perp_loss = %.4f, entropy=%.4f, time=%.2f' % (
                    i+1, total_loss.item(), adv_loss.item(), ref_loss.item(), perp_loss.item(), entropy.item(), time.time() - start))

            # Gradient step
            log_coeffs.grad.index_fill_(0, forbidden_indices, 0)
            optimizer.step()

            # Log statistics
            adv_losses[idx - args.start_index, i] = adv_loss.detach().item()
            ref_losses[idx - args.start_index, i] = ref_loss.detach().item()
            perp_losses[idx - args.start_index, i] = perp_loss.detach().item()
            entropies[idx - args.start_index, i] = entropy.detach().item()
        times.append(time.time() - start_time)

        print('CLEAN TEXT')
        if args.dataset == 'mnli':
            clean_premise = tokenizer.decode(input_ids_premise)
            clean_hypothesis = tokenizer.decode(input_ids_hypothesis)
            clean_texts['premise'].append(clean_premise)
            clean_texts['hypothesis'].append(clean_hypothesis)
            print('%s %s' % (clean_premise, clean_hypothesis))
        else:
            clean_text = tokenizer.decode(input_ids[offset:(len(input_ids)-offset)])
            clean_texts.append(clean_text)
            print(clean_text)
        clean_logits.append(clean_logit)

        print('ADVERSARIAL TEXT')
        with torch.no_grad():
            for j in range(args.gumbel_samples):
                adv_ids = F.gumbel_softmax(log_coeffs, hard=True).argmax(1)
                if args.dataset == 'mnli':
                    if args.attack_target == 'premise':
                        adv_ids_premise = adv_ids[offset:(premise_length-offset)].cpu().tolist()
                        adv_ids_hypothesis = input_ids_hypothesis
                    else:
                        adv_ids_premise = input_ids_premise
                        adv_ids_hypothesis = adv_ids[premise_length:len(adv_ids)-offset].cpu().tolist()
                    adv_premise = tokenizer.decode(adv_ids_premise)
                    adv_hypothesis = tokenizer.decode(adv_ids_hypothesis)
                    x = tokenizer(adv_premise, adv_hypothesis, max_length=256, truncation=True, return_tensors='pt')
                    token_errors.append(wer(input_ids_premise + input_ids_hypothesis, x['input_ids'][0]))
                else:
                    adv_ids = adv_ids[offset:len(adv_ids)-offset].cpu().tolist()
                    adv_text = tokenizer.decode(adv_ids)
                    x = tokenizer(adv_text, max_length=256, truncation=True, return_tensors='pt')
                    token_errors.append(wer(adv_ids, x['input_ids'][0]))
                adv_logit = model(input_ids=x['input_ids'].cuda(), attention_mask=x['attention_mask'].cuda(),
                                  token_type_ids=(x['token_type_ids'].cuda() if 'token_type_ids' in x else None)).logits.data.cpu()
                if adv_logit.argmax() != label or j == args.gumbel_samples - 1:
                    if args.dataset == 'mnli':
                        adv_texts['premise'].append(adv_premise)
                        adv_texts['hypothesis'].append(adv_hypothesis)
                        print('%s %s' % (adv_premise, adv_hypothesis))
                    else:
                        adv_texts.append(adv_text)
                        print(adv_text)
                    adv_logits.append(adv_logit)
                    break

        # remove special tokens from adv_log_coeffs
        if args.dataset == 'mnli':
            adv_log_coeffs['premise'].append(log_coeffs[offset:(premise_length-offset), :].cpu())
            adv_log_coeffs['hypothesis'].append(log_coeffs[premise_length:(log_coeffs.size(0)-offset), :].cpu())
        else:
            adv_log_coeffs.append(log_coeffs[offset:(log_coeffs.size(0)-offset), :].cpu()) # size T x V

        print('')
        print('CLEAN LOGITS')
        print(clean_logit) # size 1 x C
        print('ADVERSARIAL LOGITS')
        print(adv_logit)   # size 1 x C

    print("Token Error Rate: %.4f (over %d tokens)" % (sum(token_errors) / len(token_errors), len(token_errors)))
    torch.save({
        'adv_log_coeffs': adv_log_coeffs,
        'adv_logits': torch.cat(adv_logits, 0), # size N x C
        'adv_losses': adv_losses,
        'adv_texts': adv_texts,
        'clean_logits': torch.cat(clean_logits, 0),
        'clean_texts': clean_texts,
        'entropies': entropies,
        'labels': list(map(label_perm, encoded_dataset[testset_key]['label'][args.start_index:end_index])),
        'perp_losses': perp_losses,
        'ref_losses': ref_losses,
        'times': times,
        'token_error': token_errors,
    }, output_file)

# %%
parser = argparse.ArgumentParser(description="White-box attack.")

# Bookkeeping
parser.add_argument("--result_folder", default="result/", type=str,
    help="folder for loading trained models")
parser.add_argument("--gpt2_checkpoint_folder", default="result/", type=str,
    help="folder for loading GPT2 model trained with BERT tokenizer")
parser.add_argument("--adv_samples_folder", default="adv_samples/", type=str,
    help="folder for saving generated samples")
parser.add_argument("--dump_path", default="", type=str,
    help="Path to dump logs")

# Data
parser.add_argument("--data_folder", default="./data", type=str,
    help="folder in which to store data")
parser.add_argument("--dataset", default="imdb", type=str,
    choices=["dbpedia14", "ag_news", "imdb", "yelp", "mnli"],
    help="classification dataset to use")
parser.add_argument("--mnli_option", default="matched", type=str,
    choices=["matched", "mismatched"],
    help="use matched or mismatched test set for MNLI")
parser.add_argument("--num_samples", default=1, type=int,
    help="number of samples to attack")

# Model
parser.add_argument("--model", default="bert-base-uncased", type=str,
    help="type of model")
parser.add_argument("--finetune", default=False, type=bool_flag,
    help="load finetuned model")

# Attack setting
parser.add_argument("--start_index", default=0, type=int,
    help="starting sample index")
parser.add_argument("--num_iters", default=100, type=int,
    help="number of epochs to train for")
parser.add_argument("--batch_size", default=10, type=int,
    help="batch size for gumbel-softmax samples")
parser.add_argument("--attack_target", default="premise", type=str,
    choices=["premise", "hypothesis"],
    help="attack either the premise or hypothesis for MNLI")
parser.add_argument("--initial_coeff", default=15, type=int,
    help="initial log coefficients")
parser.add_argument("--adv_loss", default="cw", type=str,
    choices=["cw", "ce"],
    help="adversarial loss")
parser.add_argument("--constraint", default="bertscore_idf", type=str,
    choices=["cosine", "bertscore", "bertscore_idf"],
    help="constraint function")
parser.add_argument("--lr", default=3e-1, type=float,
    help="learning rate")
parser.add_argument("--kappa", default=5, type=float,
    help="CW loss margin")
parser.add_argument("--embed_layer", default=-1, type=int,
    help="which layer of LM to extract embeddings from")
parser.add_argument("--lam_sim", default=1, type=float,
    help="embedding similarity regularizer")
parser.add_argument("--lam_perp", default=1, type=float,
    help="(log) perplexity regularizer")
parser.add_argument("--print_every", default=10, type=int,
    help="print loss every x iterations")
parser.add_argument("--gumbel_samples", default=100, type=int,
    help="number of gumbel samples; if 0, use argmax")

# Configure arguments for execution inside the notebook environment
custom_args = [
    "--model", "textattack/bert-base-uncased-imdb",
    "--num_iters", "10",
    "--num_samples", "10"
]

args = parser.parse_args(args=custom_args)
print_args(args)

# Execute attack
begin_time = time.time()
main(args)
print("Running program took %.2f seconds" % (time.time() - begin_time))

# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the CC-by-NC license found in the
# LICENSE file in the root directory of this source tree.
#
import torch
from torch.utils.data import Dataset
import numpy as np
from datasets import load_dataset
import transformers
from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
import math
import random
from tqdm import tqdm
import torch.nn.functional as F
transformers.logging.set_verbosity(transformers.logging.ERROR)
import tensorflow as tf
import tensorflow_hub as hub
import argparse
import json
import os

def evaluate(model, tokenizer, testset, text_key=None, batch_size=10, pretrained=False, label_perm=(lambda x: x)):
    """
    Compute the accuracy of a model on a testset
    """
    num_samples = len(testset)
    num_batches = int(math.ceil(num_samples / batch_size))
    corr = []
    with torch.no_grad():
        for i in range(num_batches):
            lower = i * batch_size
            upper = min((i+1) * batch_size, num_samples)
            examples = testset[lower:upper]
            y = torch.LongTensor(examples['label'])
            if text_key is None:
                if pretrained:
                    x = tokenizer(examples['premise'], examples['hypothesis'], padding='max_length',
                                  max_length=256, truncation=True, return_tensors='pt')
                else:
                    x = tokenizer(examples['premise'], examples['hypothesis'], padding=True,
                                  truncation=True, return_tensors='pt')
            else:
                if pretrained:
                    x = tokenizer(examples[text_key], padding='max_length', max_length=256,
                                  truncation=True, return_tensors='pt')
                else:
                    x = tokenizer(examples[text_key], padding=True, truncation=True, return_tensors='pt')
            preds = model(input_ids=x['input_ids'].cuda(), attention_mask=x['attention_mask'].cuda(),
                          token_type_ids=(x['token_type_ids'].cuda() if 'token_type_ids' in x else None)).logits.cpu()
            if label_perm is not None:
                corr.append(preds.argmax(1).eq(label_perm(y)))
            else:
                corr.append(preds.argmax(1).eq(y))

    return torch.cat(corr, 0)

class TokenDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        return item

    def __len__(self):
        return len(self.encodings['label'])

def evaluate_adv_samples(model, tokenizer, tokenizer_surr, adv_log_coeffs, clean_texts, labels,
                         attack_target=None, gumbel_samples=100, gumbel_batch_size=10, batch_size=10,
                         print_every=10, pretrained=False, pretrained_surrogate=False, label_perm=(lambda x: x)):

    assert len(adv_log_coeffs) == len(labels) == len(clean_texts)
    num_samples = len(labels)
    all_corr = []
    if attack_target == '':
        all_sentences = []
    else:
        all_sentences = {'hypothesis': [], 'premise': []}
    with torch.no_grad():
        for i in tqdm(range(num_samples)):
            if attack_target == 'premise':
                log_coeffs = adv_log_coeffs['premise'][i].cuda().unsqueeze(0).repeat(gumbel_batch_size, 1, 1)
            elif attack_target == 'hypothesis':
                log_coeffs = adv_log_coeffs['hypothesis'][i].cuda().unsqueeze(0).repeat(gumbel_batch_size, 1, 1)
            else:
                log_coeffs = adv_log_coeffs[i].cuda().unsqueeze(0).repeat(gumbel_batch_size, 1, 1)
            adv_ids = []

            # Batch sampling of adv_ids
            num_batches = int(math.ceil(gumbel_samples / gumbel_batch_size))
            for j in range(num_batches):
                adv_ids.append(F.gumbel_softmax(log_coeffs, hard=True).argmax(-1))
            adv_ids = torch.cat(adv_ids, 0)[:gumbel_samples]
            evalset = {}

            text_key = None
            sentences = [tokenizer_surr.decode(adv_id) for adv_id in adv_ids]
            if attack_target == 'premise':
                premise = sentences
                hypothesis = [clean_texts['hypothesis'][i]] * gumbel_samples
                all_sentences['premise'].append(premise)
                all_sentences['hypothesis'].append(hypothesis)
                evalset['premise'] = premise
                evalset['hypothesis'] = hypothesis
            elif attack_target == 'hypothesis':
                premise = [clean_texts['premise'][i]] * gumbel_samples
                hypothesis = sentences
                all_sentences['premise'].append(premise)
                all_sentences['hypothesis'].append(hypothesis)
                evalset['premise'] = premise
                evalset['hypothesis'] = hypothesis
            else:
                all_sentences.append(sentences)
                evalset['text'] = sentences
                text_key = 'text'
            evalset['label'] = [labels[i]] * gumbel_samples
            evalset = TokenDataset(evalset)
            corr = evaluate(model, tokenizer, evalset, text_key, batch_size,
                            pretrained=pretrained, label_perm=label_perm)
            all_corr.append(corr.unsqueeze(0))
            if (i+1) % print_every == 0:
                print('Adversarial accuracy = %.4f' % torch.cat(all_corr, 0).float().mean(1).eq(1).float().mean())

    all_corr = torch.cat(all_corr, 0)
    _, min_index = all_corr.float().cummin(1)
    embed = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
    if attack_target == 'premise':
        clean_embeddings = embed(clean_texts['premise'])
        adv_texts = [all_sentences['premise'][j][min_index[j, -1]] for j in range(num_samples)]
    elif attack_target == 'hypothesis':
        clean_embeddings = embed(clean_texts['hypothesis'])
        adv_texts = [all_sentences['hypothesis'][j][min_index[j, -1]] for j in range(num_samples)]
    else:
        clean_embeddings = embed(clean_texts)
        adv_texts = [all_sentences[j][min_index[j, -1]] for j in range(num_samples)]
    adv_embeddings = embed(adv_texts)
    cosine_sim = tf.reduce_mean(tf.reduce_sum(clean_embeddings * adv_embeddings, axis=1))
    print('Cosine similarity = %.4f' % cosine_sim)

    return all_sentences, all_corr, cosine_sim


def main_eval(args):
    # Load data
    dataset, num_labels = load_data(args)
    if args.dataset == 'mnli':
        text_key = None
        testset_key = 'validation_%s' % args.mnli_option
    else:
        text_key = 'text' if (args.dataset in ["ag_news", "imdb", "yelp"]) else 'sentence'
        testset_key = 'test' if (args.dataset in ["ag_news", "imdb", "yelp"]) else 'validation'

    # Load target model
    pretrained = args.target_model.startswith('textattack')
    pretrained_surrogate = args.surrogate_model.startswith('textattack')
    suffix = '_finetune' if args.finetune else ''
    tokenizer = AutoTokenizer.from_pretrained(args.target_model, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.target_model, num_labels=num_labels).cuda()
    if not pretrained:
        model_checkpoint = os.path.join(args.result_folder, '%s_%s%s.pth' % (args.target_model.replace('/', '-'), args.dataset, suffix))
        print('Loading checkpoint: %s' % model_checkpoint)
        if os.path.exists(model_checkpoint):
            model.load_state_dict(torch.load(model_checkpoint))
        else:
            print(f'Checkpoint {model_checkpoint} not found. Using default pre-trained HuggingFace weights.')
        tokenizer.model_max_length = 512
    if args.target_model == 'gpt2':
        tokenizer.padding_side = "right"
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id

    label_perm = lambda x: x
    if pretrained:
        if args.target_model == 'textattack/bert-base-uncased-MNLI' or args.target_model == 'textattack/xlnet-base-cased-MNLI':
            label_perm = lambda x: (x + 1) % 3
        elif args.target_model == 'textattack/roberta-base-MNLI':
            label_perm = lambda x: -(x - 1) + 1

    # Compute clean accuracy
    corr = evaluate(model, tokenizer, dataset[testset_key], text_key, pretrained=pretrained, label_perm=label_perm)
    print('Clean accuracy = %.4f' % corr.float().mean())

    surr_tokenizer = AutoTokenizer.from_pretrained(args.surrogate_model, use_fast=True)
    surr_tokenizer.model_max_length = 512
    if args.surrogate_model == 'gpt2':
        surr_tokenizer.padding_side = "right"
        surr_tokenizer.pad_token = tokenizer.eos_token

    clean_texts, adv_texts, clean_logits, adv_logits, adv_log_coeffs, labels, times = load_checkpoints(args)

    label_perm = lambda x: x
    if pretrained and args.surrogate_model != args.target_model:
        if args.target_model == 'textattack/bert-base-uncased-MNLI' or args.target_model == 'textattack/xlnet-base-cased-MNLI':
            label_perm = lambda x: (x + 1) % 3
        elif args.target_model == 'textattack/roberta-base-MNLI':
            label_perm = lambda x: -(x - 1) + 1

    attack_target = args.attack_target if args.dataset == 'mnli' else ''
    all_sentences, all_corr, cosine_sim = evaluate_adv_samples(
        model, tokenizer, surr_tokenizer, adv_log_coeffs, clean_texts, labels, attack_target=attack_target,
        gumbel_samples=args.gumbel_samples, batch_size=args.batch_size, print_every=args.print_every,
        pretrained=pretrained, pretrained_surrogate=pretrained_surrogate, label_perm=label_perm)

    print("__logs:" + json.dumps({
        "cosine_similarity": float(cosine_sim),
        "adv_acc2": all_corr.float().mean(1).eq(1).float().mean().item()
    }))
    output_file = get_output_file(args, args.surrogate_model, args.start_index, args.end_index)
    output_file = os.path.join(args.adv_samples_folder,
                               'transfer_%s_%s' % (args.target_model.replace('/', '-'), output_file))
    torch.save({
        'all_sentences': all_sentences,
        'all_corr': all_corr,
        'clean_texts': clean_texts,
        'labels': labels,
        'times': times
    }, output_file)

# Configure evaluation arguments directly in the notebook environment
eval_parser = argparse.ArgumentParser(description="Evaluate white-box attack.")

eval_parser.add_argument("--result_folder", default="result/", type=str)
eval_parser.add_argument("--adv_samples_folder", default="adv_samples/", type=str)
eval_parser.add_argument("--dump_path", default="", type=str)
eval_parser.add_argument("--data_folder", default="./data", type=str)
eval_parser.add_argument("--dataset", default="imdb", type=str)
eval_parser.add_argument("--mnli_option", default="matched", type=str)
eval_parser.add_argument("--target_model", default="textattack/bert-base-uncased-imdb", type=str)
eval_parser.add_argument("--surrogate_model", default="textattack/bert-base-uncased-imdb", type=str)
eval_parser.add_argument("--finetune", default=False, type=bool_flag)
eval_parser.add_argument("--start_index", default=0, type=int)
eval_parser.add_argument("--end_index", default=10, type=int)
eval_parser.add_argument("--num_samples", default=10, type=int)
eval_parser.add_argument("--num_iters", default=10, type=int)
eval_parser.add_argument("--batch_size", default=10, type=int)
eval_parser.add_argument("--attack_target", default="", type=str)
eval_parser.add_argument("--adv_loss", default="cw", type=str)
eval_parser.add_argument("--constraint", default="bertscore_idf", type=str)
eval_parser.add_argument("--lr", default=3e-1, type=float)
eval_parser.add_argument("--kappa", default=5, type=float)
eval_parser.add_argument("--embed_layer", default=-1, type=int)
eval_parser.add_argument("--lam_sim", default=1, type=float)
eval_parser.add_argument("--lam_perp", default=1, type=float)
eval_parser.add_argument("--print_every", default=10, type=int)
eval_parser.add_argument("--gumbel_samples", default=100, type=int)

eval_args = eval_parser.parse_args(args=[])
print_args(eval_args)
main_eval(eval_args)


