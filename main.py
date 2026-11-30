import argparse
import inspect
import os
import pickle
import random
import shutil
import sys
import time
from collections import OrderedDict
import traceback
from sklearn.metrics import confusion_matrix
import csv
import numpy as np
import glob

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from tensorboardX import SummaryWriter
from tqdm import tqdm

from torchlight import DictAction
from timm.scheduler.cosine_lr import CosineLRScheduler

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

contrast = True
head_only = False
print(f"contrast:{contrast}, head_only:{head_only}")


def init_seed(seed):
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def import_class(import_str):
    mod_str, _sep, class_str = import_str.rpartition('.')
    __import__(mod_str)
    try:
        return getattr(sys.modules[mod_str], class_str)
    except AttributeError:
        raise ImportError('Class %s cannot be found (%s)' % (class_str, traceback.format_exception(*sys.exc_info())))


def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Unsupported value encountered.')


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing

    def forward(self, x, target):
        confidence = 1. - self.smoothing
        logprobs = F.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


def get_parser():
    parser = argparse.ArgumentParser(
        description='Motion Matters: Motion-guided Modulation Network for Skeleton-based Micro-Action Recognition')
    parser.add_argument('--work-dir', default=None, help='the work folder for storing results')
    parser.add_argument('--model_saved_name', default='')

    parser.add_argument('--weights', default=None, help='the weights for network initialization')
    parser.add_argument('--config', default='./config/train/MA52_J.yaml', help='path to the configuration f_Lineare')

    parser.add_argument('--phase', default='train', help='must be train or test')
    parser.add_argument('--save-score', type=str2bool, default=False,
                        help='if ture, the classification score will be stored')

    parser.add_argument('--seed', type=int, default=1, help='random seed for pytorch')
    parser.add_argument('--log-interval', type=int, default=100, help='the interval for printing messages (#iteration)')
    parser.add_argument('--save-interval', type=int, default=1, help='the interval for storing models (#iteration)')
    parser.add_argument('--save-epoch', type=int, default=30, help='the start epoch to save model (#iteration)')
    parser.add_argument('--eval-interval', type=int, default=5, help='the interval for evaluating models (#iteration)')
    parser.add_argument('--print-log', type=str2bool, default=True, help='print logging or not')
    parser.add_argument('--show-topk', type=int, default=[1, 5], nargs='+', help='which Top K accuracy will be shown')

    parser.add_argument('--feeder', default=None, help='data loader will be used')
    parser.add_argument('--num-worker', type=int, help='the number of worker for data loader')
    parser.add_argument('--train-feeder-args', action=DictAction, default=dict(),
                        help='the arguments of data loader for training')
    parser.add_argument('--test-feeder-args', action=DictAction, default=dict(),
                        help='the arguments of data loader for test')

    parser.add_argument('--model', default=None, help='the model will be used')
    parser.add_argument('--model-args', action=DictAction, default=dict(), help='the arguments of model')
    parser.add_argument('--ignore-weights', type=str, default=[], nargs='+',
                        help='the name of weights which will be ignored in the initialization')

    parser.add_argument('--base-lr', type=float, default=0.01, help='initial learning rate')
    parser.add_argument('--min-lr', type=float, default=0.01, help='min learning rate')
    parser.add_argument('--warmup-lr', type=float, default=0.01, help='warmup learning rate')
    parser.add_argument('--warmup_prefix', type=bool, default=False)
    parser.add_argument('--warm_up_epoch', type=int, default=0)
    parser.add_argument('--grad-clip', type=bool, default=False)
    parser.add_argument('--grad-max', type=float, default=1.0)
    parser.add_argument('--device', type=int, default=0, nargs='+', help='the indexes of GPUs for training or testing')
    parser.add_argument('--optimizer', default='AdamW', help='type of optimizer')
    parser.add_argument('--lr-scheduler', default='cosine', help='type of learning rate scheduler')
    parser.add_argument('--nesterov', type=str2bool, default=False, help='use nesterov or not')
    parser.add_argument('--batch-size', type=int, default=256, help='training batch size')
    parser.add_argument('--test-batch-size', type=int, default=256, help='test batch size')
    parser.add_argument('--start-epoch', type=int, default=0, help='start training from which epoch')
    parser.add_argument('--num-epoch', type=int, default=80, help='stop training in which epoch')
    parser.add_argument('--weight-decay', type=float, default=0.0005, help='weight decay for optimizer')
    parser.add_argument('--lr-ratio', type=float, default=0.001, help='decay rate for learning rate')
    parser.add_argument('--lr-decay-rate', type=float, default=0.1, help='decay rate for learning rate')
    parser.add_argument('--loss-type', type=str, default='CE')

    parser.add_argument('--emb-start-epoch', type=int, default=30)
    parser.add_argument('--emb-warmup-epochs', type=int, default=10)

    # parser.add_argument('--emb-alpha-phrase', type=float, default=0.1)
    # parser.add_argument('--emb-alpha-verb', type=float, default=0.1)
    # parser.add_argument('--emb-alpha-noun', type=float, default=3.0)

    parser.add_argument('--emb-dist-tau', type=float, default=1.0)
    parser.add_argument('--emb-mse-weight', type=float, default=0.1)
    parser.add_argument('--emb-dis-weight', type=float, default=0.5)

    return parser

class Processor():
    def __init__(self, arg):
        self.arg = arg
        self.save_arg()

        if arg.phase == 'train':
            if not arg.train_feeder_args.get('debug', False):
                arg.model_saved_name = os.path.join(arg.work_dir, 'runs')
                if os.path.isdir(arg.model_saved_name):
                    print('log_dir: ', arg.model_saved_name, 'already exist')
                    answer = input('delete it? y/n:')
                    if answer == 'y':
                        shutil.rmtree(arg.model_saved_name)
                        print('Dir removed: ', arg.model_saved_name)
                        input('Refresh the website of tensorboard by pressing any keys')
                    else:
                        print('Dir not removed: ', arg.model_saved_name)
                self.train_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'train'), 'train')
                self.val_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'val'), 'val')
            else:
                self.train_writer = self.val_writer = SummaryWriter(os.path.join(arg.model_saved_name, 'test'), 'test')

        self.global_step = 0

        self.history_train_ce = []
        self.history_train_emb = []
        self.history_train_total = []
        self.history_train_acc = []

        self.history_test_top1 = []
        self.history_test_top5 = []

        self.load_model()
        self.load_data()

        # === label semantic vectors (fixed centers) ===
        # 1) 完整短语标签（例如 "shaking head"）—— 直接沿用你原来的 1214_new_mean_Vectors.npy
        emb_path_phrase = 'embed_label/phrase.npy'  # [num_classes, 300]
        label_emb_np_phrase = np.load(emb_path_phrase)
        self.label_emb_phrase = torch.from_numpy(label_emb_np_phrase).float().cuda(self.output_device)
        self.label_emb_phrase = F.normalize(self.label_emb_phrase, dim=1)   # [K, 300] fixed

        # 2）动词级（例如 "shake"）
        emb_path_verb = 'embed_label/verb.npy'  # [num_classes, 300]
        label_emb_np_verb = np.load(emb_path_verb)
        self.label_emb_verb = torch.from_numpy(label_emb_np_verb).float().cuda(self.output_device)
        self.label_emb_verb = F.normalize(self.label_emb_verb, dim=1)   # [K, 300] fixed

        # 2）名词 / 身体部位级（例如 "head"）
        emb_path_noun = 'embed_label/noun.npy'  # [num_classes, 300]
        label_emb_np_noun = np.load(emb_path_noun)
        self.label_emb_noun = torch.from_numpy(label_emb_np_noun).float().cuda(self.output_device)
        self.label_emb_noun = F.normalize(self.label_emb_noun, dim=1)   # [K, 300] fixed


        # ---- embedding loss hyper-params ----
        self.emb_start_epoch = int(getattr(self.arg, 'emb_start_epoch', 60))
        self.emb_warmup_epochs = int(getattr(self.arg, 'emb_warmup_epochs', 10))

        self.emb_loss_alpha_phrase = float(getattr(self.arg, 'emb_alpha_phrase', 1))  # 完整标签
        self.emb_loss_alpha_verb = float(getattr(self.arg, 'emb_alpha_verb', 0.5))      # 动词 0.1
        self.emb_loss_alpha_noun = float(getattr(self.arg, 'emb_alpha_noun', 0.5))      # 名词 3

        self.emb_dist_tau = float(getattr(self.arg, 'emb_dist_tau', 1.0))

        self.emb_mse_weight = float(getattr(self.arg, 'emb_mse_weight', 0.5))       # 距离项
        self.emb_dis_weight = float(getattr(self.arg, 'emb_dis_weight', 0.5))       # 方向项

        if self.arg.phase == 'train':
            self.load_optimizer()
            self.load_scheduler(len(self.data_loader['train']))

        self.lr = self.arg.base_lr
        self.best_acc = 0
        self.best_acc_epoch = 0
        self.model = self.model.cuda(self.output_device)

        if type(self.arg.device) is list and len(self.arg.device) > 1:
            self.model = nn.DataParallel(
                self.model,
                device_ids=self.arg.device,
                output_device=self.output_device)

    def load_data(self):
        Feeder = import_class(self.arg.feeder)
        self.data_loader = dict()
        if self.arg.phase == 'train':
            self.data_loader['train'] = torch.utils.data.DataLoader(
                dataset=Feeder(**self.arg.train_feeder_args),
                batch_size=self.arg.batch_size,
                shuffle=True,
                num_workers=self.arg.num_worker,
                drop_last=True,
                worker_init_fn=init_seed)
        self.data_loader['test'] = torch.utils.data.DataLoader(
            dataset=Feeder(**self.arg.test_feeder_args),
            batch_size=self.arg.test_batch_size,
            shuffle=False,
            num_workers=self.arg.num_worker,
            drop_last=False,
            worker_init_fn=init_seed)

    def load_model(self):
        output_device = self.arg.device[0] if type(self.arg.device) is list else self.arg.device
        self.output_device = output_device
        Model = import_class(self.arg.model)
        shutil.copy2(inspect.getfile(Model), self.arg.work_dir)
        print(Model)
        self.model = Model(**self.arg.model_args)
        if self.arg.loss_type == 'CE':
            self.loss = nn.CrossEntropyLoss().cuda(output_device)
        else:
            self.loss = LabelSmoothingCrossEntropy(smoothing=0.1).cuda(output_device)

        if self.arg.weights:
            self.print_log('Load weights from {}.'.format(self.arg.weights))
            if '.pkl' in self.arg.weights:
                with open(self.arg.weights, 'r') as f:
                    weights = pickle.load(f)
            else:
                weights = torch.load(self.arg.weights, weights_only=True)

            weights = OrderedDict([[k.split('module.')[-1], v.cuda(output_device)] for k, v in weights.items()])

            keys = list(weights.keys())
            for w in self.arg.ignore_weights:
                for key in keys:
                    if w in key:
                        if weights.pop(key, None) is not None:
                            self.print_log('Sucessfully Remove Weights: {}.'.format(key))
                        else:
                            self.print_log('Can Not Remove Weights: {}.'.format(key))
            try:
                self.model.load_state_dict(weights, strict=False)
                if head_only:
                    for param in self.model.parameters():
                        param.requires_grad = False
                    for param in self.model.head.parameters():
                        param.requires_grad = True
            except:
                state = self.model.state_dict()
                diff = list(set(state.keys()).difference(set(weights.keys())))
                print('Can not find these weights:')
                for d in diff:
                    print('  ' + d)
                state.update(weights)
                self.model.load_state_dict(state, strict=False)

    def load_optimizer(self):
        if self.arg.optimizer == 'SGD':
            self.optimizer = optim.SGD(
                self.model.parameters(),
                lr=self.arg.base_lr,
                momentum=0.9,
                nesterov=self.arg.nesterov,
                weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'Adam':
            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.arg.base_lr,
                weight_decay=self.arg.weight_decay)
        elif self.arg.optimizer == 'AdamW':
            self.optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.arg.base_lr,
                weight_decay=self.arg.weight_decay)
        else:
            raise ValueError()

        self.print_log('using warm up, epoch: {}'.format(self.arg.warm_up_epoch))

    def load_scheduler(self, n_iter_per_epoch):
        num_steps = int(self.arg.num_epoch * n_iter_per_epoch)
        warmup_steps = int(self.arg.warm_up_epoch * n_iter_per_epoch)

        self.lr_scheduler = None
        if self.arg.lr_scheduler == 'cosine':
            self.lr_scheduler = CosineLRScheduler(
                self.optimizer,
                t_initial=(num_steps - warmup_steps) if self.arg.warmup_prefix else num_steps,
                lr_min=self.arg.min_lr,
                warmup_lr_init=self.arg.warmup_lr,
                warmup_t=warmup_steps,
                cycle_limit=2,
                t_in_epochs=False,
                warmup_prefix=self.arg.warmup_prefix,
            )
        else:
            raise ValueError()

    def save_arg(self):
        arg_dict = vars(self.arg)
        if not os.path.exists(self.arg.work_dir):
            os.makedirs(self.arg.work_dir)
        with open('{}/config.yaml'.format(self.arg.work_dir), 'w') as f:
            f.write(f"# command line: {' '.join(sys.argv)}\n\n")
            yaml.dump(arg_dict, f)

    def print_log(self, str, print_time=True):
        if print_time:
            localtime = time.asctime(time.localtime(time.time()))
            str = "[ " + localtime + ' ] ' + str
        print(str)
        if self.arg.print_log:
            with open('{}/log.txt'.format(self.arg.work_dir), 'a') as f:
                print(str, file=f)

    def record_time(self):
        self.cur_time = time.time()
        return self.cur_time

    def split_time(self):
        split_time = time.time() - self.cur_time
        self.record_time()
        return split_time

    @torch.no_grad()
    def _emb_ramp(self, epoch_1based: int) -> float:
        """Linear warm-up for embedding loss."""
        if epoch_1based < self.emb_start_epoch:
            return 0.0
        if self.emb_warmup_epochs <= 0:
            return 1.0
        # start at emb_start_epoch, reach 1.0 after emb_warmup_epochs
        t = epoch_1based - self.emb_start_epoch + 1
        return float(min(1.0, max(0.0, t / float(self.emb_warmup_epochs))))

    def _embedding_loss_intra_odl(self, emb_score: torch.Tensor, label: torch.Tensor):
        """
        Paper-style Intra loss:
          L_Com = mean ||z - c_y||^2
          L_Dis = mean sum_{j!=y} v_ij * (1 - cos(c_y - z, c_j - z))
          v_ij = softmax_j( -||z - c_j|| / tau ) over negatives

        Here centers c_j are fixed semantic vectors self.label_emb.
        """
        eps = 1e-6

        # z_i (normalize to match normalized centers)
        z = F.normalize(emb_score, dim=1)  # [B,D]

        #################完整短语级损失####################
        # -------- L_Com --------
        c_pos_phrase = self.label_emb_phrase[label]      # [B,D]
        loss_com_phrase = ((z - c_pos_phrase).pow(2).sum(dim=1)).mean()

        # -------- L_Dis --------
        dist_phrase = torch.cdist(z, self.label_emb_phrase, p=2)  # [B,K]
        logits_phrase = -dist_phrase / max(self.emb_dist_tau, eps)  # [B,K]
        logits_phrase.scatter_(1, label.view(-1, 1), -1e9)   # exclude positive
        v_phrase = F.softmax(logits_phrase, dim=1)                  # [B,K], sum over negatives = 1

        v_pos_phrase = F.normalize(c_pos_phrase - z, dim=1)  # [B,D]
        v_all_phrase = F.normalize(self.label_emb_phrase.unsqueeze(0) - z.unsqueeze(1), dim=2)  # [B,K,D]

        cos_dir_phrase = (v_all_phrase * v_pos_phrase.unsqueeze(1)).sum(dim=2)  # [B,K]
        loss_dis_phrase = (v_phrase * (1.0 - cos_dir_phrase)).sum(dim=1).mean()

        loss_emb_phrase = self.emb_mse_weight * loss_com_phrase + self.emb_dis_weight * loss_dis_phrase


        #################动词级损失####################
        # -------- L_Com --------
        c_pos_verb = self.label_emb_verb[label]      # [B,D]
        loss_com_verb = ((z - c_pos_verb).pow(2).sum(dim=1)).mean()

        # -------- L_Dis --------
        dist_verb = torch.cdist(z, self.label_emb_verb, p=2)  # [B,K]
        logits_verb = -dist_verb / max(self.emb_dist_tau, eps)  # [B,K]
        logits_verb.scatter_(1, label.view(-1, 1), -1e9)   # exclude positive
        v_verb = F.softmax(logits_verb, dim=1)                  # [B,K], sum over negatives = 1

        v_pos_verb = F.normalize(c_pos_verb - z, dim=1)  # [B,D]
        v_all_verb = F.normalize(self.label_emb_verb.unsqueeze(0) - z.unsqueeze(1), dim=2)  # [B,K,D]

        cos_dir_verb = (v_all_verb * v_pos_verb.unsqueeze(1)).sum(dim=2)  # [B,K]
        loss_dis_verb = (v_verb * (1.0 - cos_dir_verb)).sum(dim=1).mean()

        loss_emb_verb = self.emb_mse_weight * loss_com_verb + self.emb_dis_weight * loss_dis_verb


        #################名词级损失####################
        # -------- L_Com --------
        c_pos_noun = self.label_emb_noun[label]      # [B,D]
        loss_com_noun = ((z - c_pos_noun).pow(2).sum(dim=1)).mean()

        # -------- L_Dis --------
        dist_noun = torch.cdist(z, self.label_emb_noun, p=2)  # [B,K]
        logits_noun = -dist_noun / max(self.emb_dist_tau, eps)  # [B,K]
        logits_noun.scatter_(1, label.view(-1, 1), -1e9)   # exclude positive
        v_noun = F.softmax(logits_noun, dim=1)                  # [B,K], sum over negatives = 1

        v_pos_noun = F.normalize(c_pos_noun - z, dim=1)  # [B,D]
        v_all_noun = F.normalize(self.label_emb_noun.unsqueeze(0) - z.unsqueeze(1), dim=2)  # [B,K,D]

        cos_dir_noun = (v_all_noun * v_pos_noun.unsqueeze(1)).sum(dim=2)  # [B,K]
        loss_dis_noun = (v_noun * (1.0 - cos_dir_noun)).sum(dim=1).mean()

        loss_emb_noun = self.emb_mse_weight * loss_com_noun + self.emb_dis_weight * loss_dis_noun


        return loss_emb_phrase, loss_emb_verb, loss_emb_noun

    def train(self, epoch, save_model=False):
        self.model.train()
        self.print_log('Training epoch: {}'.format(epoch + 1))
        loader = self.data_loader['train']

        loss_value = []
        ce_loss_value = []

        # 记录“加权后的”embedding loss（与最终 total loss 中的 emb 部分一致）
        emb_loss_value = []
        emb_phrase_w_value, emb_verb_w_value, emb_noun_w_value = [], [], []

        # 也可选记录“未加权但已 ramp 后”的三路 emb（便于观察量级）
        emb_phrase_value, emb_verb_value, emb_noun_value = [], [], []

        acc_value = []

        self.train_writer.add_scalar('epoch', epoch, self.global_step)
        self.record_time()
        timer = dict(dataloader=0.001, model=0.001, statistics=0.001)
        process = tqdm(loader, ncols=100)

        for batch_idx, (data, index_t, label, index) in enumerate(process):
            self.lr_scheduler.step_update(self.global_step)
            self.global_step += 1

            with torch.no_grad():
                data = data.float().cuda(self.output_device)
                index_t = index_t.float().cuda(self.output_device)
                label = label.long().cuda(self.output_device)
            timer['dataloader'] += self.split_time()

            cls_score, emb_score = self.model(data, index_t, return_embed=True)

            ce_loss = self.loss(cls_score, label)

            # ----- embedding losses (phrase/verb/noun) with ramp -----
            ramp = self._emb_ramp(epoch + 1)
            zero = torch.zeros((), device=cls_score.device)

            if ramp > 0:
                emb_loss_raw_phrase, emb_loss_raw_verb, emb_loss_raw_noun = self._embedding_loss_intra_odl(emb_score,label)
                emb_loss_phrase = ramp * emb_loss_raw_phrase
                emb_loss_verb = ramp * emb_loss_raw_verb
                emb_loss_noun = ramp * emb_loss_raw_noun
            else:
                emb_loss_raw_phrase = emb_loss_raw_verb = emb_loss_raw_noun = zero
                emb_loss_phrase = emb_loss_verb = emb_loss_noun = zero

            # alpha-weighted contributions (exactly what enters total loss)
            emb_phrase_w = self.emb_loss_alpha_phrase * emb_loss_phrase
            emb_verb_w = self.emb_loss_alpha_verb * emb_loss_verb
            emb_noun_w = self.emb_loss_alpha_noun * emb_loss_noun
            emb_loss_total = emb_phrase_w + emb_verb_w + emb_noun_w

            loss = ce_loss + emb_loss_total

            self.optimizer.zero_grad()
            loss.backward()
            if self.arg.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.arg.grad_max)
            self.optimizer.step()

            # ----- stats -----
            loss_value.append(loss.item())
            ce_loss_value.append(ce_loss.item())

            emb_loss_value.append(emb_loss_total.item())
            emb_phrase_w_value.append(emb_phrase_w.item())
            emb_verb_w_value.append(emb_verb_w.item())
            emb_noun_w_value.append(emb_noun_w.item())

            emb_phrase_value.append(emb_loss_phrase.item())
            emb_verb_value.append(emb_loss_verb.item())
            emb_noun_value.append(emb_loss_noun.item())

            timer['model'] += self.split_time()

            _, predict_label = torch.max(cls_score.data, 1)
            acc = torch.mean((predict_label == label.data).float())
            acc_value.append(acc.item())

            # ----- tensorboard -----
            self.train_writer.add_scalar('acc', acc.item(), self.global_step)
            self.train_writer.add_scalar('loss_total', loss.item(), self.global_step)
            self.train_writer.add_scalar('loss_ce', ce_loss.item(), self.global_step)

            # embedding (consistent naming)
            self.train_writer.add_scalar('loss_emb_total', emb_loss_total.item(), self.global_step)
            self.train_writer.add_scalar('loss_emb_phrase', emb_loss_phrase.item(), self.global_step)
            self.train_writer.add_scalar('loss_emb_verb', emb_loss_verb.item(), self.global_step)
            self.train_writer.add_scalar('loss_emb_noun', emb_loss_noun.item(), self.global_step)

            # optional: weighted breakdown + raw (before ramp)
            self.train_writer.add_scalar('loss_emb_phrase_w', emb_phrase_w.item(), self.global_step)
            self.train_writer.add_scalar('loss_emb_verb_w', emb_verb_w.item(), self.global_step)
            self.train_writer.add_scalar('loss_emb_noun_w', emb_noun_w.item(), self.global_step)
            self.train_writer.add_scalar('loss_emb_phrase_raw', emb_loss_raw_phrase.item(), self.global_step)
            self.train_writer.add_scalar('loss_emb_verb_raw', emb_loss_raw_verb.item(), self.global_step)
            self.train_writer.add_scalar('loss_emb_noun_raw', emb_loss_raw_noun.item(), self.global_step)

            self.train_writer.add_scalar('emb_ramp', ramp, self.global_step)

            self.lr = self.optimizer.param_groups[0]['lr']
            self.train_writer.add_scalar('lr', self.lr, self.global_step)
            timer['statistics'] += self.split_time()

            if (batch_idx + 1) % self.arg.log_interval == 0:
                self.print_log(
                    f'Epoch [{epoch + 1}] Batch [{batch_idx + 1}/{len(loader)}] '
                    f'CE: {ce_loss.item():.4f}  '
                    f'EMB(w): {emb_loss_total.item():.4f} '
                    f'(P:{emb_phrase_w.item():.4f}, V:{emb_verb_w.item():.4f}, N:{emb_noun_w.item():.4f}, ramp:{ramp:.2f})  '
                    f'Total: {loss.item():.4f}  Acc: {acc.item():.4f}',
                    print_time=False
                )

        proportion = {k: '{:02d}%'.format(int(round(v * 100 / sum(timer.values())))) for k, v in timer.items()}

        self.print_log('\tMean CE loss: {:.4f}.'.format(np.mean(ce_loss_value)))
        self.print_log('\tMean EMB(w) loss: {:.4f}.'.format(np.mean(emb_loss_value)))
        self.print_log('\t  Mean EMB(w)-P/V/N: {:.4f} / {:.4f} / {:.4f}.'.format(
            np.mean(emb_phrase_w_value), np.mean(emb_verb_w_value), np.mean(emb_noun_w_value)
        ))
        self.print_log('\tMean TOTAL loss: {:.4f}.'.format(np.mean(loss_value)))
        self.print_log('\tMean training acc: {:.2f}%.'.format(np.mean(acc_value) * 100))
        self.print_log('\tLearning Rate: {:.8f}'.format(self.lr))
        self.print_log('\tTime consumption: [Data]{dataloader}, [Network]{model}'.format(**proportion))

        self.history_train_ce.append(float(np.mean(ce_loss_value)) if len(ce_loss_value) else 0.0)
        self.history_train_emb.append(float(np.mean(emb_loss_value)) if len(emb_loss_value) else 0.0)  # 注意：这里是 EMB(w)
        self.history_train_total.append(float(np.mean(loss_value)) if len(loss_value) else 0.0)
        self.history_train_acc.append(float(np.mean(acc_value)) if len(acc_value) else 0.0)

        if save_model:
            state_dict = self.model.state_dict()
            weights = OrderedDict([[k.split('module.')[-1], v.cpu()] for k, v in state_dict.items()])
            save_path = self.arg.model_saved_name + '-' + str(epoch + 1) + '-' + str(int(self.global_step)) + '.pt'
            torch.save(weights, save_path)
            self.print_log(f"\tSaved model checkpoint to {save_path}")

    def eval(self, epoch, save_score=False, loader_name=['train'], wrong_file=None, result_file=None):
        if wrong_file is not None:
            f_w = open(wrong_file, 'w')
        if result_file is not None:
            f_r = open(result_file, 'w')
        self.model.eval()
        self.print_log('Eval epoch: {}'.format(epoch + 1))
        for ln in loader_name:
            loss_value = []
            score_frag = []
            label_list = []
            pred_list = []
            process = tqdm(self.data_loader[ln], ncols=100)
            for batch_idx, (data, index_t, label, index) in enumerate(process):
                label_list.append(label)
                with torch.no_grad():
                    data = data.float().cuda(self.output_device)
                    index_t = index_t.float().cuda(self.output_device)
                    label = label.long().cuda(self.output_device)
                    output = self.model(data, index_t)

                    loss = self.loss(output, label)
                    loss_value.append(loss.data.item())

                    score_frag.append(output.data.cpu().numpy())

                    _, predict_label = torch.max(output.data, 1)
                    pred_list.append(predict_label.data.cpu().numpy())

                if wrong_file is not None or result_file is not None:
                    predict = list(predict_label.cpu().numpy())
                    true = list(label.data.cpu().numpy())
                    for i, x in enumerate(predict):
                        if result_file is not None:
                            f_r.write(str(x) + ',' + str(true[i]) + '\n')
                        if x != true[i] and wrong_file is not None:
                            f_w.write(str(index[i]) + ',' + str(x) + ',' + str(true[i]) + '\n')

            score = np.concatenate(score_frag)
            loss = np.mean(loss_value)
            self.data_loader[ln].dataset.sample_name = np.arange(len(score))
            accuracy = self.data_loader[ln].dataset.top_k(score, 1)
            if accuracy > self.best_acc:
                self.best_acc = accuracy
                self.best_acc_epoch = epoch + 1

            print('Accuracy: ', accuracy, ' model: ', self.arg.model_saved_name)
            if self.arg.phase == 'train':
                self.val_writer.add_scalar('loss', loss, self.global_step)
                self.val_writer.add_scalar('acc', accuracy, self.global_step)

            score_dict = dict(zip(self.data_loader[ln].dataset.sample_name, score))
            self.print_log('\tMean {} loss_fine of {} batches: {}.'.format(
                ln, len(self.data_loader[ln]), np.mean(loss_value)))
            for k in self.arg.show_topk:
                self.print_log('\tTop{}_fine: {:.2f}%'.format(k, 100 * self.data_loader[ln].dataset.top_k(score, k)))

            if ln == 'test' and epoch >= 0:
                top1 = self.data_loader[ln].dataset.top_k(score, 1)
                self.history_test_top1.append(float(top1))
                if 5 in self.arg.show_topk:
                    top5 = self.data_loader[ln].dataset.top_k(score, 5)
                    self.history_test_top5.append(float(top5))

            if save_score:
                with open('{}/epoch{}_{}_score.pkl'.format(self.arg.work_dir, epoch + 1, ln), 'wb') as f:
                    pickle.dump(score_dict, f)

            label_list = np.concatenate(label_list)
            pred_list = np.concatenate(pred_list)
            confusion = confusion_matrix(label_list, pred_list)
            list_diag = np.diag(confusion)
            list_raw_sum = np.sum(confusion, axis=1)
            epsilon = 1e-8
            each_acc = list_diag / (list_raw_sum + epsilon)
            with open('{}/epoch{}_{}_each_class_acc.csv'.format(self.arg.work_dir, epoch + 1, ln), 'w') as f:
                writer = csv.writer(f)
                writer.writerow(each_acc)
                writer.writerows(confusion)

    def start(self):
        if self.arg.phase == 'train':
            self.print_log('Parameters:\n{}\n'.format(str(vars(self.arg))))
            # 更安全：global_step 必须是 int
            self.global_step = int(self.arg.start_epoch * len(self.data_loader['train']))

            def count_parameters(model):
                return sum(p.numel() for p in model.parameters() if p.requires_grad)

            self.print_log(f'# Parameters: {count_parameters(self.model)}')

            self.eval(-1, save_score=True, loader_name=['test'])
            for epoch in range(self.arg.start_epoch, self.arg.num_epoch):
                self.train(epoch, save_model=True)
                self.eval(epoch, save_score=True, loader_name=['test'])

            weights_path = glob.glob(os.path.join(self.arg.work_dir, 'runs-' + str(self.best_acc_epoch) + '*'))[0]
            weights = torch.load(weights_path, weights_only=True)
            if type(self.arg.device) is list and len(self.arg.device) > 1:
                weights = OrderedDict([['module.' + k, v.cuda(self.output_device)] for k, v in weights.items()])
            self.model.load_state_dict(weights)

            wf = weights_path.replace('.pt', '_wrong.txt')
            rf = weights_path.replace('.pt', '_right.txt')
            self.arg.print_log = False
            self.eval(epoch=0, save_score=True, loader_name=['test'], wrong_file=wf, result_file=rf)
            self.arg.print_log = True

            num_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.print_log(f'Best accuracy: {self.best_acc}')
            self.print_log(f'Epoch number: {self.best_acc_epoch}')
            self.print_log(f'Model name: {self.arg.work_dir}')
            self.print_log(f'Model total number of params: {num_params}')
            self.print_log(f'Weight decay: {self.arg.weight_decay}')
            self.print_log(f'Base LR: {self.arg.base_lr}')
            self.print_log(f'Batch Size: {self.arg.batch_size}')
            self.print_log(f'Test Batch Size: {self.arg.test_batch_size}')
            self.print_log(f'seed: {self.arg.seed}')

            self.plot_curves()

        elif self.arg.phase == 'test':
            wf = self.arg.weights.replace('.pt', '_wrong.txt')
            rf = self.arg.weights.replace('.pt', '_right.txt')

            if self.arg.weights is None:
                raise ValueError('Please appoint --weights.')
            self.arg.print_log = False
            self.print_log('Model:   {}.'.format(self.arg.model))
            self.print_log('Weights: {}.'.format(self.arg.weights))
            self.eval(epoch=0, save_score=self.arg.save_score, loader_name=['test'], wrong_file=wf, result_file=rf)
            self.print_log('Done.\n')

    def plot_curves(self):
        if not HAS_MATPLOTLIB:
            self.print_log('matplotlib 未安装，跳过曲线绘制。')
            return

        epochs = list(range(1, len(self.history_train_ce) + 1))

        plt.figure()
        plt.plot(epochs, self.history_train_ce, label='Train CE loss')
        plt.plot(epochs, self.history_train_emb, label='Train EMB loss')
        plt.plot(epochs, self.history_train_total, label='Train TOTAL loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training Loss Curves')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        loss_path = os.path.join(self.arg.work_dir, 'loss_curves.png')
        plt.savefig(loss_path)
        plt.close()
        self.print_log(f'Saved loss curves to {loss_path}')

        plt.figure()
        train_acc_percent = [a * 100.0 for a in self.history_train_acc]
        plt.plot(epochs, train_acc_percent, label='Train Acc (%)')

        if len(self.history_test_top1) > 0:
            min_len = min(len(epochs), len(self.history_test_top1))
            test_top1_percent = [a * 100.0 for a in self.history_test_top1[:min_len]]
            plt.plot(epochs[:min_len], test_top1_percent, label='Test Top1_fine (%)')

        if len(self.history_test_top5) > 0:
            min_len = min(len(epochs), len(self.history_test_top5))
            test_top5_percent = [a * 100.0 for a in self.history_test_top5[:min_len]]
            plt.plot(epochs[:min_len], test_top5_percent, label='Test Top5_fine (%)')

        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.title('Accuracy Curves')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        acc_path = os.path.join(self.arg.work_dir, 'acc_curves.png')
        plt.savefig(acc_path)
        plt.close()
        self.print_log(f'Saved accuracy curves to {acc_path}')


if __name__ == '__main__':
    parser = get_parser()

    p = parser.parse_args()
    if p.config is not None:
        with open(p.config, 'r') as f:
            default_arg = yaml.safe_load(f)
        key = vars(p).keys()
        for k in default_arg.keys():
            if k not in key:
                print('WRONG ARG: {}'.format(k))
                assert (k in key)
        parser.set_defaults(**default_arg)

    arg = parser.parse_args()
    init_seed(arg.seed)
    processor = Processor(arg)
    processor.start()

