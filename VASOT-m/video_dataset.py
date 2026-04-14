import os
import os.path as path

import numpy as np
import torch
from torch.utils.data import Dataset


def parse_action_name(fname, dataset):
    if dataset == 'gtea':
        return fname.split('_')[-1]
    if dataset == '50Salads':
        return 'salad'
    raise ValueError(f'{dataset} is not a valid dataset!')


class VideoDataset(Dataset):
    def __init__(self, root_dir: str, dataset, n_frames, standardise=True, split: str = None, random=True,
                 n_videos=None, action_class=['all']):
        self.root_dir = root_dir
        self.dataset = dataset
        self.data_dir = path.join(root_dir, self.dataset)

        # chỉ giữ file hợp lệ
        self.video_fnames = sorted([
            fname for fname in os.listdir(path.join(self.data_dir, 'groundTruth'))
            if ('_' in fname or '-' in fname)
        ])

        # lọc theo action class
        if action_class != ['all']:
            if isinstance(action_class, list):
                self.video_fnames = [
                    fname for fname in self.video_fnames
                    if parse_action_name(fname, dataset) in action_class
                ]
            else:
                self.video_fnames = [
                    fname for fname in self.video_fnames
                    if parse_action_name(fname, dataset) == action_class
                ]

        # chọn subset video
        if n_videos is not None:
            step = max(1, len(self.video_fnames) // n_videos)
            self.video_fnames = self.video_fnames[::step]

        # load mapping
        def prep(x):
            i, nm = x.rstrip().split(' ')
            return nm, int(i)

        mapping_file = path.join(self.data_dir, 'mapping.txt')
        action_mapping = list(map(prep, open(mapping_file)))
        self.action_mapping = dict(action_mapping)

        self.n_subactions = len(set(self.action_mapping.keys()))
        self.n_frames = n_frames
        self.standardise = standardise
        self.random = random

    def __len__(self):
        return len(self.video_fnames)

    def __getitem__(self, idx):
        video_fname_X = self.video_fnames[idx]

        other_idx = (idx + np.random.randint(1, len(self.video_fnames))) % len(self.video_fnames)
        video_fname_Y = self.video_fnames[other_idx]

        data_X = self._load_video_data(video_fname_X)
        data_Y = self._load_video_data(video_fname_Y)

        return data_X, data_Y

    def _load_video_data(self, video_fname):
        gt = [line.rstrip() for line in open(
            path.join(self.data_dir, 'groundTruth', video_fname)
        )]

        inds, mask = self._partition_and_sample(self.n_frames, len(gt))

        gt = torch.tensor(
            [self.action_mapping[gt[ind]] for ind in inds]
        ).long()

        base_name = os.path.splitext(video_fname)[0]
        feat_fname = path.join(self.data_dir, 'features', base_name)

        if os.path.exists(feat_fname + '.npy'):
            features = np.load(feat_fname + '.npy')[inds, :]
        elif os.path.exists(feat_fname + '.txt'):
            features = np.loadtxt(feat_fname + '.txt')[inds, :]
        else:
            raise FileNotFoundError(f"Feature file not found for {video_fname}")

        if self.standardise:
            zmask = np.sum(features, axis=1) != 0

            z = features[zmask] - np.mean(features[zmask], axis=0)
            z = z / (np.std(features[zmask], axis=0) + 1e-8)

            features_norm = np.zeros_like(features)
            features_norm[zmask] = z

            features = np.nan_to_num(features_norm)
            features /= np.sqrt(features.shape[1])

        features = torch.from_numpy(features).float()

        return features, mask, gt, video_fname, gt.unique().shape[0]

    def _partition_and_sample(self, n_samples, n_frames):
        if n_samples is None:
            indices = np.arange(n_frames)
            mask = np.ones(n_frames, dtype=bool)

        elif n_samples < n_frames:
            if self.random:
                boundaries = np.linspace(0, n_frames - 1, n_samples + 1).astype(int)
                indices = np.random.randint(boundaries[:-1], boundaries[1:])
            else:
                indices = np.linspace(0, n_frames - 1, n_samples).astype(int)

            mask = np.ones(n_samples, dtype=bool)

        else:
            indices = np.concatenate([
                np.arange(n_frames),
                np.full(n_samples - n_frames, n_frames - 1)
            ])

            mask = np.concatenate([
                np.ones(n_frames, dtype=bool),
                np.zeros(n_samples - n_frames, dtype=bool)
            ])

        return indices, mask