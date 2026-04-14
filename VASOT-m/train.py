import argparse
from statistics import mean
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pytorch_lightning as pl
import os

import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform

from video_dataset import VideoDataset
import alignment_ot
import segmentation_ot
from utils import *
from metrics import ClusteringMetrics, indep_eval_metrics

num_eps = 1e-11


class VideoSSL(pl.LightningModule):
    def __init__(self, lr=1e-4, weight_decay=1e-4, layer_sizes=[64, 128, 40], n_clusters=20, alpha_train=0.3, alpha_eval=0.3,
                 n_ot_train=[50, 1], n_ot_eval=[50, 1], step_size=None, train_eps=0.06, eval_eps=0.01, ub_frames=False, ub_actions=False,
                 lambda_frames_train=0.05, lambda_actions_train=0.05, lambda_frames_eval=0.05, lambda_actions_eval=0.01,
                 temp=0.1, radius_gw=0.04, learn_clusters=True, n_frames=256, rho=0.1, beta=1, exclude_cls=None, visualize=False, activity=None):
        super().__init__()
        self.lr = lr
        self.weight_decay = weight_decay
        self.n_clusters = n_clusters
        self.learn_clusters = learn_clusters
        self.layer_sizes = layer_sizes
        self.exclude_cls = exclude_cls
        self.visualize = visualize

        self.alpha_train = alpha_train
        self.alpha_eval = alpha_eval
        self.n_ot_train = n_ot_train
        self.n_ot_eval = n_ot_eval
        self.step_size = step_size
        self.train_eps = train_eps
        self.eval_eps = eval_eps
        self.radius_gw = radius_gw
        self.ub_frames = ub_frames
        self.ub_actions = ub_actions
        self.lambda_frames_train = lambda_frames_train
        self.lambda_actions_train = lambda_actions_train
        self.lambda_frames_eval = lambda_frames_eval
        self.lambda_actions_eval = lambda_actions_eval

        self.temp = temp
        self.n_frames = n_frames
        self.rho = rho
        self.beta = beta

        layers = [nn.Sequential(nn.Linear(sz, sz1), nn.ReLU()) for sz, sz1 in zip(layer_sizes[:-2], layer_sizes[1:-1])]
        layers += [nn.Linear(layer_sizes[-2], layer_sizes[-1])]
        self.mlp = nn.Sequential(*layers)

        d = self.layer_sizes[-1]
        self.clusters = nn.parameter.Parameter(
            data=F.normalize(torch.randn(self.n_clusters, d), dim=-1),
            requires_grad=learn_clusters
        )

        self.activity = activity

        self.mof = ClusteringMetrics(metric='mof')
        self.f1 = ClusteringMetrics(metric='f1')
        self.miou = ClusteringMetrics(metric='miou')
        self.save_hyperparameters()
        self.test_cache = []

    def training_step(self, batch, batch_idx):
        features_raw_X, mask_X, gt_X, fname_X, n_subactions_X = batch[0]
        features_raw_Y, mask_Y, gt_Y, fname_Y, n_subactions_Y = batch[1]

        D = self.layer_sizes[-1]

        B_X, T_X, _ = features_raw_X.shape
        features_X = F.normalize(
            self.mlp(features_raw_X.reshape(-1, features_raw_X.shape[-1])).reshape(B_X, T_X, D),
            dim=-1
        )

        B_Y, T_Y, _ = features_raw_Y.shape
        features_Y = F.normalize(
            self.mlp(features_raw_Y.reshape(-1, features_raw_Y.shape[-1])).reshape(B_Y, T_Y, D),
            dim=-1
        )

        with torch.no_grad():
            self.clusters.data = F.normalize(self.clusters.data, dim=-1)

        codes_segmentation_X = torch.exp(features_X @ self.clusters.T[None, ...] / self.temp)
        codes_segmentation_X = codes_segmentation_X / codes_segmentation_X.sum(dim=-1, keepdim=True)

        with torch.no_grad():
            temp_prior_segmentation_X = segmentation_ot.temporal_prior(T_X, self.n_clusters, self.rho, features_X.device)
            cost_matrix_segmentation_X = 1. - features_X @ self.clusters.T.unsqueeze(0)
            cost_matrix_segmentation_X += temp_prior_segmentation_X

            opt_codes_segmentation_X, _ = segmentation_ot.segment_ot(
                cost_matrix_segmentation_X, mask_X,
                eps=self.train_eps, alpha=self.alpha_train,
                radius=self.radius_gw,
                ub_frames=False, ub_actions=True,
                lambda_frames=self.lambda_frames_train,
                lambda_actions=self.lambda_actions_train,
                n_iters=self.n_ot_train,
                step_size=self.step_size
            )

        loss_ce_segmentation_X = -(
            (opt_codes_segmentation_X * torch.log(codes_segmentation_X + num_eps)) * mask_X[..., None]
        ).sum(dim=2).mean()
        self.log('train_loss_segmentation_X', loss_ce_segmentation_X)

        codes_segmentation_Y = torch.exp(features_Y @ self.clusters.T[None, ...] / self.temp)
        codes_segmentation_Y = codes_segmentation_Y / codes_segmentation_Y.sum(dim=-1, keepdim=True)

        with torch.no_grad():
            temp_prior_segmentation_Y = segmentation_ot.temporal_prior(T_Y, self.n_clusters, self.rho, features_Y.device)
            cost_matrix_segmentation_Y = 1. - features_Y @ self.clusters.T.unsqueeze(0)
            cost_matrix_segmentation_Y += temp_prior_segmentation_Y

            opt_codes_segmentation_Y, _ = segmentation_ot.segment_ot(
                cost_matrix_segmentation_Y, mask_Y,
                eps=self.train_eps, alpha=self.alpha_train,
                radius=self.radius_gw,
                ub_frames=False, ub_actions=True,
                lambda_frames=self.lambda_frames_train,
                lambda_actions=self.lambda_actions_train,
                n_iters=self.n_ot_train,
                step_size=self.step_size
            )

        loss_ce_segmentation_Y = -(
            (opt_codes_segmentation_Y * torch.log(codes_segmentation_Y + num_eps)) * mask_Y[..., None]
        ).sum(dim=2).mean()
        self.log('train_loss_segmentation_Y', loss_ce_segmentation_Y)

        loss_ce_segmentation = loss_ce_segmentation_X + loss_ce_segmentation_Y

        codes = torch.exp(features_X @ features_Y.transpose(1, 2) / self.temp)
        codes = codes / codes.sum(dim=-1, keepdim=True)

        with torch.no_grad():
            temp_prior = alignment_ot.temporal_prior(T_X, T_Y, self.rho, features_X.device)
            cost_matrix = 1. - features_X @ features_Y.transpose(1, 2)
            cost_matrix += temp_prior

            B, N, K = cost_matrix.shape
            dev = cost_matrix.device
            top_row = torch.ones(B, 1, K).to(dev) * 0.5
            cost_matrix = torch.cat((top_row, cost_matrix), dim=1)
            left_column = torch.ones(B, N + 1, 1).to(dev) * 0.5
            cost_matrix = torch.cat((cost_matrix, left_column), dim=2)

            opt_codes, _ = alignment_ot.align_ot(
                cost_matrix=cost_matrix,
                mask_X=mask_X,
                mask_Y=mask_Y,
                eps=self.train_eps,
                alpha=self.alpha_train,
                radius=self.radius_gw,
                ub_frames=self.ub_frames,
                ub_actions=self.ub_actions,
                lambda_frames=self.lambda_frames_train,
                lambda_actions=self.lambda_actions_train,
                n_iters=self.n_ot_train,
                step_size=self.step_size
            )

        loss_ce_alignment = -(
            (opt_codes * torch.log(codes + num_eps)) *
            mask_X.unsqueeze(2) * mask_Y.unsqueeze(1)
        ).sum(dim=2).mean()
        self.log('train_loss_alignment', loss_ce_alignment)

        total_loss_ce = loss_ce_segmentation + (self.beta * loss_ce_alignment)
        self.log('train_loss', total_loss_ce)

        return total_loss_ce

    def validation_step(self, batch, batch_idx):
        features_raw_X, mask_X, gt_X, fname_X, n_subactions_X = batch[0]
        features_raw_Y, mask_Y, gt_Y, fname_Y, n_subactions_Y = batch[1]

        D = self.layer_sizes[-1]

        B_X, T_X, _ = features_raw_X.shape
        features_X = F.normalize(
            self.mlp(features_raw_X.reshape(-1, features_raw_X.shape[-1])).reshape(B_X, T_X, D),
            dim=-1
        )

        B_Y, T_Y, _ = features_raw_Y.shape
        features_Y = F.normalize(
            self.mlp(features_raw_Y.reshape(-1, features_raw_Y.shape[-1])).reshape(B_Y, T_Y, D),
            dim=-1
        )

        temp_prior_segmentation_X = segmentation_ot.temporal_prior(T_X, self.n_clusters, self.rho, features_X.device)
        cost_matrix_segmentation_X = 1. - features_X @ self.clusters.T.unsqueeze(0)
        cost_matrix_segmentation_X += temp_prior_segmentation_X

        segmentation_X, _ = segmentation_ot.segment_ot(
            cost_matrix_segmentation_X, mask_X,
            eps=self.train_eps, alpha=self.alpha_train,
            radius=self.radius_gw,
            ub_frames=False, ub_actions=True,
            lambda_frames=self.lambda_frames_train,
            lambda_actions=self.lambda_actions_train,
            n_iters=self.n_ot_train,
            step_size=self.step_size
        )

        temp_prior_segmentation_Y = segmentation_ot.temporal_prior(T_Y, self.n_clusters, self.rho, features_Y.device)
        cost_matrix_segmentation_Y = 1. - features_Y @ self.clusters.T.unsqueeze(0)
        cost_matrix_segmentation_Y += temp_prior_segmentation_Y

        segmentation_Y, _ = segmentation_ot.segment_ot(
            cost_matrix_segmentation_Y, mask_Y,
            eps=self.train_eps, alpha=self.alpha_train,
            radius=self.radius_gw,
            ub_frames=False, ub_actions=True,
            lambda_frames=self.lambda_frames_train,
            lambda_actions=self.lambda_actions_train,
            n_iters=self.n_ot_train,
            step_size=self.step_size
        )

        segments_X = segmentation_X.argmax(dim=2)
        self.mof.update(segments_X, gt_X, mask_X)
        self.f1.update(segments_X, gt_X, mask_X)
        self.miou.update(segments_X, gt_X, mask_X)

        segments_Y = segmentation_Y.argmax(dim=2)
        self.mof.update(segments_Y, gt_Y, mask_Y)
        self.f1.update(segments_Y, gt_Y, mask_Y)
        self.miou.update(segments_Y, gt_Y, mask_Y)

        metrics_X = indep_eval_metrics(segments_X, gt_X, mask_X, ['mof', 'f1', 'miou'], exclude_cls=self.exclude_cls)
        self.log('val_mof_per_X', metrics_X['mof'])
        self.log('val_f1_per_X', metrics_X['f1'])
        self.log('val_miou_per_X', metrics_X['miou'])

        metrics_Y = indep_eval_metrics(segments_Y, gt_Y, mask_Y, ['mof', 'f1', 'miou'], exclude_cls=self.exclude_cls)
        self.log('val_mof_per_Y', metrics_Y['mof'])
        self.log('val_f1_per_Y', metrics_Y['f1'])
        self.log('val_miou_per_Y', metrics_Y['miou'])

        self.log('val_mof_per', mean([metrics_X['mof'], metrics_Y['mof']]))
        self.log('val_f1_per', mean([metrics_X['f1'], metrics_Y['f1']]))
        self.log('val_miou_per', mean([metrics_X['miou'], metrics_Y['miou']]))

        return None

    def test_step(self, batch, batch_idx):
        features_raw_X, mask_X, gt_X, fname_X, n_subactions_X = batch[0]
        features_raw_Y, mask_Y, gt_Y, fname_Y, n_subactions_Y = batch[1]

        D = self.layer_sizes[-1]

        B_X, T_X, _ = features_raw_X.shape
        features_X = F.normalize(
            self.mlp(features_raw_X.reshape(-1, features_raw_X.shape[-1])).reshape(B_X, T_X, D),
            dim=-1
        )

        B_Y, T_Y, _ = features_raw_Y.shape
        features_Y = F.normalize(
            self.mlp(features_raw_Y.reshape(-1, features_raw_Y.shape[-1])).reshape(B_Y, T_Y, D),
            dim=-1
        )

        temp_prior_segmentation_X = segmentation_ot.temporal_prior(T_X, self.n_clusters, self.rho, features_X.device)
        cost_matrix_segmentation_X = 1. - features_X @ self.clusters.T.unsqueeze(0)
        cost_matrix_segmentation_X += temp_prior_segmentation_X

        segmentation_X, _ = segmentation_ot.segment_ot(
            cost_matrix_segmentation_X, mask_X,
            eps=self.train_eps, alpha=self.alpha_train,
            radius=self.radius_gw,
            ub_frames=False, ub_actions=True,
            lambda_frames=self.lambda_frames_train,
            lambda_actions=self.lambda_actions_train,
            n_iters=self.n_ot_train,
            step_size=self.step_size
        )

        temp_prior_segmentation_Y = segmentation_ot.temporal_prior(T_Y, self.n_clusters, self.rho, features_Y.device)
        cost_matrix_segmentation_Y = 1. - features_Y @ self.clusters.T.unsqueeze(0)
        cost_matrix_segmentation_Y += temp_prior_segmentation_Y

        segmentation_Y, _ = segmentation_ot.segment_ot(
            cost_matrix_segmentation_Y, mask_Y,
            eps=self.train_eps, alpha=self.alpha_train,
            radius=self.radius_gw,
            ub_frames=False, ub_actions=True,
            lambda_frames=self.lambda_frames_train,
            lambda_actions=self.lambda_actions_train,
            n_iters=self.n_ot_train,
            step_size=self.step_size
        )

        segments_X = segmentation_X.argmax(dim=2)
        self.mof.update(segments_X, gt_X, mask_X)
        self.f1.update(segments_X, gt_X, mask_X)
        self.miou.update(segments_X, gt_X, mask_X)

        segments_Y = segmentation_Y.argmax(dim=2)
        self.mof.update(segments_Y, gt_Y, mask_Y)
        self.f1.update(segments_Y, gt_Y, mask_Y)
        self.miou.update(segments_Y, gt_Y, mask_Y)

        metrics_X = indep_eval_metrics(segments_X, gt_X, mask_X, ['mof', 'f1', 'miou'], exclude_cls=self.exclude_cls)
        self.log('val_mof_per_X', metrics_X['mof'])
        self.log('val_f1_per_X', metrics_X['f1'])
        self.log('val_miou_per_X', metrics_X['miou'])

        metrics_Y = indep_eval_metrics(segments_Y, gt_Y, mask_Y, ['mof', 'f1', 'miou'], exclude_cls=self.exclude_cls)
        self.log('val_mof_per_Y', metrics_Y['mof'])
        self.log('val_f1_per_Y', metrics_Y['f1'])
        self.log('val_miou_per_Y', metrics_Y['miou'])

        self.log('val_mof_per', mean([metrics_X['mof'], metrics_Y['mof']]))
        self.log('val_f1_per', mean([metrics_X['f1'], metrics_Y['f1']]))
        self.log('val_miou_per', mean([metrics_X['miou'], metrics_Y['miou']]))

        self.test_cache.append([metrics_X['mof'], segments_X, gt_X, mask_X, fname_X])
        self.test_cache.append([metrics_Y['mof'], segments_Y, gt_Y, mask_Y, fname_Y])

        return None

    def on_validation_epoch_end(self):
        mof, pred_to_gt = self.mof.compute(exclude_cls=self.exclude_cls)
        f1, _ = self.f1.compute(exclude_cls=self.exclude_cls, pred_to_gt=pred_to_gt)
        miou, _ = self.miou.compute(exclude_cls=self.exclude_cls, pred_to_gt=pred_to_gt)
        self.log('val_mof_full', mof)
        self.log('val_f1_full', f1)
        self.log('val_miou_full', miou)
        self.mof.reset()
        self.f1.reset()
        self.miou.reset()

    def on_test_epoch_end(self):
        mof, pred_to_gt = self.mof.compute(exclude_cls=self.exclude_cls)
        f1, _ = self.f1.compute(exclude_cls=self.exclude_cls, pred_to_gt=pred_to_gt)
        miou, _ = self.miou.compute(exclude_cls=self.exclude_cls, pred_to_gt=pred_to_gt)
        self.log('test_mof_full', mof)
        self.log('test_f1_full', f1)
        self.log('test_miou_full', miou)

        if self.visualize:
            output_dir = f'{self.activity}'
            os.makedirs(output_dir, exist_ok=True)

            for i, (mof, pred, gt, mask, fname) in enumerate(self.test_cache):
                self.test_cache[i][0] = indep_eval_metrics(
                    pred, gt, mask, ['mof'],
                    exclude_cls=self.exclude_cls,
                    pred_to_gt=pred_to_gt
                )['mof']

            self.test_cache = sorted(self.test_cache, key=lambda x: x[0], reverse=True)

            for i, (mof, pred, gt, mask, fname) in enumerate(self.test_cache):
                fig = plot_segmentation_gt(
                    gt, pred, mask,
                    exclude_cls=self.exclude_cls,
                    pred_to_gt=pred_to_gt,
                    gt_uniq=np.unique(self.mof.gt_labels),
                    name=f'{fname[0]}'
                )
                fig_path = os.path.join(output_dir, f"test_segment_{i}.png")
                fig.savefig(fig_path)
                plt.close(fig)

        self.test_cache = []
        self.mof.reset()
        self.f1.reset()
        self.miou.reset()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train representation learning pipeline")

    parser.add_argument('--alpha-train', '-at', type=float, default=0.3)
    parser.add_argument('--alpha-eval', '-ae', type=float, default=0.6)
    parser.add_argument('--ub-frames', '-uf', action='store_true')
    parser.add_argument('--ub-actions', '-ua', action='store_true')
    parser.add_argument('--lambda-frames-train', '-lft', type=float, default=0.05)
    parser.add_argument('--lambda-actions-train', '-lat', type=float, default=0.05)
    parser.add_argument('--lambda-frames-eval', '-lfe', type=float, default=0.05)
    parser.add_argument('--lambda-actions-eval', '-lae', type=float, default=0.01)
    parser.add_argument('--eps-train', '-et', type=float, default=0.07)
    parser.add_argument('--eps-eval', '-ee', type=float, default=0.04)
    parser.add_argument('--radius-gw', '-r', type=float, default=0.04)
    parser.add_argument('--n-ot-train', '-nt', type=int, nargs='+', default=[25, 1])
    parser.add_argument('--n-ot-eval', '-no', type=int, nargs='+', default=[25, 1])
    parser.add_argument('--step-size', '-ss', type=float, default=None)

    parser.add_argument('--base-path', '-p', type=str, default='data')
    parser.add_argument('--dataset', '-d', type=str, required=True)
    parser.add_argument('--activity', '-ac', type=str, nargs='+', required=True)
    parser.add_argument('--exclude', '-x', type=int, default=None)
    parser.add_argument('--n-frames', '-f', type=int, default=256)
    parser.add_argument('--std-feats', '-s', action='store_true')

    parser.add_argument('--n-epochs', '-ne', type=int, default=15)
    parser.add_argument('--batch-size', '-bs', type=int, default=1)
    parser.add_argument('--learning-rate', '-lr', type=float, default=1e-3)
    parser.add_argument('--weight-decay', '-wd', type=float, default=1e-4)
    parser.add_argument('--layers', '-ls', default=[943, 128, 40], nargs='+', type=int)
    parser.add_argument('--rho', type=float, default=0.1)
    parser.add_argument('--n-clusters', '-c', type=int, default=8)
    parser.add_argument('--beta', '-b', type=float, default=1)

    parser.add_argument('--val-freq', '-vf', type=int, default=5)
    parser.add_argument('--gpu', '-g', type=int, default=0)
    parser.add_argument('--visualize', '-v', action='store_true')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--ckpt', type=str)
    parser.add_argument('--eval', action='store_true')
    args = parser.parse_args()

    pl.seed_everything(args.seed)

    data_val = VideoDataset(args.base_path, args.dataset, args.n_frames, standardise=args.std_feats, random=False,
                            action_class=args.activity)
    data_train = VideoDataset(args.base_path, args.dataset, args.n_frames, standardise=args.std_feats, random=True,
                              action_class=args.activity)
    data_test = VideoDataset(args.base_path, args.dataset, None, standardise=args.std_feats, random=False,
                             action_class=args.activity)

    val_loader = DataLoader(data_val, batch_size=args.batch_size, shuffle=False)
    train_loader = DataLoader(data_train, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(data_test, batch_size=1, shuffle=False)

    if args.ckpt is not None:
        ssl = VideoSSL.load_from_checkpoint(args.ckpt)
    else:
        ssl = VideoSSL(
            layer_sizes=args.layers,
            n_clusters=args.n_clusters,
            alpha_train=args.alpha_train,
            alpha_eval=args.alpha_eval,
            ub_frames=args.ub_frames,
            ub_actions=args.ub_actions,
            lambda_frames_train=args.lambda_frames_train,
            lambda_frames_eval=args.lambda_frames_eval,
            lambda_actions_train=args.lambda_actions_train,
            lambda_actions_eval=args.lambda_actions_eval,
            step_size=args.step_size,
            train_eps=args.eps_train,
            eval_eps=args.eps_eval,
            radius_gw=args.radius_gw,
            n_ot_train=args.n_ot_train,
            n_ot_eval=args.n_ot_eval,
            n_frames=args.n_frames,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            rho=args.rho,
            beta=args.beta,
            exclude_cls=args.exclude,
            visualize=args.visualize,
            activity=args.activity
        )

    trainer = pl.Trainer(
        devices=1,
        accelerator='gpu',
        check_val_every_n_epoch=args.val_freq,
        max_epochs=args.n_epochs,
        log_every_n_steps=50,
        logger=None,
        num_sanity_val_steps=0
    )

    if not args.eval:
        trainer.validate(ssl, val_loader)
        trainer.fit(ssl, train_loader, val_loader)

    trainer.test(ssl, dataloaders=test_loader)