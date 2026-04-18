#!/usr/bin/python3.6

import torch
import numpy as np
import random
import os


class BatchGenerator(object):
    def __init__(self, num_classes, actions_dict, gt_path, features_path, sample_rate, args):
        self.list_of_examples = list()
        self.index = 0
        self.num_classes = num_classes
        self.actions_dict = actions_dict

        # Chuẩn hóa đường dẫn cho Windows/Linux
        self.gt_path = os.path.normpath(gt_path)
        self.features_path = os.path.normpath(features_path)
        self.sample_rate = sample_rate
        self.gt = {}
        self.confidence_mask = {}
        self.features = {}
        self.args = args

        # Lấy trực tiếp tên dataset từ tham số truyền vào
        dataset_name = self.args.dataset
        annotation_file = f"{dataset_name}_annotation_all.npy"

        # Tự động tìm file ở các vị trí khả thi
        dataset_root = os.path.dirname(self.gt_path.rstrip(os.sep))
        possible_paths = [
            os.path.join(self.gt_path, annotation_file),
            os.path.join(dataset_root, annotation_file)
        ]

        annotation_path = None
        for path in possible_paths:
            if os.path.exists(path):
                annotation_path = path
                break

        if annotation_path is None:
            raise FileNotFoundError(f"Lỗi: Không tìm thấy file {annotation_file}. "
                                    f"Hãy đảm bảo file này nằm trong: {self.gt_path}")

        self.random_index = np.load(annotation_path, allow_pickle=True).item()

    def reset(self):
        self.index = 0
        random.shuffle(self.list_of_examples)

    def reset2(self, list_of_examples2):
        self.index = 0
        self.list_of_examples = list_of_examples2

    def has_next(self):
        if self.index < len(self.list_of_examples):
            return True
        return False

    def read_data(self, vid_list_file):
        with open(vid_list_file, 'r') as file_ptr:
            self.list_of_examples = file_ptr.read().split('\n')[:-1]
        random.shuffle(self.list_of_examples)
        self.generate_confidence_mask()

    def generate_confidence_mask(self):
        for vid in self.list_of_examples:
            # Load nhãn groundTruth
            with open(os.path.join(self.gt_path, vid), 'r') as file_ptr:
                content = file_ptr.read().split('\n')[:-1]
            classes = np.zeros(len(content))
            for i in range(len(classes)):
                classes[i] = self.actions_dict[content[i]]
            classes = classes[::self.sample_rate]
            self.gt[vid] = classes
            num_frames = classes.shape[0]

            random_idx = self.random_index[vid]

            # Tạo mask cho confidence loss
            left_mask = np.zeros([self.num_classes, num_frames - 1])
            right_mask = np.zeros([self.num_classes, num_frames - 1])
            for j in range(len(random_idx) - 1):
                left_mask[int(classes[random_idx[j]]), random_idx[j]:random_idx[j + 1]] = 1
                right_mask[int(classes[random_idx[j + 1]]), random_idx[j]:random_idx[j + 1]] = 1

            self.confidence_mask[vid] = np.array([left_mask, right_mask])

            # Load features
            feat_file = vid.split('.')[0] + '.npy'
            features = np.load(os.path.join(self.features_path, feat_file))
            self.features[vid] = features[:, ::self.sample_rate]

    def next_batch(self, batch_size):
        batch = self.list_of_examples[self.index:self.index + batch_size]
        self.index += batch_size

        batch_input = []
        batch_target = []
        batch_confidence = []
        for vid in batch:
            batch_input.append(self.features[vid])
            batch_target.append(self.gt[vid])
            batch_confidence.append(self.confidence_mask[vid])

        length_of_sequences = list(map(len, batch_target))
        batch_input_tensor = torch.zeros(len(batch_input), np.shape(batch_input[0])[0], max(length_of_sequences),
                                         dtype=torch.float)
        batch_target_tensor = torch.ones(len(batch_input), max(length_of_sequences), dtype=torch.long) * (-100)
        mask = torch.zeros(len(batch_input), self.num_classes, max(length_of_sequences), dtype=torch.float)
        vlen = torch.zeros(len(batch_input), dtype=torch.int)

        for i in range(len(batch_input)):
            curr_len = np.shape(batch_input[i])[1]
            batch_input_tensor[i, :, :curr_len] = torch.from_numpy(batch_input[i])
            batch_target_tensor[i, :curr_len] = torch.from_numpy(batch_target[i])
            mask[i, :, :curr_len] = torch.ones(self.num_classes, curr_len)
            vlen[i] = curr_len

        return batch_input_tensor, batch_target_tensor, mask, batch_confidence, vlen, batch

    def get_single_random(self, batch_size, max_frames):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        boundary_target_tensor = torch.ones(len(batch), max_frames, dtype=torch.long) * (-100)
        for b, vid in enumerate(batch):
            single_frame = self.random_index[vid]
            gt = self.gt[vid]
            frame_idx_tensor = torch.from_numpy(np.array(single_frame)).long()
            gt_tensor = torch.from_numpy(gt.astype(int)).long()
            boundary_target_tensor[b, frame_idx_tensor] = gt_tensor[frame_idx_tensor]
        return boundary_target_tensor

    def get_single_random2(self, batch_size, max_frames):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        boundary_target_tensor = torch.ones(len(batch), max_frames, dtype=torch.long) * (-100)
        single_frame_lst = []
        for b, vid in enumerate(batch):
            single_frame = self.random_index[vid]
            gt = self.gt[vid]
            frame_idx_tensor = torch.from_numpy(np.array(single_frame)).long()
            single_frame_lst.append(frame_idx_tensor)
            gt_tensor = torch.from_numpy(gt.astype(int)).long()
            boundary_target_tensor[b, frame_idx_tensor] = gt_tensor[frame_idx_tensor]
        return boundary_target_tensor, single_frame_lst

    def get_single_random3(self, batch_size, max_frames):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        boundary_target_tensor = torch.ones(len(batch), max_frames, dtype=torch.long) * (-100)
        single_frame_lst = []
        for b, vid in enumerate(batch):
            single_frame = self.random_index[vid]
            single_frame2 = []
            for i in range(1, len(single_frame)):
                idx1 = random.randint(single_frame[i - 1], single_frame[i])
                single_frame2.append(idx1)
            single_frame = single_frame2
            gt = self.gt[vid]
            frame_idx_tensor = torch.from_numpy(np.array(single_frame)).long()
            single_frame_lst.append(frame_idx_tensor)
            gt_tensor = torch.from_numpy(gt.astype(int)).long()
            boundary_target_tensor[b, frame_idx_tensor] = gt_tensor[frame_idx_tensor]
        return boundary_target_tensor, single_frame_lst

    def get_all(self, batch_size, max_frames):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        boundary_target_tensor = torch.ones(len(batch), max_frames, dtype=torch.long) * (-100)
        for b, vid in enumerate(batch):
            gt = self.gt[vid]
            gt_tensor = torch.from_numpy(gt.astype(int))
            boundary_target_tensor[b, :gt_tensor.shape[0]] = gt_tensor
        return boundary_target_tensor

    def get_boundary(self, batch_size, pred):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        num_video, _, max_frames = pred.size()
        boundary_target_tensor = torch.ones(num_video, max_frames, dtype=torch.long) * (-100)

        for b, vid in enumerate(batch):
            single_idx = self.random_index[vid]
            vid_gt = self.gt[vid]
            features = pred[b]
            boundary_target = np.ones(vid_gt.shape) * (-100)
            boundary_target[:single_idx[0]] = vid_gt[single_idx[0]]
            left_bound = [0]

            for i in range(len(single_idx) - 1):
                start, end = single_idx[i], single_idx[i + 1] + 1
                left_score = torch.zeros(end - start - 1)
                for t in range(start + 1, end):
                    center_left = torch.mean(features[:, left_bound[-1]:t], dim=1)
                    score_left = torch.mean(torch.norm(features[:, start:t] - center_left.reshape(-1, 1), dim=0))
                    center_right = torch.mean(features[:, t:end], dim=1)
                    score_right = torch.mean(torch.norm(features[:, t:end] - center_right.reshape(-1, 1), dim=0))
                    left_score[t - start - 1] = ((t - start) * score_left + (end - t) * score_right) / (end - start)
                left_bound.append(torch.argmin(left_score).item() + start + 1)

            right_bound = [vid_gt.shape[0]]
            for i in range(len(single_idx) - 1, 0, -1):
                start, end = single_idx[i - 1], single_idx[i] + 1
                right_score = torch.zeros(end - start - 1)
                for t in range(end - 1, start, -1):
                    center_left = torch.mean(features[:, start:t], dim=1)
                    score_left = torch.mean(torch.norm(features[:, start:t] - center_left.reshape(-1, 1), dim=0))
                    center_right = torch.mean(features[:, t:right_bound[-1]], dim=1)
                    score_right = torch.mean(torch.norm(features[:, t:end] - center_right.reshape(-1, 1), dim=0))
                    right_score[t - start - 1] = ((t - start) * score_left + (end - t) * score_right) / (end - start)
                right_bound.append(torch.argmin(right_score).item() + start + 1)

            lb, rb = left_bound[1:], right_bound[1:][::-1]
            for i in range(len(lb)):
                mid = (lb[i] + rb[i]) // 2
                boundary_target[single_idx[i]:mid] = vid_gt[single_idx[i]]
                boundary_target[mid:single_idx[i + 1] + 1] = vid_gt[single_idx[i + 1]]

            boundary_target[single_idx[-1]:] = vid_gt[single_idx[-1]]
            boundary_target_tensor[b, :vid_gt.shape[0]] = torch.from_numpy(boundary_target)
        return boundary_target_tensor

    def get_boundary22(self, batch_size, pred, m_f1):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        num_video, _, max_frames = pred.size()
        boundary_target_tensor = torch.ones(num_video, max_frames, dtype=torch.long) * (-100)
        for b, vid in enumerate(batch):
            single_idx = self.random_index[vid]
            vid_gt = self.gt[vid]
            features = pred[b].transpose(1, 0)

            boundary_target = np.ones(vid_gt.shape) * (-100)
            boundary_target[:single_idx[0]] = vid_gt[single_idx[0]]

            for i in range(len(single_idx) - 1):
                start, end = single_idx[i], single_idx[i + 1] + 1
                left_score = torch.zeros(end - start - 1, dtype=torch.float)

                label_s = int(vid_gt[start])
                label_e = int(vid_gt[end - 1])

                f2 = features[start:end].unsqueeze(0)
                m_f2 = m_f1[[label_s, label_e]].unsqueeze(1)
                score2 = -torch.norm(f2 - m_f2, dim=2)
                pred2 = torch.argmax(score2, dim=0)

                guess = torch.zeros_like(pred2)
                for t in range(1, end - start):
                    if pred2[t] == pred2[t - 1]: continue
                    guess[0:t] = 0
                    guess[t:end - start] = 1
                    correct = (guess == pred2).sum()
                    left_score[t - 1] = correct
                cur_bound = torch.argmax(left_score) + start + 1
                boundary_target[start:cur_bound] = label_s
                boundary_target[cur_bound:end + 1] = label_e

            boundary_target[single_idx[-1]:] = vid_gt[single_idx[-1]]
            boundary_target_tensor[b, :vid_gt.shape[0]] = torch.from_numpy(boundary_target)

        return boundary_target_tensor

    def get_boundary17_1(self, center_p, center_n, features):
        sim_f1 = (center_p.reshape(1, -1) @ features)
        sim_f1 = torch.exp(sim_f1)
        sim_f2 = (center_n.reshape(1, -1) @ features)
        sim_f2 = torch.exp(sim_f2)
        con_p = (sim_f1) / (sim_f1 + sim_f2)
        return con_p, torch.log(con_p)

    def get_boundary17(self, batch_size, pred):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        num_video, _, max_frames = pred.size()
        boundary_target_tensor = torch.ones(num_video, max_frames, dtype=torch.long) * (-100)

        for b, vid in enumerate(batch):
            single_idx = self.random_index[vid]
            vid_gt = self.gt[vid]
            features = pred[b]
            features_n = features / features.norm(dim=0)[None, :]

            boundary_target = np.ones(vid_gt.shape) * (-100)
            boundary_target[:single_idx[0]] = vid_gt[single_idx[0]]
            left_bound = [0]

            for i in range(len(single_idx) - 1):
                start, end = single_idx[i], single_idx[i + 1] + 1
                left_score = torch.zeros(end - start - 1, dtype=torch.float)
                for t in range(start + 1, end):
                    center_left = torch.mean(features[:, left_bound[-1]:t], dim=1)
                    center_left_n = center_left / torch.norm(center_left)
                    center_right = torch.mean(features[:, t:end], dim=1)
                    center_right_n = center_right / torch.norm(center_right)
                    con_p, con_l = self.get_boundary17_1(center_left_n, center_right_n, features_n[:, start:t])
                    score_left = torch.mean(con_p)
                    con_p, con_l = self.get_boundary17_1(center_right_n, center_left_n, features_n[:, t:end])
                    score_right = torch.mean(con_p)
                    left_score[t - start - 1] = ((t - start) * score_left + (end - t) * score_right) / (end - start)
                cur_bound = torch.argmax(left_score) + start + 1
                left_bound.append(cur_bound.item())

            right_bound = [vid_gt.shape[0]]
            for i in range(len(single_idx) - 1, 0, -1):
                start, end = single_idx[i - 1], single_idx[i] + 1
                right_score = torch.zeros(end - start - 1, dtype=torch.float)
                for t in range(end - 1, start, -1):
                    center_left = torch.mean(features[:, start:t], dim=1)
                    center_left_n = center_left / torch.norm(center_left)
                    center_right = torch.mean(features[:, t:right_bound[-1]], dim=1)
                    center_right_n = center_right / torch.norm(center_right)
                    con_p, con_l = self.get_boundary17_1(center_left_n, center_right_n, features_n[:, start:t])
                    score_left = torch.mean(con_p)
                    con_p, con_l = self.get_boundary17_1(center_right_n, center_left_n, features_n[:, t:end])
                    score_right = torch.mean(con_p)
                    right_score[t - start - 1] = ((t - start) * score_left + (end - t) * score_right) / (end - start)
                cur_bound = torch.argmax(right_score) + start + 1
                right_bound.append(cur_bound.item())

            left_bound = left_bound[1:]
            right_bound = right_bound[1:]
            num_bound = len(left_bound)
            for i in range(num_bound):
                temp_left = left_bound[i]
                temp_right = right_bound[num_bound - i - 1]
                middle_bound = int((temp_left + temp_right) / 2)
                boundary_target[single_idx[i]:middle_bound] = vid_gt[single_idx[i]]
                boundary_target[middle_bound:single_idx[i + 1] + 1] = vid_gt[single_idx[i + 1]]

            boundary_target[single_idx[-1]:] = vid_gt[single_idx[-1]]
            boundary_target_tensor[b, :vid_gt.shape[0]] = torch.from_numpy(boundary_target)

        return boundary_target_tensor

    def get_boundary18(self, batch_size, pred):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        num_video, _, max_frames = pred.size()
        boundary_target_tensor = torch.ones(num_video, max_frames, dtype=torch.long) * (-100)

        for b, vid in enumerate(batch):
            single_idx = self.random_index[vid]
            vid_gt = self.gt[vid]
            features = pred[b]
            features_n = features / features.norm(dim=0)[None, :]

            boundary_target = np.ones(vid_gt.shape) * (-100)
            boundary_target[:single_idx[0]] = vid_gt[single_idx[0]]
            left_bound = [0]

            for i in range(len(single_idx) - 1):
                start, end = single_idx[i], single_idx[i + 1] + 1
                left_score = torch.zeros(end - start - 1, dtype=torch.float)
                for t in range(start + 1, end):
                    center_left = torch.mean(features[:, left_bound[-1]:t], dim=1)
                    center_left_n = center_left / torch.norm(center_left)
                    center_right = torch.mean(features[:, t:end], dim=1)
                    center_right_n = center_right / torch.norm(center_right)
                    con_p, con_l = self.get_boundary17_1(center_left_n, center_right_n, features_n[:, start:t])
                    score_left = torch.mean(con_l)
                    con_p, con_l = self.get_boundary17_1(center_right_n, center_left_n, features_n[:, t:end])
                    score_right = torch.mean(con_l)
                    left_score[t - start - 1] = ((t - start) * score_left + (end - t) * score_right) / (end - start)
                cur_bound = torch.argmax(left_score) + start + 1
                left_bound.append(cur_bound.item())

            right_bound = [vid_gt.shape[0]]
            for i in range(len(single_idx) - 1, 0, -1):
                start, end = single_idx[i - 1], single_idx[i] + 1
                right_score = torch.zeros(end - start - 1, dtype=torch.float)
                for t in range(end - 1, start, -1):
                    center_left = torch.mean(features[:, start:t], dim=1)
                    center_left_n = center_left / torch.norm(center_left)
                    center_right = torch.mean(features[:, t:right_bound[-1]], dim=1)
                    center_right_n = center_right / torch.norm(center_right)
                    con_p, con_l = self.get_boundary17_1(center_left_n, center_right_n, features_n[:, start:t])
                    score_left = torch.mean(con_l)
                    con_p, con_l = self.get_boundary17_1(center_right_n, center_left_n, features_n[:, t:end])
                    score_right = torch.mean(con_l)
                    right_score[t - start - 1] = ((t - start) * score_left + (end - t) * score_right) / (end - start)
                cur_bound = torch.argmax(right_score) + start + 1
                right_bound.append(cur_bound.item())

            left_bound = left_bound[1:]
            right_bound = right_bound[1:]
            num_bound = len(left_bound)
            for i in range(num_bound):
                temp_left = left_bound[i]
                temp_right = right_bound[num_bound - i - 1]
                middle_bound = int((temp_left + temp_right) / 2)
                boundary_target[single_idx[i]:middle_bound] = vid_gt[single_idx[i]]
                boundary_target[middle_bound:single_idx[i + 1] + 1] = vid_gt[single_idx[i + 1]]

            boundary_target[single_idx[-1]:] = vid_gt[single_idx[-1]]
            boundary_target_tensor[b, :vid_gt.shape[0]] = torch.from_numpy(boundary_target)

        return boundary_target_tensor

    def get_boundary21(self, batch_size, pred, m_f1):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        num_video, _, max_frames = pred.size()
        boundary_target_tensor = torch.ones(num_video, max_frames, dtype=torch.long) * (-100)
        m_f1_norm = m_f1 / (m_f1.norm(dim=1, keepdim=True) + 1e-8)

        for b, vid in enumerate(batch):
            single_idx = self.random_index[vid]
            vid_gt = self.gt[vid]
            feat = pred[b].transpose(1, 0)
            feat_norm = feat / (feat.norm(dim=1, keepdim=True) + 1e-8)

            boundary_target = np.ones(vid_gt.shape) * (-100)
            boundary_target[:single_idx[0]] = vid_gt[single_idx[0]]

            for i in range(len(single_idx) - 1):
                start, end = single_idx[i], single_idx[i + 1] + 1
                label_s, label_e = int(vid_gt[start]), int(vid_gt[end - 1])
                score2 = feat_norm[start:end] @ m_f1_norm[[label_s, label_e]].t()
                pred2 = torch.argmax(score2, dim=1)

                left_score = torch.zeros(end - start - 1)
                for t in range(1, end - start):
                    guess = torch.zeros_like(pred2)
                    guess[t:] = 1
                    left_score[t - 1] = (guess == pred2).sum()

                cur_bound = torch.argmax(left_score).item() + start + 1
                boundary_target[start:cur_bound] = label_s
                boundary_target[cur_bound:end] = label_e

            boundary_target[single_idx[-1]:] = vid_gt[single_idx[-1]]
            boundary_target_tensor[b, :vid_gt.shape[0]] = torch.from_numpy(boundary_target)
        return boundary_target_tensor

    def get_boundary11_4(self, batch_size, pred2, results_dir, actions_dict, sample_rate):
        batch = self.list_of_examples[self.index - batch_size:self.index]
        num_video, max_frames = pred2.size()
        boundary_target_tensor = torch.ones(num_video, max_frames, dtype=torch.long) * (-100)

        for b, vid in enumerate(batch):
            vid_gt = self.gt[vid]
            predicted = np.array(pred2[b].cpu())[:vid_gt.shape[0]]
            recognition = []
            for i in range(len(predicted)):
                index = list(actions_dict.values()).index(predicted[i].item())
                recognition = np.concatenate((recognition, [list(actions_dict.keys())[index]] * sample_rate))
            f_name = vid.split('/')[-1].split('.')[0]
            with open(results_dir + '/' + f_name + '.txt', "w") as fp:
                fp.write("\n".join(recognition))
                fp.write("\n")

    def get_boundary2(self, count, outp1, actual_labels, activity_labels):
        vid_ids = []
        f1 = []
        t1 = []
        label_info = []
        bsize = outp1.shape[0]

        for j in range(bsize):
            vidlen = count[j]
            sel_frames_current = torch.linspace(0, vidlen, self.args.num_samples_frames, dtype=int)
            idx = []
            for kkl in range(len(sel_frames_current) - 1):
                cur_start = sel_frames_current[kkl]
                cur_end = sel_frames_current[kkl + 1]
                list_frames = list(range(cur_start, cur_end + 1))
                idx.append(np.random.choice(list_frames, 1)[0])

            idx = torch.tensor(idx).type(torch.long).to(outp1.device)
            idx = torch.clamp(idx, 0, vidlen - 1)

            vlow = int(np.ceil(self.args.epsilon_l * vidlen.item()))
            vhigh = int(np.ceil(self.args.epsilon * vidlen.item()))
            if vhigh <= vlow:
                vhigh = vlow + 2
            offset = torch.randint(low=vlow, high=vhigh, size=(len(idx),)).type(torch.long).to(outp1.device)
            previdx = torch.clamp(idx - offset, 0, vidlen - 1)

            f1.append(outp1[j].permute(1, 0)[idx, :])
            f1.append(outp1[j].permute(1, 0)[previdx, :])
            if activity_labels is not None:
                feature_activity.extend([activity_labels[j]] * len(idx) * 2)
            else:
                feature_activity = None

            label_info.append(actual_labels[j][idx])
            label_info.append(actual_labels[j][previdx])
            vid_ids.extend([j] * len(idx))
            vid_ids.extend([j] * len(previdx))
            idx = idx / vidlen.to(dtype=torch.float32, device=vidlen.device)
            previdx = previdx / vidlen.to(dtype=torch.float32, device=vidlen.device)
            t1.extend(idx.detach().cpu().numpy().tolist())
            t1.extend(previdx.detach().cpu().numpy().tolist())

        batch_size = outp1.shape[0]
        pred = outp1
        batch = self.list_of_examples[self.index - batch_size:self.index]
        num_video, _, max_frames = pred.size()
        boundary_target_tensor = torch.ones(num_video, max_frames, dtype=torch.long) * (-100)

        for b, vid in enumerate(batch):
            single_idx = self.random_index[vid]
            vid_gt = self.gt[vid]
            features = pred[b]
            boundary_target = np.ones(vid_gt.shape) * (-100)
            boundary_target[:single_idx[0]] = vid_gt[single_idx[0]]
            left_bound = [0]
            for i in range(len(single_idx) - 1):
                start = single_idx[i]
                end = single_idx[i + 1] + 1
                left_score = torch.zeros(end - start - 1, dtype=torch.float)
                for t in range(start + 1, end):
                    center_left = torch.mean(features[:, left_bound[-1]:t], dim=1)
                    diff_left = features[:, start:t] - center_left.reshape(-1, 1)
                    score_left = torch.mean(torch.norm(diff_left, dim=0))
                    center_right = torch.mean(features[:, t:end], dim=1)
                    diff_right = features[:, t:end] - center_right.reshape(-1, 1)
                    score_right = torch.mean(torch.norm(diff_right, dim=0))
                    left_score[t - start - 1] = ((t - start) * score_left + (end - t) * score_right) / (end - start)
                cur_bound = torch.argmin(left_score) + start + 1
                left_bound.append(cur_bound.item())

            right_bound = [vid_gt.shape[0]]
            for i in range(len(single_idx) - 1, 0, -1):
                start = single_idx[i - 1]
                end = single_idx[i] + 1
                right_score = torch.zeros(end - start - 1, dtype=torch.float)
                for t in range(end - 1, start, -1):
                    center_left = torch.mean(features[:, start:t], dim=1)
                    diff_left = features[:, start:t] - center_left.reshape(-1, 1)
                    score_left = torch.mean(torch.norm(diff_left, dim=0))
                    center_right = torch.mean(features[:, t:right_bound[-1]], dim=1)
                    diff_right = features[:, t:end] - center_right.reshape(-1, 1)
                    score_right = torch.mean(torch.norm(diff_right, dim=0))
                    right_score[t - start - 1] = ((t - start) * score_left + (end - t) * score_right) / (end - start)
                cur_bound = torch.argmin(right_score) + start + 1
                right_bound.append(cur_bound.item())

            left_bound = left_bound[1:]
            right_bound = right_bound[1:]
            num_bound = len(left_bound)
            for i in range(num_bound):
                temp_left = left_bound[i]
                temp_right = right_bound[num_bound - i - 1]
                middle_bound = int((temp_left + temp_right) / 2)
                boundary_target[single_idx[i]:middle_bound] = vid_gt[single_idx[i]]
                boundary_target[middle_bound:single_idx[i + 1] + 1] = vid_gt[single_idx[i + 1]]
            boundary_target[single_idx[-1]:] = vid_gt[single_idx[-1]]
            boundary_target_tensor[b, :vid_gt.shape[0]] = torch.from_numpy(boundary_target)

        return boundary_target_tensor

    def get_center_frames_from_gt(self, gt: np.ndarray):
        centers = []
        prev_label, start = gt[0], 0
        for i in range(1, len(gt)):
            if gt[i] != prev_label:
                centers.append((start + i - 1) // 2)
                prev_label, start = gt[i], i
        centers.append((start + len(gt) - 1) // 2)
        return centers