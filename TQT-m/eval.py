#!/usr/bin/python3.6
# adapted from: https://github.com/colincsl/TemporalConvolutionalNetworks/blob/master/code/metrics.py

import numpy as np
import xlsxwriter
import os
import csv  # Thêm thư viện csv để xuất file tổng hợp


def read_file(path):
    with open(path, 'r') as f:
        content = f.read()
        f.close()
    return content


def get_labels_start_end_time(frame_wise_labels, bg_class=["background"]):
    labels = []
    starts = []
    ends = []
    last_label = frame_wise_labels[0]
    if frame_wise_labels[0] not in bg_class:
        labels.append(frame_wise_labels[0])
        starts.append(0)
    for i in range(len(frame_wise_labels)):
        if frame_wise_labels[i] != last_label:
            if frame_wise_labels[i] not in bg_class:
                labels.append(frame_wise_labels[i])
                starts.append(i)
            if last_label not in bg_class:
                ends.append(i)
            last_label = frame_wise_labels[i]
    if last_label not in bg_class:
        ends.append(i + 1)
    return labels, starts, ends


def levenstein(p, y, norm=False):
    m_row = len(p)
    n_col = len(y)
    D = np.zeros([m_row + 1, n_col + 1])
    for i in range(m_row + 1):
        D[i, 0] = i
    for i in range(n_col + 1):
        D[0, i] = i

    for j in range(1, n_col + 1):
        for i in range(1, m_row + 1):
            if y[j - 1] == p[i - 1]:
                D[i, j] = D[i - 1, j - 1]
            else:
                D[i, j] = min(D[i - 1, j] + 1,
                              D[i, j - 1] + 1,
                              D[i - 1, j - 1] + 1)

    if norm:
        score = (1 - D[-1, -1] / max(m_row, n_col)) * 100
    else:
        score = D[-1, -1]

    return score


def edit_score(recognized, ground_truth, norm=True, bg_class=["background"]):
    P, _, _ = get_labels_start_end_time(recognized, bg_class)
    Y, _, _ = get_labels_start_end_time(ground_truth, bg_class)
    return levenstein(P, Y, norm)


def f_score(recognized, ground_truth, overlap, bg_class=["background"]):
    p_label, p_start, p_end = get_labels_start_end_time(recognized, bg_class)
    y_label, y_start, y_end = get_labels_start_end_time(ground_truth, bg_class)

    tp = 0
    fp = 0

    hits = np.zeros(len(y_label))

    for j in range(len(p_label)):
        intersection = np.minimum(p_end[j], y_end) - np.maximum(p_start[j], y_start)
        union = np.maximum(p_end[j], y_end) - np.minimum(p_start[j], y_start)
        IoU = (1.0 * intersection / union) * ([p_label[j] == y_label[x] for x in range(len(y_label))])
        # Get the best scoring segment
        idx = np.array(IoU).argmax()

        if IoU[idx] >= overlap and not hits[idx]:
            tp += 1
            hits[idx] = 1
        else:
            fp += 1
    fn = len(y_label) - sum(hits)
    return float(tp), float(fp), float(fn)


def evaluate(dataset, split, bz_stages):
    ans = []
    print("Evaluate dataset {} in split {} for single stamp supervision".format(dataset, split))

    recog_path = "./results/" + dataset + bz_stages + "_split_" + split + '/'

    if dataset == "gtea":
        base_dir = r"E:\TQT-main\dataset\gtea"
    elif dataset == "50salads":
        base_dir = r"E:\TQT-main\dataset\50salads"
    else:
        base_dir = "./data/" + dataset

    ground_truth_path = base_dir + "/groundTruth/"
    file_list = base_dir + "/splits/test.split" + split + ".bundle"

    list_of_videos = read_file(file_list).split('\n')[:-1]

    # Đoạn này giữ nguyên theo code gốc của bạn
    return ans


def save_to_csv(model_dir_icc, dataset, split, epoch, acc, edit, f1_10, f1_25, f1_50):
    """Hàm phụ trợ lưu kết quả ra file CSV (Mở bằng Excel)"""
    csv_file = os.path.join(model_dir_icc, "summary_results.csv")
    file_exists = os.path.isfile(csv_file)

    with open(csv_file, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        # Nếu file chưa tồn tại, tạo tiêu đề cột
        if not file_exists:
            writer.writerow(['Dataset', 'Split', 'Epoch', 'Accuracy (%)', 'Edit Score', 'F1@10', 'F1@25', 'F1@50'])
        # Ghi dữ liệu của epoch hiện tại
        writer.writerow(
            [dataset, split, epoch, f"{acc:.2f}", f"{edit:.2f}", f"{f1_10:.2f}", f"{f1_25:.2f}", f"{f1_50:.2f}"])


def evaluate4(dataset, split, model_dir_icc, recog_path, epoch):
    ans = []
    print("Evaluate dataset {} in split {} for single stamp supervision".format(dataset, split))

    if dataset == "gtea":
        base_dir = r"E:\TQT-main\dataset\gtea"
    elif dataset == "50salads":
        base_dir = r"E:\TQT-main\dataset\50salads"
    else:
        base_dir = "./data/" + dataset

    ground_truth_path = base_dir + "/groundTruth/"
    file_list = base_dir + "/splits/test.split" + split + ".bundle"

    list_of_videos = read_file(file_list).split('\n')[:-1]

    overlap = [.1, .25, .5]
    tp, fp, fn = np.zeros(3), np.zeros(3), np.zeros(3)

    correct = 0
    total = 0
    edit = 0

    for vid in list_of_videos:
        gt_file = ground_truth_path + vid
        gt_content = read_file(gt_file).split('\n')[0:-1]

        recog_file = recog_path + vid.split('.')[0]
        recog_content = read_file(recog_file).split('\n')[1].split()

        for i in range(len(gt_content)):
            total += 1
            if gt_content[i] == recog_content[i]:
                correct += 1

        edit += edit_score(recog_content, gt_content)

        for s in range(len(overlap)):
            tp1, fp1, fn1 = f_score(recog_content, gt_content, overlap[s])
            tp[s] += tp1
            fp[s] += fp1
            fn[s] += fn1

    for s in range(len(overlap)):
        precision = tp[s] / float(tp[s] + fp[s]) if (tp[s] + fp[s]) > 0 else 0
        recall = tp[s] / float(tp[s] + fn[s]) if (tp[s] + fn[s]) > 0 else 0

        f1 = 2.0 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1 = np.nan_to_num(f1) * 100
        ans.append(f1)

    edit = (1.0 * edit) / len(list_of_videos)
    acc = 100 * float(correct) / total

    print('Acc: %.4f | Edit: %.4f | F1@10: %.4f | F1@25: %.4f | F1@50: %.4f' % (acc, edit, ans[0], ans[1], ans[2]))

    ans.append(edit)
    ans.append(acc)

    # Ghi log file text
    with open(model_dir_icc + "/results_file2.txt", "a+") as fp:
        fp.write(
            "Epoch={}: Acc={:.1f} & Edit={:.1f} & F1@10={:.1f} & F1@25={:.1f} & F1@50={:.1f}\n".format(epoch, ans[4],
                                                                                                       ans[3], ans[0],
                                                                                                       ans[1], ans[2]))
    # XUẤT RA FILE EXCEL (CSV) TỔNG HỢP
    save_to_csv(model_dir_icc, dataset, split, epoch, ans[4], ans[3], ans[0], ans[1], ans[2])

    return ans


def evaluate5(dataset, split, model_dir_icc, recog_path, epoch, sub_dataset=''):
    ans = []
    print("Evaluate dataset {} in split {} for single stamp supervision".format(dataset, split))

    if dataset == "gtea":
        base_dir = r"E:\TQT-main\dataset\gtea"
    elif dataset == "50salads":
        base_dir = r"E:\TQT-main\dataset\50salads"
    else:
        base_dir = "./data/" + dataset

    ground_truth_path = base_dir + "/groundTruth/"
    file_list = base_dir + "/splits/train.split" + split + ".bundle"

    list_of_videos = read_file(file_list).split('\n')[:-1]

    if sub_dataset != '':
        list_of_vids2 = []
        for b, vid in enumerate(list_of_videos):
            vid2 = vid.split('.')[0].split('_')[-1]
            if vid2 != sub_dataset:
                continue
            list_of_vids2.append(vid)
        list_of_videos = list_of_vids2

    overlap = [.1, .25, .5]
    tp, fp, fn = np.zeros(3), np.zeros(3), np.zeros(3)

    correct = 0
    total = 0
    edit = 0

    for vid in list_of_videos:
        gt_file = ground_truth_path + vid
        gt_content = read_file(gt_file).split('\n')[0:-1]

        recog_file = recog_path + vid
        recog_content = read_file(recog_file).split('\n')[0:-1]

        for i in range(len(gt_content)):
            total += 1
            if gt_content[i] == recog_content[i]:
                correct += 1

        edit += edit_score(recog_content, gt_content)

        for s in range(len(overlap)):
            tp1, fp1, fn1 = f_score(recog_content, gt_content, overlap[s])
            tp[s] += tp1
            fp[s] += fp1
            fn[s] += fn1

    for s in range(len(overlap)):
        precision = tp[s] / float(tp[s] + fp[s]) if (tp[s] + fp[s]) > 0 else 0
        recall = tp[s] / float(tp[s] + fn[s]) if (tp[s] + fn[s]) > 0 else 0

        f1 = 2.0 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        f1 = np.nan_to_num(f1) * 100
        ans.append(f1)

    edit = (1.0 * edit) / len(list_of_videos)
    acc = 100 * float(correct) / total

    print('Acc: %.4f | Edit: %.4f | F1@10: %.4f | F1@25: %.4f | F1@50: %.4f' % (acc, edit, ans[0], ans[1], ans[2]))

    ans.append(edit)
    ans.append(acc)

    with open(model_dir_icc + "/results_file3.txt", "a+") as fp:
        fp.write(
            "Epoch={}: Acc={:.1f} & Edit={:.1f} & F1@10={:.1f} & F1@25={:.1f} & F1@50={:.1f}\n".format(epoch, ans[4],
                                                                                                       ans[3], ans[0],
                                                                                                       ans[1], ans[2]))
    # XUẤT RA FILE EXCEL (CSV) TỔNG HỢP
    save_to_csv(model_dir_icc, dataset, split, epoch, ans[4], ans[3], ans[0], ans[1], ans[2])

    return ans