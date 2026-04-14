import numpy as np
import torch
import torch.nn.functional as F


def construct_Cv_filter(N, r, device):
    abs_r = int(N * r)
    weights = torch.ones(2 * abs_r + 1, device=device) / r
    weights[abs_r] = 0.
    return weights[None, None, :]


def mult_Cv(Cv_weights, X):
    B, N, K = X.shape
    X = X.transpose(1, 2)
    X = X.reshape(-1, 1, N)
    Y_flat = F.conv1d(X, Cv_weights, padding='same')
    return Y_flat.reshape(B, K, N).transpose(1, 2)


def construct_Ca_filter(K, r, device):
    abs_r = int(K * r)
    weights = torch.ones((2 * abs_r) + (2 * K) + 1, device=device)
    weights[K:K + abs_r] = 0
    weights[K + abs_r + 1:K + 2 * abs_r + 1] = 0
    return weights[None, None, :]


def mult_Ca(Ca_weights, X):
    B, N, K = X.shape
    X = X.reshape(-1, 1, K)
    Y_flat = F.conv1d(X, Ca_weights, padding=(Ca_weights.size(-1) - 1) // 2)
    return Y_flat.reshape(B, N, K)


def grad_fgw(T, cost_matrix, alpha, Cv, Ca):
    T_Ca = mult_Ca(Ca, T)
    return alpha * mult_Cv(Cv, T_Ca) + (1. - alpha) * cost_matrix


def grad_kld(T, p, lambd, axis):
    marg = T.sum(dim=axis, keepdim=True)
    return lambd * (torch.log(marg / p + 1e-12) + 1.)


def grad_entropy(T, eps):
    return - torch.log(T + 1e-12) * eps


def project_to_polytope_KL(cost_matrix, mask_X, mask_Y, eps, dx, dy, n_iters=10, stable_thres=7.):
    dev = cost_matrix.device
    B, N, K = cost_matrix.shape
    dual_pot = torch.exp(-cost_matrix / eps) * mask_X.unsqueeze(2) * mask_Y.unsqueeze(1)
    dual_pot = dual_pot / dual_pot.max()
    b = torch.ones((B, K, 1), device=dev)
    u = torch.zeros((B, N, 1), device=dev)
    v = torch.zeros((K, 1), device=dev)

    for i in range(n_iters):
        a = dx / (dual_pot @ b)
        a = torch.nan_to_num(a, posinf=0., neginf=0.)
        b = dy / (dual_pot.transpose(1, 2) @ a)
        b = torch.nan_to_num(b, posinf=0., neginf=0.)
        if torch.any(torch.log(a).abs() > stable_thres) or torch.any(torch.log(b).abs() > stable_thres):
            if i != n_iters - 1:
                u = torch.nan_to_num(u + eps * torch.log(a), posinf=0., neginf=0.)
                v = torch.nan_to_num(v + eps * torch.log(b), posinf=0., neginf=0.)
                dual_pot = torch.exp((u + v.transpose(1, 2) - cost_matrix) / eps) * mask_X.unsqueeze(
                    2) * mask_Y.unsqueeze(1)
                b = torch.ones_like(b)
    T = a * dual_pot * b.transpose(1, 2)
    return T


def kld(a, b, eps=1e-10):
    return (a * torch.log(a / b + eps)).sum(dim=1)


def entropy(T, eps=1e-10):
    return (-T * torch.log(T + eps) + T).sum(dim=(1, 2))


def ot_objective(T, cost_matrix, eps, alpha, radius, ub_frames, ub_actions,
                 lambda_frames, lambda_actions, mask_X=None, mask_Y=None):
    dev = cost_matrix.device
    B, N, K = cost_matrix.shape

    if mask_X is None:
        mask_X = torch.full((B, N), 1, dtype=bool, device=dev)
    if mask_Y is None:
        mask_Y = torch.full((B, N), 1, dtype=bool, device=dev)

    nnz_X = mask_X.sum(dim=1)
    nnz_Y = mask_Y.sum(dim=1)

    T_mask = T * mask_X.unsqueeze(2) * mask_Y.unsqueeze(1)

    Cv = construct_Cv_filter(N, radius, dev)
    Ca = construct_Ca_filter(K, radius, dev)

    fgw_obj = (grad_fgw(T_mask, cost_matrix, alpha, Cv, Ca) * T_mask).sum(dim=(1, 2))

    dy = torch.ones((B, K), device=dev) / nnz_Y[:, None]
    dx = torch.ones((B, N), device=dev) / nnz_X[:, None]

    frames_marg = T_mask.sum(dim=2)
    frames_ub_penalty = kld(frames_marg, dx) * lambda_frames
    actions_marg = T_mask.sum(dim=1)
    actions_ub_penalty = kld(actions_marg, dy) * lambda_actions

    ub = torch.zeros(B, device=dev)
    if ub_frames:
        ub += frames_ub_penalty
    if ub_actions:
        ub += actions_ub_penalty

    entr = -eps * entropy(T)

    obj = 0.5 * fgw_obj + ub + entr

    return obj


def align_ot(cost_matrix, mask_X=None, mask_Y=None,
             eps=0.07, alpha=0.3, radius=0.04, ub_frames=False,
             ub_actions=True, lambda_frames=0.1, lambda_actions=0.05,
             n_iters=(25, 1), stable_thres=7., step_size=None):
    dev = cost_matrix.device
    B, N, K = cost_matrix.shape

    if mask_X is None:
        mask_X = torch.full((B, N), 1, dtype=bool, device=dev)
    if mask_Y is None:
        mask_Y = torch.full((B, N), 1, dtype=bool, device=dev)

    mask_X = torch.cat((torch.ones(1, 1, dtype=torch.bool).to(dev), mask_X), dim=1)
    mask_X[:, 0] = True

    mask_Y = torch.cat((torch.ones(1, 1, dtype=torch.bool).to(dev), mask_Y), dim=1)
    mask_Y[:, 0] = True

    nnz_X = mask_X.sum(dim=1)
    nnz_Y = mask_Y.sum(dim=1)

    dy = torch.ones((B, K, 1), device=dev) / nnz_Y[:, None, None]
    dx = torch.ones((B, N, 1), device=dev) / nnz_X[:, None, None]

    T = dx * dy.transpose(1, 2)

    T = T * mask_X.unsqueeze(2) * mask_Y.unsqueeze(1)

    Cv = construct_Cv_filter(N, radius, dev)
    Ca = construct_Ca_filter(K, radius, dev)

    obj_trace = []
    it = 0

    while True:
        with torch.no_grad():
            obj = ot_objective(T, cost_matrix, eps, alpha, radius, ub_frames, ub_actions,
                               lambda_frames, lambda_actions, mask_X=mask_X, mask_Y=mask_Y)
        obj_trace.append(obj)

        if it >= n_iters[0]:
            break

        fgw_cost_matrix = grad_fgw(T, cost_matrix, alpha, Cv, Ca)
        grad_obj = fgw_cost_matrix - grad_entropy(T, eps)
        if ub_frames:
            grad_obj += grad_kld(T, dx, lambda_frames, 2)
        if ub_actions:
            grad_obj += grad_kld(T, dy.transpose(1, 2), lambda_actions, 1)

        if it == 0 and step_size is None:
            step_size = 4. / grad_obj.max().item()

        T = T * torch.exp(-step_size * grad_obj)

        if not ub_frames and not ub_actions:
            T = project_to_polytope_KL(fgw_cost_matrix, mask_X, mask_Y, eps, dx, dy,
                                       n_iters=n_iters[1], stable_thres=stable_thres)
        elif not ub_frames:
            T /= T.sum(dim=2, keepdim=True)
            T = torch.nan_to_num(T, posinf=0., neginf=0.)
            T = T * dx
        elif not ub_actions:
            T /= T.sum(dim=1, keepdim=True)
            T = torch.nan_to_num(T, posinf=0., neginf=0.)
            T = T * dy.transpose(1, 2)

        it += 1

    T = T * nnz_X[:, None, None]

    obj_trace = torch.cat(obj_trace)
    return T[:, 1:, 1:], obj_trace


def temporal_prior(n_frames_X, n_frames_Y, rho, device):
    temp_prior = torch.abs(
        torch.arange(n_frames_X)[:, None] / n_frames_X - torch.arange(n_frames_Y)[None, :] / n_frames_Y).to(device)
    return rho * temp_prior