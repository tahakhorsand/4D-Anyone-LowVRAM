import math
import os

import torch

class GaussianAdam(torch.optim.Optimizer):
    def __init__(self, model, *, dc_lr, opacity_lr, rotation_lr, scale_lr, sh_lr, time_lr, xyz_lr):
        rates = dict(
            xyz=xyz_lr,
            time=time_lr,
            scale=scale_lr,
            time_scale=scale_lr,
            left=rotation_lr,
            right=rotation_lr,
            opacity=opacity_lr,
            dc=dc_lr,
            sh=sh_lr,
        )
        self.offload = os.environ.get("FDANYONE_OFFLOAD_ADAM", "0") == "1"
        super().__init__([dict(params=[getattr(model, n)], name=n, lr=rates[n]) for n in model.names], {})

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        if self.offload:
            for p, state in self.state.items():
                for key in ("exp_avg", "exp_avg_sq"):
                    if key in state and state[key].device.type != "cpu":
                        state[key] = state[key].cpu()

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("GaussianAdam does not use closures")
        for group in self.param_groups:
            p = group["params"][0]
            if p.grad is None:
                continue
            state = self.state[p]
            state_device = "cpu" if self.offload else p.device
            if not state:
                state.update(
                    step=0,
                    exp_avg=torch.zeros_like(p, device=state_device),
                    exp_avg_sq=torch.zeros_like(p, device=state_device),
                )
            elif self.offload and state["exp_avg"].device.type != "cpu":
                state["exp_avg"] = state["exp_avg"].cpu()
                state["exp_avg_sq"] = state["exp_avg_sq"].cpu()
            state["step"] += 1
            grad, first, second = p.grad, state["exp_avg"], state["exp_avg_sq"]
            if self.offload and p.is_cuda and p.dtype == torch.float32:
                from .kernels import extension

                ext = extension()
                chunk = 250000
                n = p.shape[0]
                for start in range(0, n, chunk):
                    end = min(n, start + chunk)
                    p_c = p[start:end].contiguous()
                    g_c = grad[start:end].contiguous()
                    m1 = first[start:end].to(p.device)
                    m2 = second[start:end].to(p.device)
                    ext.adam(p_c, g_c, m1, m2, state["step"], group["lr"])
                    p[start:end].copy_(p_c)
                    first[start:end].copy_(m1.cpu())
                    second[start:end].copy_(m2.cpu())
                continue
            if p.is_cuda and p.dtype == torch.float32:
                from .kernels import extension

                extension().adam(p, grad.contiguous(), first, second, state["step"], group["lr"])
                continue
            active = grad != 0
            first.copy_(torch.where(active, first * 0.9 + grad * 0.1, first))
            second.copy_(torch.where(active, second * 0.999 + grad.square() * 0.001, second))
            correction1 = 1 - 0.9 ** state["step"]
            correction2 = math.sqrt(1 - 0.999 ** state["step"])
            update = first / (second.sqrt() / correction2 + 1e-15) * (group["lr"] / correction1)
            p.sub_(torch.where(active, update, 0))

    @torch.no_grad()
    def resize(self, model, keep, additions=None):
        additions = additions or {}
        keep_cpu = keep.cpu()
        for group in self.param_groups:
            name, old = group["name"], group["params"][0]
            extra = additions.get(name, old[:0])
            new = torch.nn.Parameter(torch.cat((old[keep], extra)).detach())
            if old.grad is not None:
                new.grad = torch.cat((old.grad[keep], torch.zeros_like(extra)))
                old.grad = None
            state = self.state.pop(old, None)
            if state:
                sdev = state["exp_avg"].device
                k_idx = keep_cpu if sdev.type == "cpu" else keep
                pad = torch.zeros_like(extra, device=sdev)
                exp_avg = torch.cat((state["exp_avg"][k_idx], pad))
                exp_avg_sq = torch.cat((state["exp_avg_sq"][k_idx], pad))
                step_val = state["step"]
                state.clear()
                self.state[new] = dict(step=step_val, exp_avg=exp_avg, exp_avg_sq=exp_avg_sq)
            group["params"] = [new]
            setattr(model, name, new)
            del old, extra, state
        count = len(next(iter(additions.values()))) if additions else 0
        for name in ("gradient_sum", "observations", "radius"):
            old = getattr(model, name)
            setattr(model, name, torch.cat((old[keep], old.new_zeros(count))))
            del old

    @torch.no_grad()
    def replace(self, model, name, value):
        p = getattr(model, name)
        p.copy_(value)
        if p.grad is not None:
            p.grad.zero_()
        if self.state[p]:
            self.state[p]["exp_avg"].zero_()
            self.state[p]["exp_avg_sq"].zero_()
