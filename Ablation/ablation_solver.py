"""Controlled solver variants for the TSAC 2x2 ablation."""
import torch


@torch.no_grad()
def solve_variant(model, pf, initial, spec, steps, tol, memory, use_secant):
    x = initial.clone()
    r = pf.residual(x, spec)
    residual_evals = torch.ones(len(x), device=x.device, dtype=torch.long)
    best = x.clone()
    best_r = r.abs().amax(-1)
    b, dim = x.shape
    u = x.new_zeros(b, memory, dim)
    v = torch.zeros_like(u)
    count = torch.zeros(b, device=x.device, dtype=torch.long)
    calls = torch.zeros_like(count)
    active = torch.isfinite(best_r) & (best_r > tol)
    base = model.prepare(pf, x, r)

    def action(z):
        value = base(z)
        if use_secant:
            value = value + torch.bmm(torch.bmm(v, z[:, :, None]).transpose(1, 2), u).squeeze(1)
        return value

    def transpose(z):
        value = base.transpose(z)
        if use_secant:
            value = value + torch.bmm(torch.bmm(u, z[:, :, None]).transpose(1, 2), v).squeeze(1)
        return value

    def clear(mask):
        if use_secant:
            u[mask] = 0
            v[mask] = 0
        count[mask] = 0

    for _ in range(steps):
        if not bool(active.any()):
            break
        direction = action(torch.where(active[:, None], r, 0.0))
        calls[active] += 1
        nangle = len(pf.non)
        factor = torch.maximum(direction[:, :nangle].abs().amax(-1) / .2,
                               direction[:, nangle:].abs().amax(-1) / .08).clamp_min(1)
        direction = direction / factor[:, None]
        merit = r.square().sum(-1)
        accepted = ~active
        negative = torch.zeros_like(active)
        nx, nr = x.clone(), r.clone()
        for sign in (1.0, -1.0):
            for power in range(16):
                candidate = x + (sign * 2.0 ** (-power)) * direction
                rr = pf.residual(candidate, spec)
                residual_evals += 1
                good = ((~accepted) & torch.isfinite(rr).all(-1)
                        & (candidate[:, nangle:] > .15).all(-1)
                        & (rr.square().sum(-1) < merit))
                nx = torch.where(good[:, None], candidate, nx)
                nr = torch.where(good[:, None], rr, nr)
                if sign < 0:
                    negative |= good
                accepted |= good
                if bool(accepted.all()):
                    break
            if bool(accepted.all()):
                break

        restart = (~accepted) & (count > 0)
        dead = (~accepted) & (count == 0)
        active &= ~dead
        clear(negative)
        step = nx - x
        y = r - nr
        if use_secant:
            hy = action(y)
            hts = transpose(step)
            den = (step * hy).sum(-1)
            goodden = den.abs() > 1e-10 * step.norm(dim=-1) * hy.norm(dim=-1)
            safe_den = torch.where(goodden, den, 1.0)
            nu = torch.where(goodden[:, None], (step - hy) / safe_den[:, None],
                             (step - hy) / y.square().sum(-1).clamp_min(1e-30)[:, None])
            nv = torch.where(goodden[:, None], hts, y)
            append = active & accepted & torch.isfinite(nu).all(-1) & torch.isfinite(nv).all(-1)
            ids = torch.where(append)[0]
            u[ids, count[ids]] = nu[ids]
            v[ids, count[ids]] = nv[ids]
        else:
            append = active & accepted
        count[append] += 1
        x, r = nx, nr
        mx = r.abs().amax(-1)
        improved = mx < best_r
        best = torch.where(improved[:, None], x, best)
        best_r = torch.where(improved, mx, best_r)
        active &= torch.isfinite(mx) & (best_r > tol)
        restart |= count >= memory
        if bool(restart.any()):
            clear(restart)
            base.replace(model.prepare(pf, x, r), restart)
    return best, best_r, calls, residual_evals
