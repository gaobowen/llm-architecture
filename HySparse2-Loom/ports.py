"""Token-local Loom ports. Leading dimensions are [batch, time], M is [slots, head_dim]."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def unit(x, dimensions, eps):
    return F.rms_norm(x.float(), x.shape[-dimensions:], eps=eps).to(x.dtype)


class Gate(nn.Linear):
    """A zero-weight gate with a specified initial opening."""

    def __init__(self, width, outputs, opening):
        super().__init__(width, outputs)
        self.opening = opening

    def forward(self, x):
        return super().forward(x).sigmoid()


class Shift(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.gate = Gate(cfg.hidden_size, cfg.memory_slots, 0.5)
        self.eps = cfg.norm_eps

    def forward(self, x, memory, previous):
        # At position zero, reuse M[0]. At a cache boundary use the preceding token's
        # *input* memory at this depth. Never shift the residual stream itself.
        first = memory[:, :1] if previous is None else previous
        prior = torch.cat((first, memory[:, :-1]), dim=1)
        z = self.gate(x).to(memory.dtype).unsqueeze(-1)
        return unit(torch.lerp(memory, prior, z), 2, self.eps)


class Read(nn.Module):
    """Read Q and local output per head, K and V once per MQA group when requested."""

    def __init__(self, cfg, *, query=True, kv=True):
        super().__init__()
        self.heads = cfg.num_heads if query else 0
        self.kv = int(kv)
        self.count = 2 * (self.heads + self.kv)
        self.slots = cfg.memory_slots
        self.down = nn.Linear(cfg.hidden_size, cfg.port_width, bias=False)
        self.up = nn.Linear(cfg.port_width, self.count * self.slots)
        self.dynamic_gate = Gate(cfg.hidden_size, self.count, 0.05)
        self.static_gate = Gate(cfg.hidden_size, self.count, 0.9)
        self.static = nn.Parameter(torch.zeros(self.count, self.slots))
        self.qk_scale = nn.Parameter(torch.ones(()))
        self.vo_scale = nn.Parameter(torch.ones(()))

    def forward(self, x, memory):
        addresses = self.up(F.gelu(self.down(x), approximate="tanh"))
        addresses = unit(addresses.unflatten(-1, (self.count, self.slots)), 1, 1e-4)
        dynamic = addresses * (0.1 * self.dynamic_gate(x)).unsqueeze(-1)
        static = self.static.to(addresses.dtype) * (self.static_gate(x) / 0.9).unsqueeze(-1)
        values = (dynamic + static) @ memory
        q, bypass, k, v = values.split((self.heads, self.heads, self.kv, self.kv), dim=-2)
        pair = (k.squeeze(-2) * self.qk_scale, v.squeeze(-2) * self.vo_scale) if self.kv else None
        return q * self.qk_scale, bypass * self.vo_scale, pair


class Write(nn.Module):
    """Compress head outputs via a sum of gated outer products over heads."""

    def __init__(self, cfg, *, normalize_address_input=False):
        super().__init__()
        self.heads = cfg.num_heads
        self.slots = cfg.memory_slots
        self.eps = cfg.norm_eps
        self.normalize_address_input = normalize_address_input
        self.down = nn.Linear(cfg.hidden_size, cfg.port_width, bias=False)
        self.up = nn.Linear(cfg.port_width, self.heads * self.slots)
        self.gate = Gate(cfg.hidden_size, self.heads, 0.1)

    def forward(self, x, content):
        # Layer writes already receive normalized inputs. For the initial write,
        # normalize only the address path, preserving the original gate and content.
        address_input = unit(x, 1, self.eps) if self.normalize_address_input else x
        keys = self.up(F.gelu(self.down(address_input), approximate="tanh"))
        keys = unit(keys.unflatten(-1, (self.heads, self.slots)), 1, self.eps)
        return keys.transpose(-1, -2) @ (self.gate(x).unsqueeze(-1) * content)


@torch.no_grad()
def initialize(module):
    if isinstance(module, Gate):
        module.weight.zero_()
        module.bias.fill_(math.log(module.opening / (1 - module.opening)))
    elif isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            module.bias.zero_()
    elif isinstance(module, Read) and module.kv:
        # V is last in the packed port layout. Q/K and output bypass start at zero.
        nn.init.normal_(module.static[-1], std=module.slots**-0.5)
