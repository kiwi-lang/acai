"""Show the machine profile: what was detected and the settings it brings."""

from __future__ import annotations

import os
from dataclasses import dataclass

from argklass import argument
from argklass.command import Command


@dataclass
class MachineArguments:
    profile: str = argument(default=None, help="a profile name, 'auto' or 'none' (default: acai.yaml's "
                                               "machine:, env ACAI_MACHINE, else auto)")
    list: bool = argument(default=False, help="list the profiles and whether each matches this machine")


def _flatten(d: dict, prefix: str = "") -> list[tuple[str, object]]:
    out: list[tuple[str, object]] = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out += _flatten(v, key + ".")
        else:
            out.append((key, v))
    return out


class Machine(Command):
    """Show the machine profile (acai/machines/*.yaml) that sets this machine's defaults."""

    name = "machine"

    Arguments = MachineArguments

    @staticmethod
    def execute(args) -> int:
        import yaml

        from acai import machines

        f = machines.facts()
        print(f"  machine: {f['product'] or '?'} · {f['arch']} · {f['cpus']} CPUs · {f['mem_gib']} GiB")
        print(f"  GPUs:    {', '.join(f['gpus']) or 'none (no nvidia-smi)'}")
        if args.list:
            for p in machines.profiles():
                ok = "matches" if machines.matches(p["match"], f) else "no match"
                print(f"  - {p['name']:10s} {ok:9s} {p.get('description', '')}")
            return 0
        ws = os.path.abspath(os.environ.get("ACAI_WORKSPACE", "workspace"))
        path = os.path.join(ws, "acai.yaml")
        user: dict = {}
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as fh:
                user = yaml.safe_load(fh) or {}
        try:
            prof = machines.select(args.profile or user.get("machine"))
        except ValueError as exc:
            print(f"  {exc}")
            return 1
        if prof is None:
            print("  profile: none (no profile matches, or machine: none)")
            return 0
        print(f"  profile: {prof['name']} — {prof.get('description', '')}")
        print(f"           {prof['path']}")
        user_flat = dict(_flatten(user))
        for key, value in _flatten(prof.get("config") or {}):
            if key in user_flat and user_flat[key] != value:
                print(f"    {key} = {value!r}   (acai.yaml sets {user_flat[key]!r}: that wins)")
            else:
                print(f"    {key} = {value!r}")
        return 0


COMMANDS = Machine
