"""`acai service`: run `acai uber` as a systemd user service and keep it up to date.

Usage::

    acai service serve --port 5050             # ~/.config/systemd/user/acai.service, enabled + started
    acai service serve --print                 # show the unit, change nothing
    acai service serve --uninstall             # stop, disable and remove it
    acai service update                        # upgrade from PyPI (or pull a clean checkout), restart
    acai service update --check                # say whether an update is out, change nothing
    acai service auto-update                   # a daily timer running `acai service update`
    acai service status                        # versions, units, next update

No sudo: the units live in ~/.config/systemd/user. A user service stops when the user logs
out unless lingering is on (`loginctl enable-linger $USER`; install.sh turns it on).
An update restarts the server only once the tracker's ticket runs in flight are done.
"""

from __future__ import annotations

import sys

from argklass.command import ParentCommand


class Service(ParentCommand):
    """Install acai as a systemd user service, keep it up to date"""

    name: str = "service"

    @staticmethod
    def module():
        import acai.cli.service
        return acai.cli.service

    @classmethod
    def execute(cls, args):
        if vars(args).get(cls.command_field()) is None:
            print("usage: acai service {serve,update,auto-update,status} ...", file=sys.stderr)
            return 1
        return super().execute(args)


COMMANDS = Service
