"""Receiver backends. Importing this package registers the built-in ones."""

from . import socket_rx, synthetic  # noqa: F401  (registers backends)
from .base import PortAssignment, Receiver, get_receiver_class, register

__all__ = ["PortAssignment", "Receiver", "get_receiver_class", "register"]
