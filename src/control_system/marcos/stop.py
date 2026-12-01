"""Stop a MaRCoS stream and verify the server's software idle state."""

import socket
from time import monotonic, sleep

from marcos_client import server_comms


def interrupt_stream(connection: socket.socket) -> None:
    try:
        connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def _rpc(connection: socket.socket, command: dict):
    reply = server_comms.send_packet(server_comms.construct_packet(command), connection)
    messages = reply.status
    if messages.get("errors") or messages.get("warnings"):
        raise RuntimeError(f"MaRCoS rejected {next(iter(command))}: {messages}")
    return reply


def register_gradient_zeros(connection: socket.socket, words: list[int]) -> None:
    reply = _rpc(connection, {"set_gpa_zero_words": words})
    if (reply.version < server_comms.min_server_version_gpa_zero_words
            or reply.data.get("set_gpa_zero_words") != 0):
        raise RuntimeError("MaRCoS did not acknowledge the gradient zero words.")


def _reset_idle(connection: socket.socket, words: list[int], deadline: float) -> None:
    def reset_timeout() -> None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("MaRCoS stop confirmation timed out.")
        connection.settimeout(min(1.0, remaining))

    reset_timeout()
    register_gradient_zeros(connection, words)

    def command(key: str, value: int):
        reset_timeout()
        return _rpc(connection, {key: value}).data[key]

    if command("halt_and_reset", 0) is not True:
        raise RuntimeError("MaRCoS did not acknowledge halt_and_reset.")
    for buffer in (5, 6, 7, 8, 15, 16):
        if command("direct", buffer << 24) != 0:
            raise RuntimeError(f"MaRCoS did not acknowledge neutral control buffer {buffer}.")
    registers = command("regstatus", 0)
    control = command("regrd", 0)
    if len(registers) != 7 or registers[0] >> 24 or registers[1] & 0x00030000 or control & 3:
        raise RuntimeError("MaRCoS registers did not confirm an idle state.")


def confirm_stop(endpoint: tuple[str, int], words: list[int], timeout_s: float = 15.0) -> None:
    # First wait for the disconnected run to release the single-client server.
    # Only read-only probes may be retried. Never repeat an uncertain reset.
    deadline = monotonic() + timeout_s
    last_error = "No response from the server."
    while (remaining := deadline - monotonic()) > 0:
        reset_started = False
        try:
            with socket.create_connection(endpoint, timeout=min(1.0, remaining)) as connection:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                connection.settimeout(min(1.0, remaining))
                _rpc(connection, {"regstatus": 0})
                reset_started = True
                _reset_idle(connection, words, deadline)
                return
        except (OSError, EOFError) as error:
            if reset_started:
                raise
            last_error = str(error) or type(error).__name__
        sleep(min(0.1, max(0, deadline - monotonic())))
    raise TimeoutError(last_error)
