"""The pretrain logo."""
import os
import sys

LOGO = (
    "╭─╮╭─╮╭─╴╶┬╴╭─╮╭─╮╷╭╮╷\n"
    "├─╯├┬╯├╴  │ ├┬╯├─┤││╰┤\n"
    "╵  ╵╰╴╰─╴ ╵ ╵╰╴╵ ╵╵╵ ╵"
)


def banner(subtitle: str = "", color: bool = None) -> str:
    """The logo plus version line, colored when writing to a terminal."""
    from ._version import __version__

    if color is None:
        color = sys.stderr.isatty() and os.environ.get("NO_COLOR") is None
    logo = LOGO
    if color:
        logo = "\n".join(f"\033[1;{c}m{line}\033[0m" for c, line in zip((36, 35, 34), LOGO.splitlines()))
    tail = f"v{__version__}" + (f" · {subtitle}" if subtitle else "")
    return f"{logo}  {tail}"


def print_banner(subtitle: str = "", file=None) -> None:
    file = file or sys.stderr
    try:
        print(banner(subtitle), file=file)
    except UnicodeEncodeError:  # e.g. legacy Windows consoles
        from ._version import __version__

        print(f"pretrain v{__version__} {subtitle}".strip(), file=file)
