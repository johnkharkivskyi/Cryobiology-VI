import sys

# The pipeline writes its messages in Ukrainian. Written to a file or a pipe, Python on Windows uses the ANSI code
# page, which may lack Cyrillic (cp1252), so that output is written as UTF-8; a console shows Unicode by itself.
for _stream in (sys.stdout, sys.stderr):
    try:
        if _stream is not None and hasattr(_stream, "reconfigure") and not _stream.isatty():
            _stream.reconfigure(encoding="utf-8")
    except (AttributeError, OSError, ValueError):
        pass
