"""Read the host roster on stdin in a disposable Hermes checkout. No path expansion."""

import inspect
import json
import sys
from datetime import timezone

from agent.context_references import format_reference_value, parse_context_references
from gateway.message_timestamps import (
    render_user_content_with_timestamp as render,
    strip_leading_message_timestamps as strip,
)


# Older Hermes revisions predate the plugin keyword. Never retry a parser error.
_OPTIONS = {"plugins": False} if "plugins" in inspect.signature(parse_context_references).parameters else {}


def probe(kind, text, epoch):
    if kind == "timestamp":
        line = render(text, epoch, timezone.utc)
        return [*strip(line, timezone.utc), render(line, epoch, timezone.utc) == line]
    if kind != "file":
        raise ValueError("only @file is routed through the built-in context parser here")
    prefix = "Please inspect "
    token = "@file:" + format_reference_value(text)
    refs = parse_context_references(prefix + token, **_OPTIONS)
    return [[r.kind, r.target, r.raw == token, r.start == len(prefix),
             r.end == len(prefix + token)] for r in refs]


if __name__ == "__main__":
    json.dump([probe(*row) for row in json.load(sys.stdin)], sys.stdout)
