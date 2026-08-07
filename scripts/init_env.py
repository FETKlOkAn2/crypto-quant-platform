"""
Create a .env file with freshly generated secrets.

Run by ``make env``. Never overwrites an existing .env — losing a
deployment's ENCRYPTION_KEY means losing access to every stored
exchange credential, so this refuses rather than risks it.
"""

import argparse
import pathlib
import secrets
import sys

PLACEHOLDER = "generate-with-make-env"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=".env")
    parser.add_argument("--template", default=".env.example")
    args = parser.parse_args(argv)

    target = pathlib.Path(args.target)
    template = pathlib.Path(args.template)

    if target.exists():
        print(f"  {target} already exists — leaving it alone")
        return 0

    if not template.exists():
        print(f"  error: {template} not found", file=sys.stderr)
        return 1

    content = template.read_text()
    generated = 0
    while PLACEHOLDER in content:
        content = content.replace(PLACEHOLDER, secrets.token_urlsafe(48), 1)
        generated += 1

    target.write_text(content)
    target.chmod(0o600)   # contains secrets; keep it owner-readable only
    print(f"  {target} created with {generated} generated secret(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
