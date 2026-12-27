import os
import sys

if sys.stdout is None:  # a windowed program on Windows has nowhere to print; --smoke-test leaves its answer in a file instead
    sys.stdout = sys.stderr = open(os.environ.get("SHO_OUTPUT", os.devnull), "w", encoding="utf-8", buffering=1)  # noqa: SIM115

from starbound_online.client.main import main  # noqa: E402

main()
