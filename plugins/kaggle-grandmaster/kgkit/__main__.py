import sys

from .pyrun import restore_user_path, run

restore_user_path()  # bin/kgkit set the user's PYTHONPATH aside: kgkit's children get it back
if sys.argv[1:2] == ["python"]:  # before cli: it needs neither numpy nor pandas (#176)
    raise SystemExit(run(sys.argv[2:]))

from .cli import main  # noqa: E402

main()
