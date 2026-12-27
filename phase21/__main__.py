from argparse import ArgumentParser

from phase20.__main__ import exclusive, run_all
from . import WORK


def main():
    parser = ArgumentParser()
    parser.add_argument("command",choices=["train","resume","evaluate"])
    command = parser.parse_args().command
    with exclusive(WORK):
        run_all(command,16,"cpu",observation="O2")


if __name__=="__main__":
    main()
